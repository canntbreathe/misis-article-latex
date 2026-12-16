"""Подготовить CROHME, запустить распознаватели и рассчитать результаты статьи."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import reproduce
from nir_uq.io_utils import fingerprint, read_jsonl, sha256_file, write_json


MODEL_PATHS = {
    "CoMER": "lightning_logs/version_0/checkpoints/epoch=151-step=57151-val_ExpRate=0.6365.ckpt",
    "PosFormer": "lightning_logs/version_0/checkpoints/best.ckpt",
}
MLX_DIRECTORY = "models/nir-hmer/Uni-MuMER-Qwen2.5-VL-3B-MLX-4bit-v2"


def verify_cohort(manifest):
    """Сверить состав, эталоны и байты подготовленных растров до генерации."""
    reference, _ = reproduce.load_predictions()
    rows = read_jsonl(manifest)
    if len(rows) != len(reference):
        raise ValueError(f"{manifest}: неверное число формул")
    for row, expected in zip(rows, reference, strict=True):
        image = manifest.parent / row["image"]
        if (
            row["id"] != expected["id"]
            or row["dataset"] != expected["dataset"]
            or row["split"] != "test"
            or row["latex"] != expected["reference"]
            or row["image_sha256"] != expected["image_sha256"]
            or sha256_file(image) != expected["image_sha256"]
        ):
            raise ValueError(f"{manifest}: формула {row['id']} отличается от выборки статьи")


def author_assets(root, metadata):
    torch_assets = {}
    for model, checkpoint_relative in MODEL_PATHS.items():
        repo = root / "third_party" / model
        checkpoint = repo / checkpoint_relative
        backend = metadata[model]["backend"]
        if sha256_file(checkpoint) != backend["checkpoint_sha256"]:
            raise ValueError(f"{checkpoint}: контрольная сумма весов отличается от исходной")
        git = ["git", "-C", str(repo)]
        revision = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=no"], text=True)
        if revision != backend["author_commit"] or changes.strip():
            raise ValueError(f"{repo}: нужна чистая копия ревизии {backend['author_commit']}")
        torch_assets[model] = ("--repo", repo, "--checkpoint", checkpoint, "--device", "cpu",
                               "--threads", str(backend["threads"]))
    mlx = root / MLX_DIRECTORY
    mlx_revision = fingerprint({
        path.name: sha256_file(path) for path in sorted(mlx.glob("*.safetensors"))
    })
    if mlx_revision != metadata["Uni-MuMER"]["backend"]["resolved_revision"]:
        raise ValueError(f"{mlx}: нужны 4-битные веса Uni-MuMER из исходного прогона")
    return {**torch_assets, "Uni-MuMER": ("--mlx-model", mlx)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=Path.cwd(),
                        help="корень с каталогами third_party/ и models/")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="каталог новой выборки, ответов и итогового отчёта")
    parser.add_argument("--resume", action="store_true", help="продолжить прерванный прогон")
    parser.add_argument("--prepare-only", action="store_true",
                        help="подготовить и проверить выборку без запуска моделей")
    args = parser.parse_args(argv)
    if not args.prepare_only and (sys.platform != "darwin" or platform.machine() != "arm64"):
        parser.error("Для полного прогона нужен Mac с Apple Silicon и доступом к Metal.")

    assets = args.assets_dir.resolve()
    output = args.output_dir.resolve()
    provenance = json.loads((reproduce.DATA / "provenance.json").read_text(encoding="utf-8"))
    archive = assets / "third_party/CoMER/data.zip"
    cohort = output / "cohort"
    manifest = cohort / "manifest.jsonl"

    try:
        if sha256_file(archive) != provenance["sampling"]["archive_sha256"]:
            raise ValueError(f"{archive}: контрольная сумма архива CROHME отличается от исходной")
        output.mkdir(parents=True, exist_ok=args.resume)
        if not cohort.exists():
            from .prepare import prepare

            with TemporaryDirectory(dir=output, prefix=".cohort-") as work:
                prepared = Path(work) / "cohort"
                prepare(archive, prepared, [2016, 2019], 200, provenance["sampling"]["seed"])
                verify_cohort(prepared / "manifest.jsonl")
                prepared.rename(cohort)
        else:
            verify_cohort(manifest)
        print(f"Выборка сверена с данными статьи → {manifest}", flush=True)
        if args.prepare_only:
            return

        from .article_results import RUN_FILES, evaluate_runs

        model_options = author_assets(assets, provenance["models"])
        runs = output / "predictions"
        for model, method in RUN_FILES.items():
            seed = provenance["models"][model]["decoding_seed"]
            command = (
                sys.executable, "-m", "nir_hmer.run", "--manifest", manifest,
                "--method", method, "--purpose", "main", "--seed", str(seed),
                "--output", runs / f"{method}.jsonl", *model_options[model],
            )
            if args.resume:
                command += ("--resume",)
            subprocess.run(command, check=True)
        report = evaluate_runs(runs)
        results = output / "article_results.json"
        with TemporaryDirectory(dir=output, prefix=".report-") as work:
            staged = Path(work) / results.name
            write_json(staged, report)
            staged.replace(results)
        print(f"Метрики и результаты правок → {results}", flush=True)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Ошибка эксперимента: {error}\n")


if __name__ == "__main__":
    main()
