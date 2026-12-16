"""Пересчитать результаты статьи по полным прогонам трёх моделей."""

import argparse
import hashlib
import json
from pathlib import Path

import reproduce
from nir_uq.io_utils import sha256_file
from .evaluate import load_complete


RUN_FILES = {"CoMER": "comer", "PosFormer": "posformer", "Uni-MuMER": "unimumer"}
IMAGE_FIELDS = ("id", "dataset", "image_sha256", "reference")


def image_identity(row):
    return tuple(row[field] for field in IMAGE_FIELDS)


def evaluate_runs(run_dir: Path, *, bootstrap: bool = True) -> dict:
    """Проверить изображения и эталоны, затем применить правила статьи."""
    reference_rows, reference_sha256 = reproduce.load_predictions()
    expected_images = [image_identity(row) for row in reference_rows]
    paired_rows = [
        {**{field: row[field] for field in IMAGE_FIELDS}, "predictions": {}}
        for row in reference_rows
    ]
    raw_runs = {}
    for model, method in RUN_FILES.items():
        path = run_dir / f"{method}.jsonl"
        rows, metadata = load_complete(path)
        if metadata["requested"]["method"] != method:
            raise ValueError(f"{path}: метаданные содержат другое имя модели")
        if [image_identity(row) for row in rows] != expected_images:
            raise ValueError(f"{path}: изображения или эталоны отличаются от выборки статьи")
        for source, target in zip(rows, paired_rows, strict=True):
            prediction = source["prediction"]
            target["predictions"][model] = {
                "text": prediction["text"],
                "failed": source.get("failure") is not None or bool(prediction.get("failed", False)),
                "truncated": bool(prediction.get("length_limit_reached", False)),
            }
        raw_runs[model] = {"file": path.name, "sha256": sha256_file(path)}

    input_hash = hashlib.sha256()
    for row in paired_rows:
        line = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        input_hash.update(line.encode("utf-8") + b"\n")
    result = reproduce.report(paired_rows, input_hash.hexdigest(), bootstrap=bootstrap)
    result["article_reference_sha256"] = reference_sha256
    result["raw_runs"] = raw_runs
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="каталог завершённых прогонов")
    parser.add_argument("--no-bootstrap", action="store_true", help="пропустить расчёт доверительных интервалов")
    args = parser.parse_args(argv)
    try:
        result = evaluate_runs(args.run_dir, bootstrap=not args.no_bootstrap)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
