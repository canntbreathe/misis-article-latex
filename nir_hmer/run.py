"""Run one published recognizer on a fixed cohort, with per-image checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

from PIL import Image

from nir_uq.io_utils import append_jsonl, fingerprint, load_manifest, read_jsonl, sha256_file, write_json
from . import __version__


def inference_seed(seed, example_id):
    return int.from_bytes(hashlib.sha256(f"{seed}:{example_id}".encode()).digest()[:4], "big")


def code_hash():
    return fingerprint({p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))})


def validate_existing(path, expected, config_hash):
    rows = read_jsonl(path) if path.exists() else []
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate checkpoint rows")
    for row in rows:
        if (row["id"] not in expected or row["image_sha256"] != expected[row["id"]]
                or row.get("config_fingerprint") != config_hash):
            raise ValueError("Checkpoint does not match this cohort/protocol")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--method", choices=["comer", "posformer", "unimumer"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--purpose", choices=["smoke", "main", "transfer"], default="main")
    p.add_argument("--repo", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--mlx-model", type=Path)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    examples = load_manifest(args.manifest, split="test")
    cohort = [{"id": x.id, "image_sha256": sha256_file(x.image)} for x in examples]
    if len({x["image_sha256"] for x in cohort}) != len(cohort):
        p.error("Duplicate image content in the cohort; resolve dependence before evaluation")
    if args.method == "unimumer":
        if not args.mlx_model:
            p.error("Uni-MuMER requires a converted --mlx-model")
    elif not args.repo or not args.checkpoint:
        p.error("Specialized recognizers require --repo and --checkpoint")
    if args.output.exists() and not args.resume:
        p.error("Output exists; use a new path or explicit --resume")
    from .backends import OfficialTorchBackend, UniMuMERBackend
    backend = (UniMuMERBackend(args.mlx_model) if args.method == "unimumer" else
               OfficialTorchBackend(args.method, args.repo, args.checkpoint,
                                    device=args.device, threads=args.threads))
    requested = {"package_version": __version__, "code_sha256": code_hash(),
                 "manifest_sha256": sha256_file(args.manifest), "cohort": cohort,
                 "method": args.method, "purpose": args.purpose, "seed": args.seed,
                 "input_modality": "offline_raster_only", "actual_backend": backend.info}
    config_hash = fingerprint(requested)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta_path = args.output.with_suffix(".meta.json")
    if meta_path.exists():
        if not args.resume or json.loads(meta_path.read_text())["requested"] != requested:
            p.error("Existing run has a different code, weights, cohort or protocol")
    else:
        write_json(meta_path, {"requested": requested, "config_fingerprint": config_hash})
    expected = {x["id"]: x["image_sha256"] for x in cohort}
    rows = validate_existing(args.output, expected, config_hash)
    done = {row["id"] for row in rows}
    start, failures = time.perf_counter(), 0
    try:
        for i, example in enumerate(examples, 1):
            if example.id in done:
                continue
            try:
                with Image.open(example.image) as source:
                    prediction = backend.generate(source.convert("RGB"), seed=inference_seed(args.seed, example.id))
                failure = None
                failures = 0
            except Exception as exc:
                failure = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
                prediction = {"text": "", "seconds": None, "failed": True, "length_limit_reached": False}
                failures += 1
            row = {"id": example.id, "dataset": example.dataset, "split": example.split,
                   "image_sha256": expected[example.id], "reference": example.latex,
                   "prediction": prediction, "failure": failure,
                   "config_fingerprint": config_hash}
            append_jsonl(args.output, row)
            done.add(example.id)
            print(f"{args.method} {i}/{len(examples)} {example.id} "
                  f"seconds={prediction['seconds']} failed={failure is not None}", flush=True)
            if failures >= 3:
                raise RuntimeError("Three consecutive inference failures; stop instead of producing an invalid comparison")
    finally:
        backend.close()
    complete = {row["id"] for row in read_jsonl(args.output)} == set(expected)
    if not complete:
        raise RuntimeError("Incomplete cohort")
    marker = args.output.with_suffix(".completed.json")
    if not marker.exists():
        write_json(marker, {"count": len(examples), "config_fingerprint": config_hash,
                            "run_sha256": sha256_file(args.output),
                            "seconds_this_invocation_excluding_model_load": time.perf_counter() - start})
    print("COMPLETE", args.output, flush=True)


if __name__ == "__main__":
    main()
