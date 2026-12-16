"""Convert cached original Uni-MuMER weights to a traceable local MLX deployment."""

import argparse
import gc
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import stat
from unittest.mock import patch

from nir_uq.io_utils import sha256_file, write_json


def verify_redundant_tied_head(source):
    """Only omit an exactly redundant tensor, never an independently learned head."""
    config = json.loads((source / "config.json").read_text())
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    head, embedding = "lm_head.weight", "model.embed_tokens.weight"
    if head not in index or not config.get("tie_word_embeddings", False):
        return {"omit_redundant_tied_head": False}
    if embedding not in index:
        raise ValueError("Tied head has no source embedding to verify")
    import torch
    from safetensors import safe_open
    tensors = []
    for key in (head, embedding):
        with safe_open(source / index[key], framework="pt", device="cpu") as handle:
            tensors.append(handle.get_tensor(key))
    identical = torch.equal(*tensors)
    shape = list(tensors[0].shape)
    del tensors
    gc.collect()
    if not identical:
        raise ValueError("Head differs from tied embedding; refuse to drop learned weights")
    return {"omit_redundant_tied_head": True, "source_keys": [head, embedding],
            "exact_elementwise_equality_verified": True, "shape": shape,
            "reason": "mlx-vlm 0.3.12 tied Qwen2.5-VL has no separate lm_head parameter"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output_dir.exists():
        p.error("Use a new output directory; never overwrite author weights")
    source_files = list(args.source.glob("*.safetensors"))
    if not source_files:
        p.error("Source weights have not finished downloading")
    print("Hashing original weights", flush=True)
    original_hashes = {path.name: sha256_file(path) for path in source_files}
    compatibility = verify_redundant_tied_head(args.source)
    from mlx_vlm.convert import convert
    from mlx_vlm.models.qwen2_5_vl.qwen2_5_vl import Model
    original_sanitize = Model.sanitize
    original_copy = shutil.copy

    def verified_sanitize(model, weights):
        result = original_sanitize(model, weights)
        if compatibility["omit_redundant_tied_head"]:
            if not model.config.text_config.tie_word_embeddings:
                raise ValueError("Unexpected untied target model")
            result.pop("language_model.lm_head.weight")
        return result

    def writable_copy(source_file, destination, *copy_args, **copy_kwargs):
        # HF cache JSON files may be read-only. Do not propagate that permission
        # to NEW output copies that the official converter must subsequently save.
        destination_path = Path(destination).resolve()
        if not destination_path.is_relative_to(args.output_dir.resolve()):
            raise ValueError("Refuse permission adjustment outside new conversion output")
        copied = original_copy(source_file, destination, *copy_args, **copy_kwargs)
        path = Path(copied)
        path.chmod(path.stat().st_mode | stat.S_IWUSR)
        return copied

    # Process-local compatibility shim; installed library and author files stay untouched.
    # All remaining parameters still undergo mlx-vlm's strict loading validation.
    with patch.object(Model, "sanitize", verified_sanitize), patch("mlx_vlm.convert.shutil.copy", writable_copy):
        convert(str(args.source.resolve()), str(args.output_dir.resolve()), quantize=True,
                q_group_size=64, q_bits=4, dtype="bfloat16", trust_remote_code=False)
    write_json(args.output_dir / "nir_conversion.json", {
        "source_model": "phxember/Uni-MuMER-Qwen2.5-VL-3B",
        "source_revision": args.source.name, "source_weight_sha256": original_hashes,
        "converted_weight_sha256": {path.name: sha256_file(path) for path in args.output_dir.glob("*.safetensors")},
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        "compatibility": compatibility,
        "new_output_copies_made_user_writable": True,
        "mlx_vlm_version": version("mlx-vlm"), "mlx_version": version("mlx"),
        "notice": "Mac deployment conversion, not exact reproduction of original BF16/vLLM numbers"})
    print("Conversion complete", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
