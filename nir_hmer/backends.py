"""Thin adapters around untouched official recognizer implementations."""

import gc
from importlib.metadata import version
import inspect
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from PIL import ImageOps

from nir_uq.io_utils import fingerprint, sha256_file


class _CheckpointMetadataKey:
    """Inert replacement for an obsolete Lightning callback dictionary key."""


def load_author_checkpoint(path):
    import torch
    expected = "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint"
    unsafe = set(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    if unsafe - {expected}:
        raise ValueError(f"Unexpected checkpoint globals: {sorted(unsafe)}")
    # No unrestricted pickle loading and no callback code execution.
    with torch.serialization.safe_globals([(_CheckpointMetadataKey, expected)]):
        return torch.load(path, map_location="cpu", weights_only=True)


class OfficialTorchBackend:
    def __init__(self, name, repo, checkpoint, *, device="cpu", threads=4):
        cache = repo.resolve().parent.parent / "tmp" / "nir_hmer_mplcache"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(cache))
        import numpy as np
        import torch
        if name not in {"comer", "posformer"}:
            raise ValueError("Expected comer or posformer")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable; use cpu or grant Metal access")
        torch.set_num_threads(threads)
        sys.path.insert(0, str(repo.resolve()))
        if name == "comer":
            from comer.model.comer import CoMER as Model
            from comer.datamodule import vocab
            from comer.datamodule.transforms import ScaleToLimitRange
            prefix = "comer_model."
        else:
            from Pos_Former.model.posformer import PosFormer as Model
            from Pos_Former.datamodule import vocab
            from Pos_Former.datamodule.transforms import ScaleToLimitRange
            prefix = "model."
        payload = load_author_checkpoint(checkpoint)
        hparams = payload["hyper_parameters"]
        architecture = {key: hparams[key] for key in inspect.signature(Model).parameters}
        self.model = Model(**architecture)
        weights = {key.removeprefix(prefix): value for key, value in payload["state_dict"].items()
                   if key.startswith(prefix)}
        self.model.load_state_dict(weights, strict=True)
        self.model.eval().to(device)
        self.search = {key: hparams[key] for key in ["beam_size", "max_len", "alpha", "early_stopping", "temperature"]}
        self.transform = ScaleToLimitRange(w_lo=16, w_hi=1024, h_lo=16, h_hi=256)
        self.np, self.torch, self.vocab, self.device = np, torch, vocab, device
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
        if status:
            raise ValueError("Author repository has local modifications; record/resolve them explicitly")
        self.info = {"name": name, "author_repo": str(repo.resolve()), "author_commit": commit,
                     "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": sha256_file(checkpoint),
                     "parameters": sum(value.numel() for value in self.model.parameters()),
                     "precision": "float32", "device": device, "threads": threads,
                     "search": self.search, "torch": version("torch"),
                     "torchvision": version("torchvision"), "lightning": version("pytorch-lightning"),
                     "architecture": architecture,
                     "input": "common_RGB_black_ink_on_white -> inverted_L -> author's ScaleToLimitRange -> [0,1]"}
        del payload, weights
        gc.collect()

    def generate(self, image, *, seed=7):
        torch = self.torch
        if self.device == "mps":
            torch.mps.synchronize()
        started = time.perf_counter()
        source = self.np.asarray(ImageOps.invert(image.convert("L")))
        array = self.transform(source)
        tensor = torch.from_numpy(self.np.array(array, copy=True)).float().div_(255)[None, None].to(self.device)
        mask = torch.zeros((1, tensor.shape[-2], tensor.shape[-1]), dtype=torch.bool, device=self.device)
        with torch.inference_mode():
            hypotheses = self.model.beam_search(tensor, mask, **self.search)
        if len(hypotheses) != 1:
            raise RuntimeError("One image must produce one hypothesis")
        hypothesis = hypotheses[0]
        score = float(hypothesis.score)
        if not math.isfinite(score):
            raise RuntimeError("Nonfinite beam score")
        if self.device == "mps":
            torch.mps.synchronize()
        return {"text": self.vocab.indices2label(hypothesis.seq), "token_ids": hypothesis.seq,
                "beam_score": score, "seconds": time.perf_counter() - started,
                "input_size_after_author_transform": list(tensor.shape[-2:]),
                "length_limit_reached": len(hypothesis.seq) >= self.search["max_len"] - 1,
                "eos_status": "author_beam_API_does_not_expose_EOS_flag"}

    def close(self):
        self.model = None
        gc.collect()


class UniMuMERBackend:
    """Author weights/prompt/sampling, ported from vLLM to MLX on this Mac.

    The 4-bit conversion and runtime differ from the original BF16/vLLM result.
    This adapter is therefore explicitly labeled a Mac deployment comparison.
    """
    PROMPT = "I have an image of a handwritten mathematical expression. Please write out the expression of the formula in the image using LaTeX format."

    def __init__(self, model_path, *, max_new_tokens=2048):
        from nir_uq.mlx_backend import MLXQwenBackend
        self.backend = MLXQwenBackend(str(model_path), revision=None, device="metal",
                                      min_pixels=3136, max_pixels=12845056,
                                      local_files_only=True, prefill_step_size=0)
        self.max_new_tokens = max_new_tokens
        self.info = {**self.backend.info, "name": "unimumer", "prompt": self.PROMPT,
                     "system_prompt": "You are a helpful assistant.", "temperature": 0.2,
                     "top_p": 0.8, "top_k": 50, "max_new_tokens": max_new_tokens,
                     "adaptation": "author_weights_4bit_MLX_native_processor_bounds_not_exact_BF16_vLLM_reproduction"}

    def generate(self, image, *, seed=7):
        from mlx_lm.sample_utils import make_sampler
        b, temperature = self.backend, 0.2
        mx = b.mx
        mx.random.seed(seed)
        mx.synchronize()
        mx.reset_peak_memory()
        started = time.perf_counter()
        messages = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.PROMPT}]}]
        prompt = b.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = b.processor(text=[prompt], images=[image], padding=True, return_tensors="np")
        values = {key: mx.array(value) for key, value in encoded.items() if isinstance(value, b.np.ndarray)}
        input_ids, pixels = values.pop("input_ids"), values.pop("pixel_values")
        mask = values.pop("attention_mask", None)
        steps = b.generate_step(input_ids, b.model, pixels, mask, max_tokens=self.max_new_tokens,
                                temperature=temperature, top_p=0.8,
                                sampler=make_sampler(temp=temperature, top_p=0.8, top_k=50),
                                repetition_penalty=None, logits_processors=[], prefill_step_size=None,
                                kv_bits=None, **values)
        ids = []
        try:
            for token, _ in steps:
                ids.append(int(token))
                if ids[-1] in b.eos_ids:
                    break
                if len(ids) >= self.max_new_tokens:
                    break
        finally:
            if hasattr(steps, "close"):
                steps.close()
        terminated = bool(ids and ids[-1] in b.eos_ids)
        text = b.processor.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        mx.synchronize()
        result = {"text": text, "token_ids": ids, "terminated": terminated,
                  "length_limit_reached": not terminated, "seconds": time.perf_counter() - started,
                  "peak_mlx_memory_bytes": int(mx.get_peak_memory()), "seed": seed,
                  "input_tokens": int(input_ids.shape[-1])}
        del steps, values, encoded, input_ids, pixels, mask
        gc.collect()
        mx.clear_cache()
        return result

    def close(self):
        self.backend.close()
