"""Small-memory Qwen2.5-VL backend for Apple Silicon, with per-token logprobs.

Calls the public low-level generate_step API of mlx-vlm 0.3.12. The high-level
text stream is intentionally not used: it suppresses EOS and emits a final
duplicate token. Upstream returns pre-temperature logprobs; we normalize them
to the SAME temperature distribution used by our explicit sampler.
"""

import gc
from importlib.metadata import version
import itertools
import json
import math
from pathlib import Path
import platform
import re
import time

from .io_utils import fingerprint, sha256_file


def scaled_selected_logprob(mx, raw_logprobs, token_id: int, temperature: float) -> float:
    vector = raw_logprobs.astype(mx.float32).reshape(-1)
    # Greedy base transcription is not used in the LNPE estimate. Keep ordinary
    # model probabilities for it, rather than a degenerate argmax distribution.
    scaled = vector / temperature if temperature > 0 else vector
    value = scaled[token_id] - mx.logsumexp(scaled)
    mx.eval(value)
    result = float(value.item())
    if not math.isfinite(result) or result > 1e-5:
        raise RuntimeError("Non-finite or positive selected-token logprob")
    return result


def collect_tokens(mx, steps, eos_ids: set[int], temperature: float, max_tokens: int):
    ids, logs = [], []
    try:
        for token, raw_logprobs in itertools.islice(steps, max_tokens):
            token = int(token)
            ids.append(token)
            logs.append(scaled_selected_logprob(mx, raw_logprobs, token, temperature))
            if token in eos_ids:
                break
    finally:
        if hasattr(steps, "close"):
            steps.close()
    return ids, logs, bool(ids and ids[-1] in eos_ids)


class MLXQwenBackend:
    def __init__(self, model_id: str, *, revision: str | None, device: str,
                 min_pixels: int, max_pixels: int, local_files_only: bool = False,
                 prefill_step_size: int = 0, cache_limit_mb: int = 256,
                 model_cache_dir: str | None = None):
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            raise RuntimeError("This MLX profile requires an Apple Silicon Mac")
        if device not in {"auto", "mps", "metal"}:
            raise ValueError("MLX uses Metal: choose auto, mps or metal, not CUDA")
        if version("mlx-vlm") != "0.3.12":
            raise RuntimeError("Install the separate requirements-mac.txt environment (mlx-vlm==0.3.12)")
        import mlx.core as mx
        import numpy as np
        from huggingface_hub import snapshot_download
        from mlx_vlm.generate import generate_step
        from mlx_vlm.utils import load_model
        from transformers import AutoProcessor

        if not mx.metal.is_available():
            raise RuntimeError("Metal is not accessible. Run from the normal macOS Terminal, not a restricted process.")
        mx.set_default_device(mx.gpu)
        # Limit the allocator CACHE, not system RAM or the model working set.
        # No attempt is made to raise the macOS wired-memory safety limit.
        mx.set_cache_limit(cache_limit_mb * 1024 * 1024)
        model_path = Path(model_id).expanduser()
        if not model_path.is_dir():
            model_path = Path(snapshot_download(
                model_id, revision=revision, local_files_only=local_files_only,
                cache_dir=model_cache_dir,
                allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken"],
            ))
        config = json.loads((model_path / "config.json").read_text())
        if config.get("model_type") != "qwen2_5_vl":
            raise ValueError("This backend supports Qwen2.5-VL, not arbitrary MLX models")
        quantization = config.get("quantization") or config.get("quantization_config")
        if not quantization or quantization.get("bits") != 4:
            raise ValueError("The Mac 16 GB profile requires a 4-bit Qwen2.5-VL checkpoint")
        generation_path = model_path / "generation_config.json"
        generation_config = json.loads(generation_path.read_text()) if generation_path.exists() else {}
        self.mx, self.np, self.generate_step = mx, np, generate_step
        self.prefill_step_size = prefill_step_size
        self.model = load_model(model_path, lazy=False, trust_remote_code=False)
        # Use the native processor with explicit image bounds and NumPy tensors.
        # Do not load a second copy of model weights through Transformers.
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=False, use_fast=False,
            min_pixels=min_pixels, max_pixels=max_pixels,
        )
        eos = generation_config.get("eos_token_id", config.get("eos_token_id"))
        if eos is None:
            eos = self.processor.tokenizer.eos_token_id
        self.eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        if not self.eos_ids:
            raise ValueError("EOS ids must be available")
        immutable_revision = model_path.name if re.fullmatch(r"[a-f0-9]{40}", model_path.name) else None
        if immutable_revision is None:
            immutable_revision = fingerprint({path.name: sha256_file(path) for path in sorted(model_path.glob("*.safetensors"))})
        processor_hash = fingerprint({
            path.name: sha256_file(path) for path in sorted(model_path.iterdir())
            if path.is_file() and path.suffix in {".json", ".txt", ".jinja", ".model", ".tiktoken"}
        })
        self.info = {
            "backend": "mlx", "model_id": model_id, "resolved_revision": immutable_revision,
            "processor_files_sha256": processor_hash,
            "processor_class": type(self.processor).__name__,
            "tokenizer_class": type(self.processor.tokenizer).__name__,
            "mlx_version": version("mlx"), "mlx_vlm_version": version("mlx-vlm"),
            "mlx_lm_version": version("mlx-lm"), "transformers_version": version("transformers"),
            "device": "metal", "quantization": quantization,
            "min_pixels": min_pixels, "max_pixels": max_pixels,
            "prefill_step_size": prefill_step_size, "cache_limit_mb": cache_limit_mb,
            "eos_token_ids": sorted(self.eos_ids), "kv_cache_quantization": None,
        }

    def generate(self, image, prompt: str, *, temperature: float,
                 max_new_tokens: int, seed: int) -> dict:
        mx = self.mx
        mx.random.seed(seed)
        mx.synchronize()
        mx.reset_peak_memory()
        start = time.perf_counter()
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt},
        ]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = self.processor(text=[text], images=[image], padding=True, return_tensors="np")
        inputs = {key: mx.array(value) for key, value in encoded.items() if isinstance(value, self.np.ndarray)}
        input_ids = inputs.pop("input_ids")
        pixel_values = inputs.pop("pixel_values")
        mask = inputs.pop("attention_mask", None)
        input_tokens = int(input_ids.shape[-1])
        # In this pinned release Qwen2.5-VL stores multimodal RoPE positions for
        # the whole prompt, but later prefill chunks can take the decode-position
        # path. Do not let a memory optimization silently change image positions.
        # Bounded visual resolution keeps full-prompt prefill small on this Mac.
        if self.prefill_step_size and input_tokens > self.prefill_step_size:
            raise ValueError("Chunked Qwen2.5-VL prefill is disabled for positional fidelity; use --prefill-step-size 0")

        def sampler(logprobs):
            logits = logprobs.astype(mx.float32)
            return mx.argmax(logits, axis=-1) if temperature == 0 else mx.random.categorical(logits / temperature)

        steps = self.generate_step(
            input_ids, self.model, pixel_values, mask,
            max_tokens=max_new_tokens, temperature=temperature, top_p=1.0,
            repetition_penalty=None, logits_processors=[], sampler=sampler,
            prefill_step_size=self.prefill_step_size or None, kv_bits=None, **inputs,
        )
        ids, logs, terminated = collect_tokens(mx, steps, self.eos_ids, temperature, max_new_tokens)
        answer = self.processor.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        mx.synchronize()
        result = {
            "text": answer, "token_ids": ids, "token_logprobs": logs,
            "input_tokens": input_tokens, "output_tokens": len(ids), "seed": seed,
            "seconds": time.perf_counter() - start, "terminated": terminated,
            "peak_mlx_memory_bytes": int(mx.get_peak_memory()),
            "logprob_distribution": "temperature_scaled_decoding_distribution" if temperature > 0 else "base_model_distribution",
        }
        del steps, inputs, encoded, input_ids, pixel_values, mask
        gc.collect()
        mx.clear_cache()
        return result

    def close(self):
        self.mx.synchronize()
        self.model = None
        self.processor = None
        gc.collect()
        self.mx.clear_cache()
