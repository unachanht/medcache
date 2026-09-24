"""Shared Qwen3-30B-A3B loader + log-prob / generation helpers for the
2026-05-28 autonomous experiment batch (E_contam, E_base_model, E_pipeline_min).

Design notes
------------
* Uses HF_HOME when provided, otherwise the standard user cache.
* Pins the whole model onto a SINGLE free H200. A 30B-A3B MoE in bf16 is ~61 GB
  of weights; one 143 GB H200 holds it plus a large KV cache. Single-device
  placement is required for the KV-cache surgery in E_base_model (cache.crop on
  a sharded model is painful and position-fragile).
* bf16 (NOT fp16): Qwen3 is trained/served in bf16; fp16 risks overflow in the
  MoE router logits.

This module deliberately does NOT touch the repo's model.py / model_backend.py
(those are tuned for small models on MPS). New code, new directory.
"""

from __future__ import annotations

import copy
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402  (import after HF_HOME is set)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

INSTRUCT_ID = os.environ.get("MEDCACHE_MODEL", "Qwen/Qwen3.6-35B-A3B")  # paper default; env enables cross-model runs
BASE_ID = "Qwen/Qwen3-30B-A3B-Base"


def freest_gpu(min_free_gb: float = 70.0) -> int:
    """Return the index of the GPU with the most free memory.

    30B bf16 needs ~61 GB; require >= min_free_gb to be safe. Raises if none
    qualifies (so we fail loudly rather than OOM mid-load).
    """
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    rows = []
    for line in out.strip().splitlines():
        idx, free = line.split(",")
        rows.append((int(idx), float(free) / 1024.0))  # GiB
    rows.sort(key=lambda r: -r[1])
    best_idx, best_free = rows[0]
    if best_free < min_free_gb:
        raise RuntimeError(
            f"no GPU with >= {min_free_gb} GiB free; freest is cuda:{best_idx} "
            f"with {best_free:.1f} GiB. GPUs: {rows}"
        )
    return best_idx


class Qwen3:
    """One loaded model + tokenizer pinned to a single GPU."""

    def __init__(self, model_id: str, gpu: int | None = None, dtype=torch.bfloat16,
                 device_map=None, max_memory=None):
        # Single-GPU (default): device_map={"": gpu}. Multi-GPU shard: pass device_map="auto" + max_memory
        # restricting placement to chosen GPUs (e.g. {4:"35GiB",5:"35GiB", others:"0GiB", "cpu":"120GiB"}).
        if device_map is None:
            if gpu is None:
                gpu = freest_gpu()
            self.gpu = gpu
            device_map = {"": gpu}
        else:
            self.gpu = None
        self.model_id = model_id
        self.is_instruct = "Instruct" in model_id
        t0 = time.perf_counter()
        _tkw = {"fix_mistral_regex": True} if ("mistral" in model_id.lower() or "ministral" in model_id.lower()) else {}  # correct number pre-tokenization
        self.tok = AutoTokenizer.from_pretrained(model_id, **_tkw)
        kw = {"max_memory": max_memory} if max_memory is not None else {}
        self.mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map=device_map, **kw)
        self.mdl.eval()
        self.device = self.mdl.get_input_embeddings().weight.device   # input device (shard-safe)
        self.load_s = time.perf_counter() - t0

    # -- prompt construction ------------------------------------------------

    def build_prompt(self, user_text: str, system: str | None = None) -> str:
        """Instruct -> chat template; Base -> raw text (no template).

        This asymmetry is the whole point of E_base_model: the base model has no
        chat template / RLHF, so we prompt it as a plain completion engine.
        """
        if self.is_instruct:
            msgs = []
            if system:
                msgs.append({"role": "system", "content": system})
            msgs.append({"role": "user", "content": user_text})
            return self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
            )
        # base model: just the text, optionally with the system text prepended
        return (system + "\n\n" if system else "") + user_text

    # -- generation ---------------------------------------------------------

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 96,
                 past_key_values=None, attention_mask=None,
                 add_special_tokens: bool = True) -> tuple[str, float]:
        ids = self.tok(prompt, return_tensors="pt",
                       add_special_tokens=add_special_tokens).input_ids.to(self.device)
        plen = ids.shape[1]
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False,
                      pad_token_id=self.tok.eos_token_id)
        if past_key_values is not None:
            kwargs["past_key_values"] = past_key_values
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        t0 = time.perf_counter()
        out = self.mdl.generate(ids, **kwargs)
        latency = time.perf_counter() - t0
        text = self.tok.decode(out[0, plen:], skip_special_tokens=True).strip()
        return text, latency

    # -- log-prob scoring (for E_contam perturbation test) ------------------

    @torch.inference_mode()
    def token_logprobs(self, text: str, prefix: str = "",
                       add_special_tokens: bool = True):
        """Per-token log-probs of `text` (the region AFTER `prefix`).

        Returns (mean_nll, logprobs_tensor) where logprobs are the model's
        log P(actual_token | preceding) for each token in the `text` region.
        Used to detect memorization: a memorized instance gets anomalously high
        log-prob (NLL -> 0), especially on distinctive tokens.
        """
        full = prefix + text
        ids = self.tok(full, return_tensors="pt",
                       add_special_tokens=add_special_tokens).input_ids.to(self.device)
        if prefix:
            pref_ids = self.tok(prefix, return_tensors="pt",
                                add_special_tokens=add_special_tokens).input_ids
            start = pref_ids.shape[1]
        else:
            start = 0
        logits = self.mdl(ids).logits[0]  # [S, V]
        logp = torch.log_softmax(logits[:-1].float(), dim=-1)  # predicts token t+1
        targets = ids[0, 1:]  # [S-1]
        tok_lp = logp[torch.arange(targets.shape[0]), targets]  # [S-1]
        # token i in `text` region is target index (start-1 .. ) — target j
        # corresponds to predicting ids[j+1]; we want j+1 >= start, i.e. j >= start-1.
        region = tok_lp[max(start - 1, 0):]
        mean_nll = (-region.mean()).item()
        return mean_nll, region


def clone_cache(cache):
    """Grad-safe deep clone of a DynamicCache.

    cache_ops.clone_cache uses copy.deepcopy, which raises on KV tensors that
    track autograd (non-leaf). We shallow-copy the container + layer objects and
    replace each K/V with .detach().clone(), which works regardless of grad state
    or inference-tensor status. Mirrors the cache.layers[L].keys/.values API that
    cache_ops already relies on.
    """
    new = copy.copy(cache)
    new.layers = [copy.copy(layer) for layer in cache.layers]
    for layer in new.layers:
        layer.keys = layer.keys.detach().clone()
        layer.values = layer.values.detach().clone()
    return new


class Qwen3Backend:
    """Adapter so a loaded Qwen3 satisfies the repo's LLMBackend protocol:
    .name and .generate(prompt, max_new_tokens) -> (text, latency_s).

    Wraps the raw `prompt` (built by archs/render_prompt as a plain instruction
    string) in the Instruct chat template — the proper way to prompt the model.
    """

    def __init__(self, model_id: str = INSTRUCT_ID, gpu: int | None = None):
        self.m = Qwen3(model_id, gpu=gpu)
        self.name = f"hf:{model_id}"

    def generate(self, prompt: str, max_new_tokens: int = 96) -> tuple[str, float]:
        return self.m.generate(self.m.build_prompt(prompt), max_new_tokens=max_new_tokens)

    def token_count(self, prompt: str) -> int:
        return self.m.tok(self.m.build_prompt(prompt), return_tensors="pt").input_ids.shape[1]


def load_instruct(gpu: int | None = None) -> "Qwen3":
    return Qwen3(INSTRUCT_ID, gpu=gpu)


def load_base(gpu: int | None = None) -> "Qwen3":
    return Qwen3(BASE_ID, gpu=gpu)
