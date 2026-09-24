"""vLLM/APC backend for the unified harness — engine-managed prefix caching (real serving metrics).

Duck-typed to HFBackend, but reuse is ENGINE-MANAGED via vLLM automatic prefix caching: the guideline module
is the SYSTEM prefix (cached across patients), the patient evidence + question is the USER suffix (always
re-prefilled). On ONE APC-on server: `expert_cached` shares the module prefix (a HIT once warm); `expert_fresh`
prepends a unique nonce so the prefix is a forced MISS (re-prefill) — the honest APC-off proxy without a
second server.

MEASURED REALITY (vLLM 0.25, 2026-07-14): this build does NOT populate `usage.prompt_tokens_details.cached_tokens`
(stays 0 even on a confirmed hit), so `reused_prefix_tokens` is unreliable — **the reuse signal is TTFT**
(a warm prefix hit prefills ~2x faster than a length-matched miss). Efficiency comparisons must therefore use
TTFT / latency, and require proper warm-up (discard the first calls) + guideline modules large enough that
prefill dominates (small ~200-tok modules prefill in <100ms cached or fresh -> no measurable APC saving).

Requires a running server (see EXPERIMENT_PLAN step 1):
  CUDA_VISIBLE_DEVICES=<gpu> HF_HOME=/data/hf_home vllm serve <model> \
    --served-model-name <name> --enable-prefix-caching --port <port> --gpu-memory-utilization 0.55 \
    --max-model-len 16384 --trust-remote-code
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
from _vllm_backend import VLLMBackend as _Client  # noqa: E402
from pipeline.expert_executor import (QUESTION, expert_answer_patterns,  # noqa: E402
                                      composite_answer_patterns, completion_satisfied)


class VLLMHarnessBackend:
    def __init__(self, cfg):
        m = cfg["model"]
        self.client = _Client(m["vllm_base_url"], m.get("vllm_served_name", "qwen30b"))
        self._mod_tok = {}
        self._nonce = 0
        wait_seconds = float(os.environ.get("MEDCACHE_SERVER_WAIT_SECONDS", "900"))
        deadline = time.monotonic() + wait_seconds
        detail = None
        while True:
            ok, detail = self.client.ping()
            if ok:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"vLLM server not ready at {m['vllm_base_url']}: {detail}"
                )
            time.sleep(5)

        from transformers import AutoTokenizer

        tokenizer_id = os.environ.get("MEDCACHE_TOKENIZER", m["id"])
        allow_download = os.environ.get("MEDCACHE_ALLOW_TOKENIZER_DOWNLOAD") == "1"
        try:
            self._tok = AutoTokenizer.from_pretrained(
                tokenizer_id,
                local_files_only=not allow_download,
            )
        except OSError as exc:
            raise RuntimeError(
                f"Tokenizer '{tokenizer_id}' is unavailable locally. Set "
                "MEDCACHE_TOKENIZER to a local tokenizer directory, or set "
                "MEDCACHE_ALLOW_TOKENIZER_DOWNLOAD=1."
            ) from exc

    def ntok(self, s):
        return len(self._tok(s, add_special_tokens=False).input_ids)

    def prewarm(self, module_texts):
        """Send each module once so its prefix is resident in the engine prefix cache."""
        t0 = time.perf_counter()
        for c, txt in module_texts.items():
            self._mod_tok[c] = self.ntok(txt)
            self.client.chat(txt, "ok", max_tokens=1)
        return time.perf_counter() - t0

    def module_tokens(self):
        return dict(self._mod_tok)

    def _meta(self, text, latency, patterns):
        u = self.client.last
        prompt = u.get("prompt_tokens") or 0
        cached = u.get("cached_tokens") or 0
        dec = u.get("completion_tokens")
        dec = dec if dec is not None else self.ntok(text)
        return {"text": text, "latency_s": latency, "ttft_s": u.get("ttft"),
                "context_tokens": prompt, "forward_prefill_tokens": max(prompt - cached, 0),
                "reused_prefix_tokens": cached, "decode_tok": dec,
                "truncated": int(u.get("finish_reason") == "length"),
                "has_answer_line": int(completion_satisfied(text, patterns))}

    def _user(self, criterion, evidence_text):
        return evidence_text + "\n" + QUESTION[criterion]

    def expert_cached(self, criterion, evidence_text, module_text, max_new=None):
        patterns = expert_answer_patterns(criterion)
        t0 = time.perf_counter()
        text, _ = self.client.chat(module_text, self._user(criterion, evidence_text), max_tokens=max_new or 200)
        return self._meta(text, time.perf_counter() - t0, patterns)

    def expert_fresh(self, criterion, evidence_text, module_text, max_new=None):
        """Force an APC MISS with a unique nonce prefix -> full re-prefill (the honest APC-off proxy)."""
        patterns = expert_answer_patterns(criterion)
        self._nonce += 1
        t0 = time.perf_counter()
        text, _ = self.client.chat(f"[req-{self._nonce}]\n" + module_text,
                                   self._user(criterion, evidence_text), max_tokens=max_new or 200)
        return self._meta(text, time.perf_counter() - t0, patterns)

    def composite(self, prompt, max_new=None, criteria=None):
        patterns = composite_answer_patterns(criteria or [])
        t0 = time.perf_counter()
        text, _ = self.client.chat("", prompt, max_tokens=max_new or 600)
        return self._meta(text, time.perf_counter() - t0, patterns)
