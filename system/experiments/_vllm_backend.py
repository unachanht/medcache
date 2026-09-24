"""OpenAI-compatible vLLM backend for MedCache experiments on models that cannot do transformers-level KV
surgery (e.g. Qwen3.6, a hybrid linear/full-attention MoE). Reuse here is ENGINE-MANAGED (vLLM automatic
prefix caching), not manual cache ops — so the load-bearing signal is
`usage.prompt_tokens_details.cached_tokens`: how many prompt tokens were served from the engine's prefix
cache. A repeated fixed system prefix (the expert guideline) should report cached_tokens > 0 on the 2nd+ call.

Interface mirrors Qwen3.generate(): `.chat(system, user, max_tokens) -> (text, latency)`. After each call,
`self.last` holds {prompt_tokens, completion_tokens, cached_tokens, ttft, finish_reason}. We read the
assistant `content` only (a reasoning parser routes thinking to `reasoning_content`, which we ignore) and
strip any residual <think> block; thinking is disabled via chat_template_kwargs.
"""
from __future__ import annotations

import os
import re
import time

from openai import OpenAI

# Qwen-only: chat_template_kwargs (enable_thinking) is rejected by Mistral tokenizers -> set this to skip it.
_NO_TMPL_KWARGS = bool(os.environ.get("MEDCACHE_NO_TEMPLATE_KWARGS"))

_THINK = re.compile(r"<think>.*?</think>", re.S)


class VLLMBackend:
    def __init__(self, base_url, model, name=None, enable_thinking=False):
        # bounded per-request timeout + built-in retries: a rare stalled stream fails fast and retries
        # instead of wedging a whole run (default OpenAI timeout is ~600s -> one hang stalls a batch loop).
        self.client = OpenAI(base_url=base_url, api_key="unused", timeout=90.0, max_retries=2)
        self.model = model
        self.name = name or f"vllm:{model}"
        self.enable_thinking = enable_thinking
        self.last = {}

    def chat(self, system, user, max_tokens=96, stream=True, temperature=0):
        """Return (text, latency_s). Streaming (default) additionally records true TTFT in self.last."""
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})
        kw = dict(model=self.model, messages=msgs, temperature=temperature, max_tokens=max_tokens)
        if not _NO_TMPL_KWARGS:
            kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}
        t0 = time.perf_counter()
        ttft = None
        usage = None
        finish = None
        try:
            if stream:
                resp = self.client.chat.completions.create(stream=True,
                                                           stream_options={"include_usage": True}, **kw)
                pieces = []
                for ch in resp:
                    if getattr(ch, "usage", None) is not None:
                        usage = ch.usage
                    if not ch.choices:
                        continue
                    if ch.choices[0].finish_reason:
                        finish = ch.choices[0].finish_reason
                    piece = getattr(ch.choices[0].delta, "content", None)  # ignore reasoning_content
                    if piece:
                        if ttft is None:
                            ttft = time.perf_counter() - t0
                        pieces.append(piece)
                text = "".join(pieces)
            else:
                resp = self.client.chat.completions.create(**kw)
                text = resp.choices[0].message.content or ""
                usage = resp.usage
                finish = resp.choices[0].finish_reason
        except Exception as e:  # noqa: BLE001  timeout / stream stall / context-length 400
            import sys as _sys
            try:  # salvage: one non-streaming retry, recency-truncated to fit the 32k window (~3 chars/tok).
                s2 = (system or "")[:32000]                 # keep guideline head
                u2 = user[-38000:]                          # keep the tail -> most recent facts + the question
                m2 = ([{"role": "system", "content": s2}] if s2 else []) + [{"role": "user", "content": u2}]
                kw2 = dict(model=self.model, messages=m2, temperature=0, max_tokens=min(max_tokens, 512))
                if not _NO_TMPL_KWARGS:
                    kw2["extra_body"] = {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}
                r = self.client.chat.completions.create(**kw2)
                text = r.choices[0].message.content or ""
                usage = r.usage
                finish = r.choices[0].finish_reason
                print(f"[vllm.chat] salvaged via truncation after {type(e).__name__}", file=_sys.stderr, flush=True)
            except Exception as e2:  # noqa: BLE001
                print(f"[vllm.chat] failed after salvage: {type(e).__name__}: {str(e2)[:300]}",
                      file=_sys.stderr, flush=True)
                text, finish = "", "error"
        latency = time.perf_counter() - t0

        cached = 0
        pt = ct = None
        if usage is not None:
            pt = getattr(usage, "prompt_tokens", None)
            ct = getattr(usage, "completion_tokens", None)
            ptd = getattr(usage, "prompt_tokens_details", None)
            if ptd is not None:
                cached = getattr(ptd, "cached_tokens", 0) or 0
        self.last = {"prompt_tokens": pt, "completion_tokens": ct, "cached_tokens": cached,
                     "ttft": ttft, "finish_reason": finish}
        return _THINK.sub("", text).strip(), latency

    def ping(self):
        """True only when the OpenAI-compatible server is reachable."""
        try:
            response = self.client.models.list()
            models = getattr(response, "data", None) or []
            return bool(models), [getattr(model, "id", None) for model in models]
        except Exception as e:  # noqa: BLE001
            return False, repr(e)[:200]
