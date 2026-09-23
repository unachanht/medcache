"""Reader/judge clients (OpenAI-compatible vLLM) + usage accounting. Thread-local; judge separately
pinnable so cross-model sweeps stay comparable. Every call's exact usage accumulates in USAGE."""
from __future__ import annotations

import collections
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))

_tl = threading.local()
USAGE = collections.Counter()
_LOCK = threading.Lock()


def reader(cfg):
    if getattr(_tl, "r_key", None) != (cfg.reader_url, cfg.reader_model):
        from _vllm_backend import VLLMBackend
        _tl.r = VLLMBackend(cfg.reader_url, cfg.reader_model)
        _tl.r_key = (cfg.reader_url, cfg.reader_model)
    return _tl.r


def judge_client(cfg):
    if not cfg.judge_url:
        return reader(cfg)
    if getattr(_tl, "j_key", None) != (cfg.judge_url, cfg.judge_model):
        from _vllm_backend import VLLMBackend
        _tl.j = VLLMBackend(cfg.judge_url, cfg.judge_model)
        _tl.j_key = (cfg.judge_url, cfg.judge_model)
    return _tl.j


def chat(cfg, system, user, max_tokens, kind="reader"):
    cli = reader(cfg) if kind == "reader" else judge_client(cfg)
    t0 = time.perf_counter()
    text, _ = cli.chat(system, user, max_tokens=max_tokens)
    u = cli.last
    with _LOCK:
        USAGE[f"{kind}_calls"] += 1
        USAGE[f"{kind}_prompt_tok"] += u.get("prompt_tokens") or 0
        USAGE[f"{kind}_completion_tok"] += u.get("completion_tokens") or 0
        USAGE[f"{kind}_wall_ms"] += int((time.perf_counter() - t0) * 1000)
    return (text or "").strip()
