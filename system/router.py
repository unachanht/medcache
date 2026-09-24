"""Frozen-encoder owner gate used by the reproduction experiments."""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F


class Embed:
    """Cached mean-pooled last-hidden-state embedding."""

    def __init__(self, model, max_len: int = 256, batch: int = 16):
        self.m = model
        self.max_len = max_len
        self.batch = batch
        self.cache: dict[str, torch.Tensor] = {}
        self.fwd_s = 0.0
        if self.m.tok.pad_token is None:
            self.m.tok.pad_token = self.m.tok.eos_token

    @torch.inference_mode()
    def _encode(self, texts: list[str]) -> torch.Tensor:
        batches = []
        for start in range(0, len(texts), self.batch):
            encoded = self.m.tok(
                texts[start : start + self.batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_len,
            ).to(self.m.device)
            before = time.perf_counter()
            hidden = self.m.mdl(**encoded, output_hidden_states=True).hidden_states[-1]
            self.fwd_s += time.perf_counter() - before
            mask = encoded.attention_mask.unsqueeze(-1).to(hidden.dtype)
            batches.append(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).float().cpu())
        return torch.cat(batches, dim=0)

    def batch_embed(self, texts: list[str]) -> torch.Tensor:
        missing = [text for text in dict.fromkeys(texts) if text not in self.cache]
        if missing:
            for text, vector in zip(missing, self._encode(missing)):
                self.cache[text] = vector
        return torch.stack([self.cache[text] for text in texts])


class MLPHead(torch.nn.Module):
    def __init__(self, dim: int, nout: int, hidden: int = 256):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, nout),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(F.normalize(values, dim=-1))


def fit_softmax(
    features: torch.Tensor,
    labels: torch.Tensor,
    dim: int,
    nout: int,
    epochs: int = 400,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> MLPHead:
    head = MLPHead(dim, nout)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    objective = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = objective(head(features), labels)
        loss.backward()
        optimizer.step()
    return head
