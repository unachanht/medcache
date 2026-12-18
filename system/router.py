"""Frozen-encoder owner gate used by the reproduction experiments.

The gate has two heads over the same frozen question embedding:

* the owner head (softmax) predicts which specialty memory holds the evidence;
* the path head (one sigmoid score per specialty) predicts which specialties
  the question needs. When more than one specialty passes the threshold the
  question takes the multi-specialist path, otherwise the single-reader path.

Both heads see only the question text at test time. Labels are used for the
training folds only, with patients kept disjoint between folds.
"""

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


def fit_multilabel(
    features: torch.Tensor,
    targets: torch.Tensor,
    dim: int,
    nout: int,
    epochs: int = 400,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> MLPHead:
    """Same head as fit_softmax, trained with one independent sigmoid per specialty."""
    head = MLPHead(dim, nout)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    objective = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = objective(head(features), targets)
        loss.backward()
        optimizer.step()
    return head


def select_path(scores, tau: float = 0.5) -> str:
    """Return "cross" when more than one specialty score passes tau, else "local"."""
    return "cross" if sum(1 for value in scores if float(value) >= tau) > 1 else "local"


def patient_folds(owner_patients, all_patients, seed: int = 0, k: int = 5) -> list[set]:
    """Patient-disjoint folds.

    Patients with an owner-labelled question are assigned first, exactly as the
    owner gate has always done, so its folds do not change. Any remaining
    patients are spread over the same folds.
    """
    import random

    first = sorted(set(owner_patients))
    random.Random(seed).shuffle(first)
    folds = [set(first[i::k]) for i in range(k)]
    rest = sorted(set(all_patients) - set(first))
    random.Random(seed).shuffle(rest)
    for i in range(k):
        folds[i] |= set(rest[i::k])
    return folds


def cross_validated_gate(
    features: torch.Tensor,
    patients: list,
    owner_labels: list,
    path_targets: torch.Tensor,
    folds: list[set],
    tau: float = 0.5,
) -> dict:
    """Out-of-fold gate outputs for every question.

    features      [n, dim] frozen question embeddings
    patients      patient id of each question
    owner_labels  owner specialty index, or None when a question has no owner label
    path_targets  [n, n_specialties] multi-hot: the specialties a question needs
    folds         patient-disjoint folds, e.g. from patient_folds

    Returns owner (index), owner_conf, path_scores and path ("local"/"cross")
    for each question, each predicted by heads that never saw that patient.
    """
    n, dim = features.shape
    nspec = path_targets.shape[1]
    owner = [None] * n
    owner_conf = [0.0] * n
    path_scores = [None] * n
    # Owner heads are fitted first, in fold order, so their random
    # initialisation is the same as when the gate had a single head.
    for fold in folds:
        train = [i for i in range(n) if patients[i] not in fold and owner_labels[i] is not None]
        test = [i for i in range(n) if patients[i] in fold]
        if not train or not test:
            continue
        head = fit_softmax(features[train], torch.tensor([owner_labels[i] for i in train]), dim, nspec)
        with torch.no_grad():
            probs = torch.softmax(head(features[test]), -1)
        for row, i in enumerate(test):
            conf, index = probs[row].max(0)
            owner[i] = index.item()
            owner_conf[i] = conf.item()
    for fold in folds:
        train = [i for i in range(n) if patients[i] not in fold]
        test = [i for i in range(n) if patients[i] in fold]
        if not train or not test:
            continue
        head = fit_multilabel(features[train], path_targets[train].float(), dim, nspec)
        with torch.no_grad():
            scores = torch.sigmoid(head(features[test]))
        for row, i in enumerate(test):
            path_scores[i] = [round(v, 4) for v in scores[row].tolist()]
    path = [select_path(sc, tau) if sc is not None else "local" for sc in path_scores]
    return {"owner": owner, "owner_conf": owner_conf, "path_scores": path_scores, "path": path}
