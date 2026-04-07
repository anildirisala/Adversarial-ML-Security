from __future__ import annotations

import torch


def confidence_guard(logits: torch.Tensor, threshold: float) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    max_probs, labels = probs.max(dim=1)
    reject_label = torch.full_like(labels, -1)
    return torch.where(max_probs >= threshold, labels, reject_label)
