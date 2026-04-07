from __future__ import annotations

import random

import torch


def label_flip_batch(y: torch.Tensor, num_classes: int, flip_fraction: float) -> torch.Tensor:
    if flip_fraction <= 0:
        return y

    y_poisoned = y.clone()
    n = len(y)
    k = int(n * flip_fraction)
    indices = random.sample(range(n), k=k)

    for i in indices:
        current = int(y_poisoned[i].item())
        new_label = random.choice([c for c in range(num_classes) if c != current])
        y_poisoned[i] = new_label

    return y_poisoned
