from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn


def train_epoch(
    model: torch.nn.Module,
    loader,
    optimizer,
    device: torch.device,
    attack_fn: Optional[Callable] = None,
) -> float:
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if attack_fn is not None:
            x = attack_fn(model, x, y)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


def evaluate(model: torch.nn.Module, loader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    return correct / total if total else 0.0
