from __future__ import annotations

import torch
import torch.nn as nn

from src.core.train import train_epoch


def train_substitute_model(victim_model, substitute_model, query_loader, epochs, lr, device):
    victim_model.eval()
    substitute_model.train()
    optimizer = torch.optim.Adam(substitute_model.parameters(), lr=lr)

    for _ in range(epochs):
        for x, _ in query_loader:
            x = x.to(device)
            with torch.no_grad():
                pseudo_labels = victim_model(x).argmax(dim=1)

            optimizer.zero_grad()
            logits = substitute_model(x)
            loss = nn.CrossEntropyLoss()(logits, pseudo_labels)
            loss.backward()
            optimizer.step()

    return substitute_model
