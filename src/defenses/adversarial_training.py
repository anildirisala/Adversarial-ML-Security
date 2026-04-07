from __future__ import annotations

from functools import partial

from src.attacks.evasion import fgsm_attack
from src.core.train import train_epoch


def adversarial_train_epoch(model, loader, optimizer, device, epsilon: float):
    attack_fn = partial(fgsm_attack, epsilon=epsilon)
    return train_epoch(model, loader, optimizer, device, attack_fn=attack_fn)
