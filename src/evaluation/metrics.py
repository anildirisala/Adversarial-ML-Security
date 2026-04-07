from __future__ import annotations

from math import sqrt
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F


def pct(x: float) -> float:
    return round(100.0 * x, 2)


def attack_success_rate(clean_acc: float, adv_acc: float) -> float:
    if clean_acc <= 0:
        return 0.0
    return max(0.0, (clean_acc - adv_acc) / clean_acc)


def robustness_score(clean_acc: float, adv_acc: float, extraction_gap: float) -> float:
    robust_component = max(0.0, adv_acc / max(clean_acc, 1e-8))
    extraction_component = max(0.0, 1.0 - extraction_gap)
    return round(0.5 * robust_component + 0.5 * extraction_component, 4)


def weighted_security_score(
    clean_acc: float,
    defended_adv_acc: float,
    extraction_gap: float,
    reject_rate: float,
    robustness_weight: float,
    extraction_weight: float,
    detection_weight: float,
) -> float:
    total = robustness_weight + extraction_weight + detection_weight
    if total <= 0:
        return 0.0

    robust_component = max(0.0, defended_adv_acc / max(clean_acc, 1e-8))
    extraction_component = max(0.0, 1.0 - extraction_gap)
    detection_component = max(0.0, min(1.0, reject_rate))
    score = (
        robustness_weight * robust_component
        + extraction_weight * extraction_component
        + detection_weight * detection_component
    ) / total
    return round(score, 4)


def expected_calibration_error(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    probs = F.softmax(logits, dim=1)
    conf, pred = probs.max(dim=1)
    acc = pred.eq(labels)

    ece = torch.zeros(1, device=logits.device)
    bins = torch.linspace(0, 1, n_bins + 1, device=logits.device)
    for i in range(n_bins):
        in_bin = (conf > bins[i]) & (conf <= bins[i + 1])
        prop = in_bin.float().mean()
        if prop.item() > 0:
            bin_acc = acc[in_bin].float().mean()
            bin_conf = conf[in_bin].mean()
            ece += torch.abs(bin_conf - bin_acc) * prop
    return float(ece.item())


def negative_log_likelihood(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float(F.cross_entropy(logits, labels).item())


def mean_std_ci95(values: Iterable[float]) -> dict:
    arr = np.array(list(values), dtype=float)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "n": 0}

    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    ci95 = float(1.96 * std / sqrt(arr.size)) if arr.size > 1 else 0.0
    return {
        "mean": round(mean, 6),
        "std": round(std, 6),
        "ci95": round(ci95, 6),
        "n": int(arr.size),
    }
