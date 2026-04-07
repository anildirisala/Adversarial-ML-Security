from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def fgsm_attack(model, x, y, epsilon: float):
    x_adv = x.detach().clone().requires_grad_(True)
    logits = model(x_adv)
    loss = F.cross_entropy(logits, y)
    model.zero_grad()
    loss.backward()
    grad_sign = x_adv.grad.sign()
    x_adv = x_adv + epsilon * grad_sign
    return torch.clamp(x_adv, 0.0, 1.0).detach()


def pgd_attack(model, x, y, epsilon: float, alpha: float, steps: int):
    x_orig = x.detach()
    x_adv = x_orig + torch.empty_like(x_orig).uniform_(-epsilon, epsilon)
    x_adv = torch.clamp(x_adv, 0.0, 1.0)

    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        loss = F.cross_entropy(logits, y)
        model.zero_grad()
        loss.backward()
        grad_sign = x_adv.grad.sign()
        x_adv = x_adv.detach() + alpha * grad_sign

        eta = torch.clamp(x_adv - x_orig, min=-epsilon, max=epsilon)
        x_adv = torch.clamp(x_orig + eta, 0.0, 1.0).detach()

    return x_adv


def deepfool_attack(model, x, y, epsilon: float, steps: int = 20):
    # Gradient-driven iterative perturbation with projection into an L_inf budget.
    x_orig = x.detach()
    x_adv = x.detach().clone()

    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        preds = logits.argmax(dim=1)
        if torch.equal(preds, y):
            loss = F.cross_entropy(logits, y)
            model.zero_grad()
            loss.backward()
            grad = x_adv.grad.detach()
            x_adv = x_adv.detach() + 0.01 * grad / (grad.view(grad.size(0), -1).norm(p=2, dim=1).view(-1, 1, 1, 1) + 1e-8)
            eta = torch.clamp(x_adv - x_orig, min=-epsilon, max=epsilon)
            x_adv = torch.clamp(x_orig + eta, 0.0, 1.0).detach()
        else:
            break

    return x_adv


def cw_l2_attack(model, x, y, epsilon: float, steps: int = 40, step_size: float = 0.01, c: float = 0.1):
    # Lightweight CW-style optimization balancing confidence violation and L2 perturbation.
    delta = torch.zeros_like(x, requires_grad=True)

    for _ in range(steps):
        adv = torch.clamp(x + delta, 0.0, 1.0)
        logits = model(adv)

        true_logit = logits.gather(1, y.view(-1, 1)).squeeze(1)
        tmp = logits.clone()
        tmp.scatter_(1, y.view(-1, 1), float("-inf"))
        max_other_logit = tmp.max(dim=1).values

        f_term = torch.relu(true_logit - max_other_logit)
        l2_term = delta.view(delta.size(0), -1).norm(p=2, dim=1)
        loss = (l2_term + c * f_term).mean()

        model.zero_grad()
        if delta.grad is not None:
            delta.grad.zero_()
        loss.backward()

        with torch.no_grad():
            delta -= step_size * delta.grad.sign()
            delta.clamp_(-epsilon, epsilon)

    return torch.clamp(x + delta.detach(), 0.0, 1.0)


def autoattack_accuracy(
    model,
    loader,
    device,
    epsilon: float,
    norm: str = "Linf",
    batch_size: int = 128,
) -> Optional[float]:
    try:
        from autoattack import AutoAttack
    except Exception:
        return None

    xs = []
    ys = []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    x_test = torch.cat(xs, dim=0).to(device)
    y_test = torch.cat(ys, dim=0).to(device)

    adversary = AutoAttack(model, norm=norm, eps=epsilon, version="standard", device=device)
    with torch.no_grad():
        x_adv = adversary.run_standard_evaluation(x_test, y_test, bs=batch_size)
        pred = model(x_adv).argmax(dim=1)
    return float((pred == y_test).float().mean().item())
