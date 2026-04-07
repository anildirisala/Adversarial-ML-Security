from __future__ import annotations

import csv
import os
import time
from copy import deepcopy
from typing import Callable

import torch
import torch.nn as nn

from src.attacks.evasion import autoattack_accuracy, cw_l2_attack, deepfool_attack, fgsm_attack, pgd_attack
from src.attacks.extraction import train_substitute_model
from src.attacks.poisoning import label_flip_batch
from src.core.data import build_extraction_query_loader, get_data_loaders
from src.core.model import SimpleCNN
from src.core.train import evaluate, train_epoch
from src.core.utils import ensure_dir, load_yaml, resolve_device, save_json, set_seed
from src.defenses.adversarial_training import adversarial_train_epoch
from src.defenses.query_guard import confidence_guard
from src.defenses.sanitization import spatial_smoothing
from src.evaluation.metrics import (
    attack_success_rate,
    expected_calibration_error,
    mean_std_ci95,
    negative_log_likelihood,
    pct,
    weighted_security_score,
)


def _infer_input_size(dataset_name: str) -> int:
    return 32 if dataset_name.lower() == "cifar10" else 28


def _train_clean_model(cfg, train_loader, test_loader, device, in_channels: int, poison_fraction: float = 0.0):
    model = SimpleCNN(
        num_classes=cfg["model"]["num_classes"],
        in_channels=in_channels,
        input_size=_infer_input_size(cfg["data"]["name"]),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    start = time.perf_counter()

    for _ in range(cfg["train"]["epochs"]):
        if poison_fraction > 0:
            _train_epoch_with_poison(
                model,
                train_loader,
                optimizer,
                device,
                cfg["model"]["num_classes"],
                poison_fraction,
            )
        else:
            train_epoch(model, train_loader, optimizer, device)

    clean_acc = evaluate(model, test_loader, device)
    train_time_sec = time.perf_counter() - start
    return model, clean_acc, train_time_sec


def run_experiments(config_path: str = "configs/default.yaml"):
    cfg = load_yaml(config_path)
    device = resolve_device(cfg["device"])

    ensure_dir(cfg["output"]["results_dir"])
    ensure_dir(cfg["output"]["checkpoint_dir"])

    repeats = int(cfg.get("experiment", {}).get("repeat_runs", 1))
    epsilon_sweep = list(cfg.get("experiment", {}).get("epsilon_sweep", [cfg["attack"]["fgsm_epsilon"]]))

    weights = cfg.get("scoring", {})
    robustness_weight = float(weights.get("robustness_weight", 0.45))
    extraction_weight = float(weights.get("extraction_weight", 0.35))
    detection_weight = float(weights.get("detection_weight", 0.20))

    all_rows = []
    summary = []

    for run_id in range(1, repeats + 1):
        seed = int(cfg["seed"]) + run_id - 1
        set_seed(seed)

        train_loader, test_loader, in_channels = get_data_loaders(
            dataset_name=cfg["data"]["name"],
            data_dir=cfg["data"]["data_dir"],
            batch_size=cfg["data"]["batch_size"],
            train_subset=cfg["data"]["train_subset"],
            test_subset=cfg["data"]["test_subset"],
        )

        baseline_model, clean_acc, baseline_train_time = _train_clean_model(
            cfg,
            train_loader,
            test_loader,
            device,
            in_channels=in_channels,
        )

        fgsm_acc, _ = _eval_under_attack(
            baseline_model,
            test_loader,
            device,
            lambda m, x, y: fgsm_attack(m, x, y, epsilon=cfg["attack"]["fgsm_epsilon"]),
        )
        pgd_acc, _ = _eval_under_attack(
            baseline_model,
            test_loader,
            device,
            lambda m, x, y: pgd_attack(
                m,
                x,
                y,
                epsilon=cfg["attack"]["pgd_epsilon"],
                alpha=cfg["attack"]["pgd_step_size"],
                steps=cfg["attack"]["pgd_steps"],
            ),
        )

        deepfool_acc = 0.0
        if bool(cfg["attack"].get("enable_deepfool", True)):
            deepfool_acc, _ = _eval_under_attack(
                baseline_model,
                test_loader,
                device,
                lambda m, x, y: deepfool_attack(
                    m,
                    x,
                    y,
                    epsilon=cfg["attack"]["pgd_epsilon"],
                    steps=int(cfg["attack"].get("deepfool_steps", 20)),
                ),
            )

        cw_acc = 0.0
        if bool(cfg["attack"].get("enable_cw", True)):
            cw_acc, _ = _eval_under_attack(
                baseline_model,
                test_loader,
                device,
                lambda m, x, y: cw_l2_attack(
                    m,
                    x,
                    y,
                    epsilon=cfg["attack"]["pgd_epsilon"],
                    steps=int(cfg["attack"].get("cw_steps", 40)),
                    step_size=float(cfg["attack"].get("cw_step_size", 0.01)),
                ),
            )

        autoattack_acc = None
        if bool(cfg["attack"].get("enable_autoattack", False)):
            autoattack_acc = autoattack_accuracy(
                baseline_model,
                test_loader,
                device,
                epsilon=float(cfg["attack"]["pgd_epsilon"]),
                batch_size=int(cfg["data"]["batch_size"]),
            )

        poison_fraction = float(cfg.get("poisoning", {}).get("label_flip_fraction", 0.0))
        poisoned_clean = 0.0
        poisoned_fgsm = 0.0
        if poison_fraction > 0:
            poisoned_model, poisoned_clean, _ = _train_clean_model(
                cfg,
                train_loader,
                test_loader,
                device,
                in_channels=in_channels,
                poison_fraction=poison_fraction,
            )
            poisoned_fgsm, _ = _eval_under_attack(
                poisoned_model,
                test_loader,
                device,
                lambda m, x, y: fgsm_attack(m, x, y, epsilon=cfg["attack"]["fgsm_epsilon"]),
            )

        defended_model = SimpleCNN(
            num_classes=cfg["model"]["num_classes"],
            in_channels=in_channels,
            input_size=_infer_input_size(cfg["data"]["name"]),
        ).to(device)
        defended_model.load_state_dict(deepcopy(baseline_model.state_dict()))
        defended_optim = torch.optim.Adam(defended_model.parameters(), lr=cfg["train"]["lr"])
        start_defense = time.perf_counter()
        for _ in range(max(1, cfg["train"]["epochs"] // 2)):
            adversarial_train_epoch(
                defended_model,
                train_loader,
                defended_optim,
                device,
                epsilon=cfg["attack"]["fgsm_epsilon"],
            )
        defense_time_sec = time.perf_counter() - start_defense

        defended_clean = evaluate(defended_model, test_loader, device)
        defended_fgsm, defended_reject = _eval_under_attack(
            defended_model,
            test_loader,
            device,
            lambda m, x, y: fgsm_attack(m, x, y, epsilon=cfg["attack"]["fgsm_epsilon"]),
            use_smoothing=True,
            confidence_threshold=float(cfg["defense"]["confidence_threshold"]),
        )
        defended_pgd, _ = _eval_under_attack(
            defended_model,
            test_loader,
            device,
            lambda m, x, y: pgd_attack(
                m,
                x,
                y,
                epsilon=cfg["attack"]["pgd_epsilon"],
                alpha=cfg["attack"]["pgd_step_size"],
                steps=cfg["attack"]["pgd_steps"],
            ),
            use_smoothing=True,
        )

        # Transferability: examples crafted on baseline and evaluated on defended model.
        transfer_fgsm_acc = _eval_transferability(
            source_model=baseline_model,
            target_model=defended_model,
            loader=test_loader,
            device=device,
            attack_fn=lambda m, x, y: fgsm_attack(m, x, y, epsilon=cfg["attack"]["fgsm_epsilon"]),
        )

        # Query extraction sweep.
        extraction_points = []
        for q in cfg.get("extraction", {}).get("query_sweep", [cfg["extraction"]["query_limit"]]):
            query_loader = build_extraction_query_loader(test_loader, query_limit=int(q))
            substitute = SimpleCNN(
                num_classes=cfg["model"]["num_classes"],
                in_channels=in_channels,
                input_size=_infer_input_size(cfg["data"]["name"]),
            ).to(device)
            substitute = train_substitute_model(
                baseline_model,
                substitute,
                query_loader,
                epochs=max(1, cfg["train"]["epochs"] // 2),
                lr=cfg["train"]["lr"],
                device=device,
            )
            substitute_acc = evaluate(substitute, test_loader, device)
            extraction_points.append((int(q), float(substitute_acc)))

        # Use default query_limit point for security score.
        selected_query = int(cfg["extraction"]["query_limit"])
        selected = next((v for q, v in extraction_points if q == selected_query), extraction_points[-1][1])
        extraction_gap = abs(clean_acc - selected)

        logits_eval, labels_eval = _collect_logits_labels(defended_model, test_loader, device)
        temperature = float(cfg.get("calibration", {}).get("temperature", 1.0))
        calibrated_logits = logits_eval / max(temperature, 1e-6)
        ece = expected_calibration_error(calibrated_logits, labels_eval)
        nll = negative_log_likelihood(calibrated_logits, labels_eval)

        security_score = weighted_security_score(
            clean_acc=clean_acc,
            defended_adv_acc=defended_fgsm,
            extraction_gap=extraction_gap,
            reject_rate=defended_reject,
            robustness_weight=robustness_weight,
            extraction_weight=extraction_weight,
            detection_weight=detection_weight,
        )

        run_rows = [
            _metric_row("clean_accuracy", clean_acc, run_id, "baseline"),
            _metric_row("fgsm_accuracy", fgsm_acc, run_id, "baseline"),
            _metric_row("pgd_accuracy", pgd_acc, run_id, "baseline"),
            _metric_row("deepfool_accuracy", deepfool_acc, run_id, "baseline"),
            _metric_row("cw_accuracy", cw_acc, run_id, "baseline"),
            _metric_row("clean_accuracy", defended_clean, run_id, "defended"),
            _metric_row("fgsm_accuracy", defended_fgsm, run_id, "defended"),
            _metric_row("pgd_accuracy", defended_pgd, run_id, "defended"),
            _metric_row("clean_accuracy", poisoned_clean, run_id, "poisoned"),
            _metric_row("fgsm_accuracy", poisoned_fgsm, run_id, "poisoned"),
            _metric_row("attack_success_rate_fgsm", attack_success_rate(clean_acc, fgsm_acc), run_id, "baseline"),
            _metric_row("model_extraction_fidelity", selected, run_id, "system"),
            _metric_row("extraction_gap", extraction_gap, run_id, "system"),
            _metric_row("reject_rate", defended_reject, run_id, "defended"),
            _metric_row("security_score", security_score, run_id, "system"),
            _metric_row("transfer_fgsm_accuracy", transfer_fgsm_acc, run_id, "transfer"),
            _metric_row("ece", ece, run_id, "defended", percentage=False),
            _metric_row("nll", nll, run_id, "defended", percentage=False),
            _metric_row("train_time_sec", baseline_train_time, run_id, "baseline", percentage=False),
            _metric_row("defense_train_time_sec", defense_time_sec, run_id, "defended", percentage=False),
        ]

        if autoattack_acc is not None:
            run_rows.append(_metric_row("autoattack_accuracy", autoattack_acc, run_id, "baseline"))
        else:
            run_rows.append(_metric_row("autoattack_available", 0.0, run_id, "baseline", percentage=False))

        for queries, fidelity in extraction_points:
            run_rows.append(
                _metric_row(
                    "extraction_fidelity_sweep",
                    fidelity,
                    run_id,
                    "system",
                    epsilon=float(queries),
                )
            )

        for eps in epsilon_sweep:
            eps_value = float(eps)
            sweep_acc, _ = _eval_under_attack(
                baseline_model,
                test_loader,
                device,
                lambda m, x, y, eps=eps_value: fgsm_attack(m, x, y, epsilon=eps),
            )
            defended_sweep_acc, _ = _eval_under_attack(
                defended_model,
                test_loader,
                device,
                lambda m, x, y, eps=eps_value: fgsm_attack(m, x, y, epsilon=eps),
                use_smoothing=True,
            )
            run_rows.append(_metric_row("fgsm_accuracy_sweep", sweep_acc, run_id, "baseline", epsilon=eps_value))
            run_rows.append(_metric_row("fgsm_accuracy_sweep", defended_sweep_acc, run_id, "defended", epsilon=eps_value))

        ckpt_dir = cfg["output"]["checkpoint_dir"]
        torch.save(baseline_model.state_dict(), os.path.join(ckpt_dir, f"baseline_run{run_id}.pt"))
        torch.save(defended_model.state_dict(), os.path.join(ckpt_dir, f"defended_run{run_id}.pt"))

        all_rows.extend(run_rows)
        summary.append(
            {
                "run_id": run_id,
                "seed": seed,
                "dataset": cfg["data"]["name"],
                "clean_accuracy": round(clean_acc, 4),
                "defended_fgsm_accuracy": round(defended_fgsm, 4),
                "security_score": round(security_score, 4),
            }
        )

    aggregate_rows = _aggregate_rows(all_rows)
    rows = all_rows + aggregate_rows

    timestamp = int(time.time())
    csv_path = os.path.join(cfg["output"]["results_dir"], f"metrics_{timestamp}.csv")
    json_path = os.path.join(cfg["output"]["results_dir"], f"metrics_{timestamp}.json")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["metric", "value", "percentage", "run_id", "variant", "epsilon", "std", "ci95"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    save_json({"rows": rows, "summary": summary, "config": cfg}, json_path)
    _log_mlflow(summary=summary, config=cfg, csv_path=csv_path, json_path=json_path)
    return {"csv": csv_path, "json": json_path, "rows": rows}


def _log_mlflow(summary: list[dict], config: dict, csv_path: str, json_path: str) -> None:
    try:
        import mlflow
    except Exception:
        return

    with mlflow.start_run(run_name="adversarial-benchmark", nested=True):
        mlflow.log_params(
            {
                "dataset": config["data"]["name"],
                "epochs": config["train"]["epochs"],
                "repeat_runs": config.get("experiment", {}).get("repeat_runs", 1),
                "fgsm_epsilon": config["attack"]["fgsm_epsilon"],
                "pgd_epsilon": config["attack"]["pgd_epsilon"],
            }
        )
        if summary:
            last = summary[-1]
            mlflow.log_metric("clean_accuracy", last.get("clean_accuracy", 0.0))
            mlflow.log_metric("defended_fgsm_accuracy", last.get("defended_fgsm_accuracy", 0.0))
            mlflow.log_metric("security_score", last.get("security_score", 0.0))
        mlflow.log_artifact(csv_path)
        mlflow.log_artifact(json_path)


def _collect_logits_labels(model, loader, device):
    model.eval()
    logits_all = []
    labels_all = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits_all.append(model(x))
            labels_all.append(y)
    return torch.cat(logits_all, dim=0), torch.cat(labels_all, dim=0)


def _eval_transferability(source_model, target_model, loader, device, attack_fn: Callable) -> float:
    source_model.eval()
    target_model.eval()
    correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_adv = attack_fn(source_model, x, y)
        with torch.no_grad():
            pred = target_model(x_adv).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)

    return correct / total if total else 0.0


def _train_epoch_with_poison(model, loader, optimizer, device, num_classes: int, flip_fraction: float) -> float:
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        y_poisoned = label_flip_batch(y, num_classes=num_classes, flip_fraction=flip_fraction)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y_poisoned)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)

    return total_loss / len(loader.dataset)


def _eval_under_attack(
    model,
    loader,
    device,
    attack_fn: Callable,
    use_smoothing: bool = False,
    confidence_threshold: float | None = None,
):
    model.eval()
    correct = 0
    total = 0
    accepted = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_adv = attack_fn(model, x, y)
        if use_smoothing:
            x_adv = spatial_smoothing(x_adv)

        with torch.no_grad():
            logits = model(x_adv)
            if confidence_threshold is None:
                pred = logits.argmax(dim=1)
                correct += (pred == y).sum().item()
                accepted += y.size(0)
            else:
                pred = confidence_guard(logits, threshold=confidence_threshold)
                accepted_mask = pred != -1
                accepted += accepted_mask.sum().item()
                correct += ((pred == y) & accepted_mask).sum().item()

        total += y.size(0)

    accuracy = correct / total if total else 0.0
    reject_rate = 1.0 - (accepted / total) if total else 0.0
    return accuracy, reject_rate


def _metric_row(
    metric: str,
    value: float,
    run_id: int | str,
    variant: str,
    epsilon: float | None = None,
    percentage: bool = True,
    std: float | None = None,
    ci95: float | None = None,
) -> dict:
    return {
        "metric": metric,
        "value": round(float(value), 6),
        "percentage": pct(float(value)) if percentage else None,
        "run_id": run_id,
        "variant": variant,
        "epsilon": round(float(epsilon), 6) if epsilon is not None else None,
        "std": std,
        "ci95": ci95,
    }


def _aggregate_rows(rows: list[dict]) -> list[dict]:
    grouped = {}
    for row in rows:
        key = (row["metric"], row["variant"], row.get("epsilon"))
        grouped.setdefault(key, []).append(float(row["value"]))

    aggregate = []
    for (metric, variant, epsilon), values in grouped.items():
        stats = mean_std_ci95(values)
        aggregate.append(
            _metric_row(
                metric=metric,
                value=stats["mean"],
                run_id="aggregate",
                variant=variant,
                epsilon=epsilon,
                percentage=not metric.endswith("_sec"),
                std=stats["std"],
                ci95=stats["ci95"],
            )
        )

    return aggregate
