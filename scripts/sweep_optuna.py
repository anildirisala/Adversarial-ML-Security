from __future__ import annotations

import tempfile
from pathlib import Path

import optuna
import yaml

from src.evaluation.runner import run_experiments


def objective(trial: optuna.Trial) -> float:
    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["train"]["lr"] = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
    cfg["attack"]["fgsm_epsilon"] = trial.suggest_float("fgsm_epsilon", 0.05, 0.3)
    cfg["attack"]["pgd_steps"] = trial.suggest_int("pgd_steps", 5, 15)
    cfg["defense"]["confidence_threshold"] = trial.suggest_float("confidence_threshold", 0.5, 0.9)

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tmp:
        yaml.safe_dump(cfg, tmp)
        tmp_path = tmp.name

    out = run_experiments(tmp_path)

    # Use aggregate security score from output rows.
    score = 0.0
    for row in out["rows"]:
        if row["metric"] == "security_score" and str(row["run_id"]) == "aggregate":
            score = float(row["value"])
            break
    return score


def main() -> None:
    study = optuna.create_study(direction="maximize", study_name="adversarial_l4_sweep")
    study.optimize(objective, n_trials=10)

    best = study.best_trial
    out_file = Path("results") / "optuna_best_params.yaml"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(best.params, f)

    print("Best trial score:", best.value)
    print("Best params saved to", out_file)


if __name__ == "__main__":
    main()
