from __future__ import annotations

import argparse

from src.evaluation.runner import run_experiments


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run adversarial benchmark experiments")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    args = parser.parse_args()

    output = run_experiments(args.config)
    print("Experiment run complete")
    print(f"CSV: {output['csv']}")
    print(f"JSON: {output['json']}")
