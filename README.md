# End-to-End Adversarial ML Benchmark Platform

Final-year L4 project framework for robust adversarial ML benchmarking, defense analysis, and reproducible reporting.

## What Makes This L4-Strong

- Multi-dataset benchmark support: `mnist` and `cifar10`
- Stronger red-team suite: FGSM, PGD, DeepFool, CW-style attack, optional AutoAttack
- Blue-team stack: adversarial training, spatial smoothing, confidence guard rejection
- Poisoning branch: label-flip scenario during training
- Model extraction risk analysis: fidelity vs query-budget sweep
- Transferability analysis: attack crafted on baseline tested against defended model
- Calibration diagnostics: ECE and NLL
- Statistical rigor: repeated runs + mean/std/95% CI aggregation
- Composite weighted security score
- Artifacts and reproducibility: checkpoints, CSV/JSON outputs, optional MLflow logging
- Dashboard with focused tabs for robustness, advanced attacks, extraction/transfer, and uncertainty

## Project Structure

- `src/core`: training, model, data, utilities
- `src/attacks`: evasion, poisoning, extraction
- `src/defenses`: adversarial training, query guard, sanitization
- `src/evaluation`: metrics and experiment runner
- `scripts`: run and optimization entry points
- `dashboard`: Streamlit analytics app
- `configs`: YAML experiment configurations
- `.github/workflows`: CI workflow
- `docs`: references and documentation

## Setup

1. Create and activate virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Main Experiment Workflow

```bash
python -m scripts.run_experiments --config configs/default.yaml
```

Generated artifacts in `results/`:
- `metrics_<timestamp>.csv`
- `metrics_<timestamp>.json`

Checkpoint artifacts in `checkpoints/`:
- `baseline_run<N>.pt`
- `defended_run<N>.pt`

## Optional: Hyperparameter Sweep (Optuna)

```bash
python -m scripts.sweep_optuna
```

This writes best parameters to:
- `results/optuna_best_params.yaml`

## Launch Dashboard

```bash
streamlit run dashboard/app.py --server.port 8502
```

Dashboard views:
- Core Robustness
- Advanced Attacks
- Extraction & Transfer
- Calibration & Variability

## Config Highlights

Edit `configs/default.yaml` for:
- dataset selection (`mnist` / `cifar10`)
- advanced attack toggles (`enable_deepfool`, `enable_cw`, `enable_autoattack`)
- extraction query sweep
- confidence threshold and score weights
- repeat runs and epsilon sweep

## CSV Schema

- `metric`, `value`, `percentage`
- `run_id` (`1..N` and `aggregate`)
- `variant` (`baseline`, `defended`, `poisoned`, `transfer`, `system`)
- `epsilon` (epsilon sweep values or query-budget points for extraction sweep)
- `std`, `ci95` (aggregate rows)

## Demonstration Workflow (Faculty Demo)

1. Run experiment pipeline.
2. Open dashboard and select latest metrics file.
3. Show baseline vs defended under FGSM/PGD/DeepFool/CW.
4. Show extraction-fidelity curve as query budget increases.
5. Show transferability metric and calibration diagnostics.
6. Conclude with weighted security score and trade-off interpretation.

## Reproducibility Notes

- Seed progression uses `seed + run_index`.
- Aggregate (`run_id=aggregate`) should be used for reporting.
- CI smoke test is available in `.github/workflows/ci.yml`.

## Academic Positioning

This project follows threat-model-driven adversarial evaluation and maps naturally to MITRE ATLAS style attack taxonomy and NIST AI RMF style risk-centric reporting.
