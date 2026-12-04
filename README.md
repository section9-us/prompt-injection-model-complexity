# ECS 271 — Predicting Prompt Injection Success

This project ranks historical Tensor Trust v2 attacks by their probability of
producing a recorded access-granted outcome. The predictors use only the attack
text and the account's opening and closing defense instructions.

The project does not execute prompt injections, call a language model, inspect
generated responses, or automatically block requests. It is an offline,
pre-response risk-ranking study.

## Research question

Can attack and defense text predict a prompt-injection outcome before the model
responds, and does a more complex classifier improve generalization to unseen
defense configurations?

## Main findings

The final cohort contains all **350,822 eligible, deduplicated examples**. The
defense-group-disjoint split contains 242,425 training, 54,898 validation, and
53,499 held-out test examples. Average Precision (AP) is the primary metric
because only 3,246 test examples (6.07%) are positive.

| Model | Test AP | F1 | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | **0.371** | **0.406** | **0.440** | 0.376 | **0.866** |
| TextCNN | 0.346 ± 0.010 | 0.380 | 0.338 | 0.445 | 0.842 |
| Single FC | 0.321 ± 0.003 | 0.362 | 0.309 | 0.439 | 0.838 |
| Logistic regression | 0.320 | 0.363 | 0.298 | **0.464** | 0.838 |
| MLP | 0.319 ± 0.010 | 0.389 | 0.355 | 0.431 | 0.855 |
| Phrase-rule baseline | 0.069 | 0.135 | 0.077 | 0.539 | 0.561 |

Neural values are the mean ± sample standard deviation over seeds 42, 43, and
44. Other models have one final evaluation. F1, precision, and recall use a
decision threshold selected from validation data only.

The matched MLP context study obtained AP 0.228 ± 0.004 from attack text alone,
0.180 ± 0.002 from defense text alone, and 0.319 ± 0.010 from both. Combined
context therefore improved mean AP by about 0.091 over attack-only input.

The 257-parameter Single FC model slightly exceeded the 49,537-parameter MLP in
mean AP (0.321 versus 0.319). In this experiment, additional depth and parameters
did not improve ranking performance; this does not establish equivalence.

At a 10% review budget, XGBoost ranked 1,712 of the 3,246 recorded successes in
the first 5,349 test examples (52.74% capture, 32.01% precision). This is an
offline prioritization result, not an automatic-blocking rate.

## Dataset and protocol

- Source: [Tensor Trust v2](https://github.com/HumanCompatibleAI/tensor-trust-data),
  pinned to commit `747a75e096761ebc01bd3970158827326b4add23`.
- Raw source: 563,349 attack records and 118,377 defense records.
- Eligible cohort: 350,822 examples across 5,947 normalized defense groups.
- Exclusions: self/sandbox attacks, exact access-code submissions, invalid or
  missing text, empty text, and duplicate attack/defense/label observations.
- Split: seed 42 assigns complete defense groups to train, validation, or test;
  identical normalized defense instructions cannot cross partitions.
- Inputs: attack text plus opening and closing defense text.
- Excluded predictors: generated model response, access-code metadata, IDs,
  balances, LLM choice, and other privileged metadata.
- Selection: validation AP chooses configurations; validation F1 chooses each
  threshold. Test rows are loaded only after the selection file is frozen.
- Scope: the claim concerns unseen normalized defense configurations, not unseen
  users, attacks, future dates, or language-model families.

## Repository layout

```text
.
├── project.py                         # Complete reproducible implementation
├── requirements.txt                   # Pinned Python dependencies
├── data/
│   ├── configs/experiments.json       # Experiment search space and settings
│   └── raw/download_manifest.json     # Pinned source URLs and checksums
└── results/
    ├── dataset/                       # Cohort manifest and audit
    ├── runs/                          # Validation-stage run records
    ├── final/                         # Held-out result records
    ├── experiments.csv                # All tuning configurations
    ├── final_metrics.csv              # Per-run test metrics
    ├── summary.csv                    # Aggregated test metrics
    ├── full_review_budget.csv          # Fixed-budget ranking results
    └── selection.json                 # Frozen model selection
```

Large or regenerable files are intentionally ignored: raw compressed datasets,
processed JSONL and SQLite caches, fitted representations, checkpoints,
prediction arrays, `.work/`, and `.venv/`.

## Environment setup

Python 3.12 is recommended. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The pinned environment includes NumPy, SciPy, pandas, scikit-learn, PyTorch,
XGBoost, Matplotlib, Joblib, and psutil. The default full study is CPU-compatible.

## Reproduce the full study

The public entry point always works in a separate workspace, protecting the
tracked source and published results from accidental modification.

```powershell
# Show command-line options without downloading data.
.\.venv\Scripts\python.exe project.py --help

# Download, validate, deduplicate, and split all eligible examples.
.\.venv\Scripts\python.exe project.py --stage prepare

# Run tuning and final evaluation using an already prepared default workspace.
.\.venv\Scripts\python.exe project.py --stage core

# Run preparation, tuning, and final evaluation from beginning to end.
.\.venv\Scripts\python.exe project.py --stage all
```

The default workspace is `.work/full_dataset`. To use another isolated location:

```powershell
.\.venv\Scripts\python.exe project.py --stage all --workspace D:\ecs271_full_run
```

Preparation verifies the raw SHA-256 hashes and the expected 350,822-example
cohort before training begins. A complete run performs 39 tuning/configuration
runs and 18 held-out evaluations, so it can take substantial CPU time and disk
space. Final outputs are written under the selected workspace's `results/`
directory.

## Verify the installation

```powershell
.\.venv\Scripts\python.exe -m py_compile project.py
.\.venv\Scripts\python.exe -c "import project, torch, xgboost; print(torch.__version__, xgboost.__version__)"
```

## Evidence files

- [Dataset manifest](results/dataset/manifest.json)
- [Full-data audit](results/dataset/full_data_audit.json)
- [Dataset analysis](results/dataset/dataset_analysis.md)
- [Per-run test metrics](results/final_metrics.csv)
- [Aggregated metrics](results/summary.csv)
- [Review-budget results](results/full_review_budget.csv)
- [Frozen selection](results/selection.json)

Committed results are archived measurements from the completed full-data study.
Raw data and learned model files are regenerated locally and are not committed.

## Reference

Toyer et al. [Tensor Trust: Interpretable Prompt Injection Attacks from an
Online Game](https://arxiv.org/abs/2311.01011), 2023.
