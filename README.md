# Fleet 14-Day Unplanned Repair Prediction — End-to-End MLOps Pipeline

![Python](https://img.shields.io/badge/Python-3.13.6-blue)
![CI Status](https://img.shields.io/badge/GitHub_Actions-Passing_(Python_3.13)-brightgreen)
![MLflow](https://img.shields.io/badge/Tracking-MLflow-0194E2)
![Branch](https://img.shields.io/badge/Branch-final--project-orange)
![Tag](https://img.shields.io/badge/Tag-final-purple)

An end-to-end MLOps capstone pipeline that predicts whether delivery vehicles in an approximately **200-vehicle fleet** will experience an **unplanned repair within the next 14 days**. Built with strict data immutability, SHA-256 dataset versioning and rollback, MLflow experiment tracking, automated promotion gating, an authenticated HTTP inference service, drift detection, and explicit-month gated retraining.

---

## Table of Contents

- [1. Problem Statement & Design Principles](#1-problem-statement--design-principles)
- [2. Repository Structure](#2-repository-structure)
- [3. Environment Setup](#3-environment-setup)
- [4. End-to-End Pipeline Architecture](#4-end-to-end-pipeline-architecture)
- [5. Model Evaluation & Promotion Gate Results](#5-model-evaluation--promotion-gate-results)
- [6. HTTP Inference Service & Latency Benchmark](#6-http-inference-service--latency-benchmark)
- [7. Drift Monitoring & Gated Retraining](#7-drift-monitoring--gated-retraining)
- [8. Automated Testing & CI/CD Progression](#8-automated-testing--cicd-progression)
- [9. Honest System Limitations](#9-honest-system-limitations)
- [10. AI Assistance Disclosure](#10-ai-assistance-disclosure)

---

## 1. Problem Statement & Design Principles

Unexpected mid-route vehicle breakdowns disrupt delivery schedules and drive up emergency maintenance costs. This system estimates **14-day forward unplanned repair risk** ahead of scheduled dispatch while enforcing core MLOps engineering safeguards:

- **Immutable Raw Data:** Raw historical and monthly batch CSV files are never modified in place. All derived outputs are written to `project/data/processed`, `project/artifacts`, `project/reports`, and `project/logs`.
- **Reproducibility & Rollback:** Processed datasets are versioned using SHA-256 checksums and JSON manifests (`project/src/versioning.py`), enabling deterministic rollback to prior clean snapshots (e.g., `v1-history-clean`).
- **Safe Model Promotion:** Candidate models must pass multi-metric promotion thresholds on validation F1 and ROC-AUC rather than relying solely on cross-validation ranking scores.

---

## 2. Repository Structure

```text
Vikram-mlops-course/
├── .github/workflows/                 # GitHub Actions CI workflow (Python 3.13)
├── .gitattributes                     # Binary handling for .docx documentation
├── README.md                          # Repository overview & quickstart
└── project/
    ├── README.md                      # Detailed project technical guide
    ├── mlflow.db                      # SQLite MLflow tracking backend
    ├── artifacts/
    │   ├── champion_model.joblib      # Promoted logistic_regression model
    │   └── preprocess_pipeline.joblib # Fitted preprocessing pipeline (41 features)
    ├── data/
    │   ├── raw/                       # Read-only raw fleet & repair CSVs
    │   ├── batches/                   # Monthly incoming batch CSVs
    │   └── processed/                 # Versioned Parquet snapshots & manifests
    ├── docs/
    │   ├── model_card.md              # Model intended use, metrics & caveats
    │   ├── threat_model.md            # Security risks & API mitigations
    │   └── MLOPs_FinalProject_Screenshots.docx
    ├── logs/
    │   ├── ingest.log                 # Ingestion & retry logs
    │   ├── monitor.log                # Drift monitoring logs
    │   ├── retrain.log                # Gated retraining logs
    │   └── serve.log                  # HTTP inference & auth guard logs
    ├── reports/
    │   ├── evaluation_summary.json    # Candidate comparison & gate outcomes
    │   ├── drift_report.json          # PSI/KS feature & prediction drift
    │   └── retrain_summary.json       # Explicit-month retraining results
    ├── src/
    │   ├── ingest.py                  # CSV ingestion with retry backoff
    │   ├── validate.py                # Schema, range & foreign-key checks
    │   ├── versioning.py              # SHA-256 snapshotting & rollback
    │   ├── preprocess.py              # Cleaning, 14-day label & feature pipeline
    │   ├── pipeline.py                # End-to-end data orchestration
    │   ├── evaluate.py                # MLflow logging & promotion gate
    │   ├── serve.py                   # HTTP /health & /predict service
    │   ├── monitor.py                 # Monthly PSI/KS drift detection
    │   └── retrain.py                 # Gated retraining workflow
    └── tests/
        └── test_pipeline.py           # Unit & integration test suite (unittest)
```

---

## 3. Environment Setup

Developed and verified on **Windows PowerShell** with **Python `3.13.6`** inside `.venv`:

```powershell
# Clone repository and checkout frozen submission state
git clone https://github.com/vikramguttapalliusa-hue/Vikram-mlops-course.git
cd Vikram-mlops-course
git checkout final-project

# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r project/requirements.txt
```

**Submission Freeze Reference:**
- **Branch:** `final-project` (`1a0dfd9e8120cb3f1ea4e4883cb1724474795815`)
- **Tag:** `final` (`5363acedc2d788754f8964a96c497ca1961425a6`)

---

## 4. End-to-End Pipeline Architecture

```text
[Raw & Monthly CSVs]
        │  (Read-Only)
        ▼
┌───────────────────────────────────────────────────────────┐
│ 1. Data Layer (ingest → validate → versioning → preprocess) │
│    • Retry-backed CSV loading (ingest.log)                │
│    • Schema, negative-value & foreign-key validation      │
│    • SHA-256 Parquet snapshots (v1-history-clean)         │
│    • 41 engineered features + 14-day repair target        │
└───────────────────────────┬───────────────────────────────┘
                            ▼
┌───────────────────────────────────────────────────────────┐
│ 2. Training & Promotion Gate (evaluate.py + MLflow)       │
│    • Experiment: fleet_14d_repair_prediction (mlflow.db)  │
│    • Gate: CV PR-AUC gain >= 0.015,                       │
│            val ROC-AUC drop <= 0.005, val F1 drop <= 0.02 │
└───────────────────────────┬───────────────────────────────┘
                            ▼
┌───────────────────────────────────────────────────────────┐
│ 3. HTTP Serving (serve.py)                                │
│    • GET /health & POST /predict (serve.log)              │
│    • X-API-Key guard (HTTP 401) & JSON guard (HTTP 400)   │
└───────────────────────────┬───────────────────────────────┘
                            ▼
┌───────────────────────────────────────────────────────────┐
│ 4. Monitoring & Gated Retraining (monitor.py, retrain.py) │
│    • Monthly PSI/KS feature & prediction drift checks     │
│    • Explicit-month retraining behind promotion gate      │
└───────────────────────────────────────────────────────────┘
```

### Run the Core Pipeline

```powershell
python -m project.src.pipeline
python -m project.src.evaluate
```

- **Initial History (`2025-01` to `2025-06`):** Ingested `25,557` telemetry rows and `529` repair rows, yielding `23,558` mature labeled rows (`17,032` train rows, `6,526` validation rows, `41` features).

---

## 5. Model Evaluation & Promotion Gate Results

Candidate models are tracked in MLflow (`fleet_14d_repair_prediction`) and evaluated in `project/reports/evaluation_summary.json`:

| Model | CV PR-AUC Mean | Val ROC-AUC | Val F1 | Val F1 Delta vs. Gate (`-0.020000`) | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `dummy_prior` | `0.118953` | `0.500000` | `0.000000` | Baseline | Baseline |
| `logistic_regression` | `0.236098` | `0.709437` | `0.304382` | Pass | **Promoted (`champion_model.joblib`)** |
| `hist_gradient_boosting` | `0.590330` | — | — | `-0.145029` | **Rejected (F1 regression)** |

**Key Engineering Takeaway:** Although `hist_gradient_boosting` achieved a higher cross-validation PR-AUC (`0.590330`), its validation F1 dropped by `-0.145029`, violating the `-0.020000` promotion threshold. The gate blocked that regression and promoted `logistic_regression`.

---

## 6. HTTP Inference Service & Latency Benchmark

### Start the Inference Server

```powershell
$env:API_KEY = "demo-secret-key"
python -m project.src.serve --host 127.0.0.1 --port 8000
```

### Endpoints & Security Guards

- **`GET /health`:** Returns active model name (`logistic_regression`), decision threshold (`0.5`), artifact path, and authentication status.
- **`POST /predict`:** Accepts JSON payloads of vehicle feature records:
  - Returns **`HTTP 401`** when `API_KEY` is configured and `X-API-Key` is missing or invalid.
  - Returns **`HTTP 400`** when request JSON is malformed.
  - Logs all requests, auth warnings, and lifecycle events to `project/logs/serve.log`.

### Single-Record vs. Batch Latency Benchmark (30 Records)

| Request Pattern | Total Time | Per-Request / Per-Row Latency |
| :--- | :---: | :---: |
| **30 Single-Record Calls** (`batch_size=1`) | `419.79 ms` | `11.82 ms` median per call |
| **1 Batch Call** (`batch_size=30`) | `19.49 ms` | `0.65 ms` per row |

---

## 7. Drift Monitoring & Gated Retraining

### Monthly Drift Detection

```powershell
python -m project.src.monitor
```

- Evaluates feature Population Stability Index (PSI), Kolmogorov-Smirnov (KS) statistics, and prediction drift across monthly batches (`2025-07`, `2025-08`, `2025-11`), writing outputs to `project/reports/drift_report.json` and `project/logs/monitor.log`.

### Explicit-Month Gated Retraining

Because the target uses a **14-day forward repair window**, running retraining without explicit month bounds can hit an unmatured validation month (`val_rows=0` on `2025-10`). Always pass explicit cutoffs:

```powershell
python -m project.src.retrain --train-end-month 2025-08 --val-month 2025-09
```

- **Split Size:** `34,874` training rows and `4,320` validation rows (`project/reports/retrain_summary.json`).
- **Outcome:** `logistic_regression` retained champion status (`val_f1_delta = +0.306803`), while `hist_gradient_boosting` (`val_f1_delta = -0.159744`) remained blocked by the promotion gate.

---

## 8. Automated Testing & CI/CD Progression

### Run Local Unit & Integration Tests

```powershell
python -m unittest discover -s project/tests -p "test_*.py" -v
```

- Executes 5 tests in `project/tests/test_pipeline.py` verifying HTTP serving (`/health`, `/predict`, `400` bad JSON), promotion gate F1 blocking, PSI drift classification, SHA-256 snapshot integrity, and validation error detection.

### GitHub Actions CI History

- **Run `#8` (Commit `6d3b20f` — Failed):** CI ran on Python `3.11`, where `contourpy==1.4.0` (requiring Python `>=3.12`) could not be installed.
- **Run `#9` (Commit `5b26426` — Passed):** Updated the GitHub Actions workflow to Python `3.13`, resolving the dependency conflict and passing the full test suite.

---

## 9. Honest System Limitations

1. **14-Day Label Maturity Lag:** Ground-truth repair labels for recent vehicle telemetry records cannot be finalized until 14 days have elapsed.
2. **Local Synthetic Evaluation Scope:** Built and verified locally on synthetic fleet data without multi-node cloud high availability (HA) or safety-critical production sign-off.
3. **Unmodeled Regime Shifts:** Sudden operational, seasonal, or fleet-composition shifts outside historical patterns can still degrade accuracy until flagged by drift monitoring and retrained.

---

## 10. AI Assistance Disclosure

In accordance with course guidelines, **Gemini** (Google's AI assistant) was used during development to assist with code scaffolding, unit test refinement, documentation drafting, and troubleshooting workflow commands. All pipeline logic, test executions, model promotion thresholds, and repository artifacts were verified directly by the author.