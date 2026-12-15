# Fleet 14-Day Unplanned Repair Prediction - MLOps Pipeline

End-to-end MLOps pipeline predicting whether a delivery vehicle (~200-vehicle fleet) will require an unplanned repair within 14 days, covering ingestion, validation, data versioning/rollback, preprocessing, model evaluation and promotion gating, HTTP serving, drift monitoring, gated retraining, unit/integration tests, and GitHub Actions CI.

## CI Runs (Red & Green)
- **Red run:** [CI #8 on commit 6d3b20f](https://github.com/vikramguttapalliusa-hue/Vikram-mlops-course/actions/runs/49453123820) - Failed during dependency installation because contourpy==1.4.0 requires Python >=3.12 while CI was set to Python 3.11.
- **Green run:** [CI #9 on commit 5b26426](https://github.com/vikramguttapalliusa-hue/Vikram-mlops-course/actions/runs/49453648319) - Passed after updating .github/workflows/ci.yml to Python 3.13 and running python -m unittest discover -s project/tests -p "test_*.py" -v.

## Run From Scratch (Fresh Clone)
1. Clone the repository and check out the final-project branch (or final tag):
   git clone https://github.com/vikramguttapalliusa-hue/Vikram-mlops-course.git
   cd Vikram-mlops-course
   git checkout final-project
2. Place/pull the course dataset files (project/data/history and project/data/batches) per the course dataset instructions without modifying raw input files.
3. Create and activate a Python 3.13 virtual environment and install dependencies:
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
4. Run tests, pipeline, evaluation, drift monitoring, retraining, and serving:
   python -m unittest discover -s project/tests -p "test_*.py" -v
   python -m project.src.pipeline
   python -m project.src.evaluate
   python -m project.src.monitor
   python -m project.src.retrain
   python -m project.src.serve --host 127.0.0.1 --port 8000

## Serving, API Key Auth & Timing Comparison
- Endpoints & Logging: GET /health and POST /predict in project/src/serve.py, logging requests/events to project/logs/serve.log.
- Input Validation & Optional API Key: Malformed payloads return HTTP 400. When API_KEY is set in the environment, /predict requires a matching X-API-Key header and returns HTTP 401 when unauthorized (logging unauthenticated attempts).
- 30-Record Batch vs. Single-Call Benchmark:
  - 30 single-record /predict calls: 419.79 ms total (11.82 ms/call median).
  - 30 records in 1 batch /predict call: 19.49 ms total (0.65 ms/row).

## Results and Decisions
- Baseline vs. Champion (project/reports/evaluation_summary.json, MLflow experiment fleet_14d_repair_prediction in project/mlflow.db):
  - dummy_prior baseline: CV PR-AUC mean 0.118953, val ROC-AUC 0.500000, val F1 0.000000.
  - logistic_regression (promoted champion, saved to project/artifacts/champion_model.joblib): CV PR-AUC mean 0.236098 (std 0.012213), val PR-AUC 0.223220, val ROC-AUC 0.709437, val F1 0.304382.
  - hist_gradient_boosting (rejected): higher CV PR-AUC mean (0.590330), but rejected by the promotion gate due to validation F1 degradation (val_f1_delta = -0.145029, worse than the -0.020000 threshold).
- Drift & Retraining (project/reports/drift_report.json, project/reports/retrain_summary.json):
  - Drift monitoring logged feature/prediction drift across monthly batches (including 2025-07, 2025-08, and 2025-11), recording feature PSI/KS statistics and prediction drift.
  - Gated retraining (retrain.py, trained through 2025-08 and validated on 2025-09, 34,874 train rows / 4,320 val rows) retained logistic_regression as champion (val_f1_delta = +0.306803) and blocked hist_gradient_boosting (val_f1_delta = -0.159744).
- System Limitations (What It Cannot Do):
  - Cannot label recent records immediately without waiting for the 14-day forward repair outcome window.
  - Designed and evaluated locally on synthetic fleet data without cloud multi-node scaling, high-availability guarantees, or real-world safety-critical sign-off, and remains vulnerable to unmodeled operational/regime shifts.

## Documentation & AI Disclosure
- Model Card: project/docs/model_card.md
- Threat Model: project/docs/threat_model.md
- AI Disclosure: AI assistance (ChatGPT / Gemini) was used as a student learning aid to help organize code structure, write tests, troubleshoot PowerShell/Git/MLflow/CI issues, and draft documentation. All student work—including code, tests, metrics, CI runs, and repository states—was executed, inspected, and verified locally in .venv against the course project files.
