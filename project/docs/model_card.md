\# Model Card: 14-Day Unplanned Fleet Repair Prediction



\## Model Details

\- \*\*Model Name / Type:\*\* `logistic\_regression` (champion model in `project/artifacts/champion\_model.joblib`, paired with `project/artifacts/preprocess\_pipeline.joblib`)

\- \*\*Task:\*\* Binary classification predicting whether a vehicle will experience an unplanned repair within the next 14 days

\- \*\*Tracking:\*\* Logged in MLflow (`sqlite:///project/mlflow.db`, experiment `fleet\_14d\_repair\_prediction`) and summarized in `project/reports/evaluation\_summary.json` and `project/reports/retrain\_summary.json`



\## Baseline \& Evaluation Comparison

\- \*\*Initial Evaluation (`project/reports/evaluation\_summary.json`):\*\*

&#x20; - `dummy\_prior` baseline: CV PR-AUC mean `0.118953`, validation ROC-AUC `0.500000`, validation F1 `0.000000`

&#x20; - `logistic\_regression` (promoted champion): CV PR-AUC mean `0.236098` (std `0.012213`), validation PR-AUC `0.223220`, validation ROC-AUC `0.709437`, validation F1 `0.304382`, validation precision `0.215211`, validation recall `0.519728`

&#x20; - `hist\_gradient\_boosting` (not promoted): higher CV PR-AUC mean (`0.590330`), but blocked by the promotion rule due to validation F1 drop (`val\_f1\_delta = -0.145029`, below the `-0.020000` floor)

\- \*\*Retrain Run (`project/reports/retrain\_summary.json`, trained through `2025-08`, validated on `2025-09`):\*\* `logistic\_regression` remained champion (`cv\_pr\_auc\_mean = 0.248447`, `val\_roc\_auc = 0.669519`, `val\_f1 = 0.306803`), while `hist\_gradient\_boosting` again failed the F1-drop check (`val\_f1\_delta = -0.159744`).



\## Intended Use \& Out-of-Scope Use

\- \*\*Intended Use:\*\* Assist fleet maintenance planners in prioritizing vehicles for preventive inspection based on 14-day unplanned repair risk.

\- \*\*Out-of-Scope / Misuse:\*\* Must not be used as the sole automated ground-truth decision-maker without human review, on real-world safety-critical life-safety systems without re-validation, or on unvalidated schemas/malformed inputs.



\## Data \& Known Limitations

\- \*\*Data Source \& Window:\*\* Synthetic fleet dataset (\~200 vehicles) using historical monthly telemetry/repair/vehicle records (`2025-01` through `2025-06`) and incoming monthly batches (`2025-07` onward).

\- \*\*Known Data \& Operational Issues:\*\* Incoming batches exhibit format/unit quirks (such as Fahrenheit engine temperatures and slash-formatted dates in October, duplicate rows/extra columns across batches, and out-of-range/invalid readings) caught by cleaning and validation (`validate.py`), plus feature/prediction drift across monthly batches (`monitor.py`, `drift\_report.json`).

\- \*\*Model \& Metric Limitations:\*\* Unplanned repair labels require a 14-day forward lookahead window (recent rows lack mature labels), class imbalance exists (positive rates around \~11–12% in the initial train/validation split), and PR-AUC / F1 / ROC-AUC measure ranking and thresholded trade-offs rather than guaranteed real-world operational outcomes under regime shifts.



\## PII \& Privacy

\- Driver names/identifiers are treated as personal data (PII) and are excluded/dropped rather than used as model features. The underlying fleet dataset is synthetic.



\## Bias \& Fairness Risks

\- Disparities can arise across vehicle makes, depots, duty cycles, or missingness/sensor reporting patterns if certain subgroups have higher failure rates or noisier telemetry. Subgroup error rates and threshold sensitivity should be inspected before operational rollout.



\## Monitoring \& Alerting

\- `project/src/monitor.py` tracks feature drift (PSI and KS statistics) and prediction distribution shifts (`prediction\_monitoring` PSI, KS, mean probability, and predicted positive rate) across monthly batches in `project/reports/drift\_report.json` and `project/logs/monitor.log`, paired with retraining (`project/src/retrain.py`) and promotion gating.

