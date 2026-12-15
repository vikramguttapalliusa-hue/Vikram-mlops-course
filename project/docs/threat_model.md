\# Threat Model: Fleet Maintenance Prediction Pipeline



\## Scope \& Assets

\- \*\*Assets:\*\* Raw and processed fleet datasets (`project/data/`), preprocessing and model artifacts (`project/artifacts/preprocess\_pipeline.joblib`, `project/artifacts/champion\_model.joblib`), MLflow tracking store (`project/mlflow.db`), reports/logs (`project/reports/`, `project/logs/`), and the HTTP serving endpoint (`project/src/serve.py`).

\- \*\*Deployment Context:\*\* Local course environment (`mlops-course` / `.venv`), no cloud accounts or external API keys required for local pipeline execution.



\## Threats \& Mitigations



| Threat | Impact | Mitigation / Defense |

|---|---|---|

| \*\*Malformed or schema-invalid payloads\*\* | Crashes inference or produces invalid predictions | Input validation in `project/src/serve.py` (returning HTTP `400` on invalid request structure/payloads) and strict batch validation in `project/src/validate.py` |

| \*\*Poisoned, corrupted, or shifted batch data\*\* | Silent degradation, wrong features, or bad model updates | Schema/range/foreign-key validation (`validate.py`), snapshot versioning/rollback (`versioning.py`), PSI/KS drift checks (`monitor.py`), and gated retraining (`retrain.py`) |

| \*\*Model or artifact tampering / train-serve skew\*\* | Mismatched features or altered predictions | Single fitted preprocessing pipeline (`preprocess\_pipeline.joblib`) shared across training/evaluation/serving, versioned snapshots with SHA-256 checksums, and MLflow run tracking |

| \*\*Leaked secrets or credentials\*\* | Unauthorized access to services or external accounts | Keep secrets/keys in environment variables (never hardcoded in source files or committed to Git), and keep the pipeline local without paid external APIs |

| \*\*Unverified regressions\*\* | Broken data rules, drift logic, or serving endpoints | Automated `unittest` suite (`project/tests/test\_pipeline.py`) and CI checks before freezing/tagging releases |



