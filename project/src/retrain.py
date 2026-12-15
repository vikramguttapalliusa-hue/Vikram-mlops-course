from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from project.src.evaluate import _positive_proba, load_promotion_rule, select_champion
from project.src.ingest import IngestionConfig, list_available_months, load_months, load_vehicles
from project.src.preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_point_in_time_features,
    clean_raw_tables,
)
from project.src.validate import validate_raw_or_cleaned_tables

LOGGER = logging.getLogger("fleet_retrain")


def setup_retrain_logger(log_path: Path = Path("project/logs/retrain.log")) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    LOGGER.addHandler(fh)
    LOGGER.addHandler(sh)
    return LOGGER


def _build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def run_retrain(
    config: IngestionConfig,
    train_end_month: str = "2025-09",
    val_month: str = "2025-10",
    rule_path: Path = Path("project/docs/promotion_rule.json"),
    incumbent_artifact: Path = Path("project/artifacts/champion_model.joblib"),
    output_artifact: Path = Path("project/artifacts/champion_model.joblib"),
    pipeline_out: Path = Path("project/artifacts/preprocess_pipeline.joblib"),
    report_out: Path = Path("project/reports/retrain_summary.json"),
    tracking_uri: str = "sqlite:///project/mlflow.db",
    experiment_name: str = "fleet_14d_repair_prediction",
    horizon_days: int = 14,
) -> dict[str, Any]:
    logger = setup_retrain_logger()
    rule = load_promotion_rule(rule_path)
    discovered = list_available_months(config)

    vehicles_df = load_vehicles(config, logger)
    hist_t, hist_r, _ = load_months(
        config.history_dir,
        discovered.get("history", []),
        config,
        logger,
        source_label="history",
    )
    batch_t, batch_r, _ = load_months(
        config.batches_dir,
        discovered.get("batches", []),
        config,
        logger,
        source_label="batches",
    )

    all_t = pd.concat([hist_t, batch_t], ignore_index=True)
    all_r = pd.concat([hist_r, batch_r], ignore_index=True) if not batch_r.empty else hist_r

    v_clean, t_clean, r_clean = clean_raw_tables(vehicles_df, all_t, all_r, logger)
    validate_raw_or_cleaned_tables(v_clean, t_clean, r_clean)

    max_obs_date = t_clean["date"].max()
    features_df = build_point_in_time_features(
        v_clean,
        t_clean,
        r_clean,
        horizon_days=horizon_days,
        max_observation_date=max_obs_date,
    )

    labeled = features_df.loc[features_df["label_mature"]].copy()
    labeled["ym"] = labeled["date"].dt.to_period("M").astype(str)

    train_df = labeled.loc[labeled["ym"] <= train_end_month].copy()
    val_df = labeled.loc[labeled["ym"] == val_month].copy()
    if train_df.empty or val_df.empty:
        raise ValueError(
            f"Retrain split empty: train_rows={len(train_df)} (<= {train_end_month}), "
            f"val_rows={len(val_df)} (== {val_month})"
        )

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    preprocessor = _build_preprocessor()
    X_train = preprocessor.fit_transform(train_df[feature_cols])
    X_val = preprocessor.transform(val_df[feature_cols])
    y_train = train_df["target_repair_14d"].to_numpy(dtype=int)
    y_val = val_df["target_repair_14d"].to_numpy(dtype=int)

    cv = RepeatedStratifiedKFold(
        n_splits=rule.n_splits,
        n_repeats=rule.n_repeats,
        random_state=rule.random_state,
    )
    candidates: list[tuple[str, Any]] = [
        ("dummy_prior", DummyClassifier(strategy="prior")),
        (
            "logistic_regression",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=rule.random_state),
        ),
        (
            "hist_gradient_boosting",
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_depth=6,
                random_state=rule.random_state,
            ),
        ),
    ]

    evaluated: list[dict[str, Any]] = []
    for name, estimator in candidates:
        cv_scores = cross_val_score(estimator, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
        estimator.fit(X_train, y_train)
        val_probs = _positive_proba(estimator, X_val)
        val_preds = (val_probs >= rule.threshold).astype(int)

        evaluated.append(
            {
                "model_name": name,
                "estimator": estimator,
                "cv_pr_auc_mean": round(float(np.mean(cv_scores)), 6),
                "cv_pr_auc_std": round(float(np.std(cv_scores)), 6),
                "val_pr_auc": round(float(average_precision_score(y_val, val_probs)), 6),
                "val_roc_auc": round(float(roc_auc_score(y_val, val_probs)), 6),
                "val_f1": round(float(f1_score(y_val, val_preds, zero_division=0)), 6),
                "val_precision": round(float(precision_score(y_val, val_preds, zero_division=0)), 6),
                "val_recall": round(float(recall_score(y_val, val_preds, zero_division=0)), 6),
            }
        )

    champion, decisions = select_champion(evaluated, rule)

    incumbent_info: dict[str, Any] = {"present": False, "model_name": None, "val_pr_auc": None, "val_f1": None}
    if incumbent_artifact.exists():
        inc_bundle = joblib.load(incumbent_artifact)
        inc_X_val = inc_bundle["preprocessor"].transform(val_df[inc_bundle["feature_cols"]])
        inc_probs = _positive_proba(inc_bundle["estimator"], inc_X_val)
        inc_preds = (inc_probs >= float(inc_bundle.get("threshold", rule.threshold))).astype(int)
        incumbent_info = {
            "present": True,
            "model_name": inc_bundle.get("model_name"),
            "val_pr_auc": round(float(average_precision_score(y_val, inc_probs)), 6),
            "val_roc_auc": round(float(roc_auc_score(y_val, inc_probs)), 6),
            "val_f1": round(float(f1_score(y_val, inc_preds, zero_division=0)), 6),
        }

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    decision_map = {d["model_name"]: d for d in decisions}
    for item in evaluated:
        m_name = str(item["model_name"])
        dec = decision_map[m_name]
        with mlflow.start_run(run_name=f"retrain_{m_name}"):
            mlflow.log_param("stage", "retrain")
            mlflow.log_param("model_name", m_name)
            mlflow.log_param("train_end_month", train_end_month)
            mlflow.log_param("val_month", val_month)
            mlflow.log_param("promoted", bool(dec["promoted"]))
            for k in ["cv_pr_auc_mean", "cv_pr_auc_std", "val_pr_auc", "val_roc_auc", "val_f1", "val_precision", "val_recall"]:
                mlflow.log_metric(k, float(item[k]))

    pipeline_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, pipeline_out)
    joblib.dump(
        {
            "model_name": champion["model_name"],
            "estimator": champion["estimator"],
            "preprocessor": preprocessor,
            "feature_cols": feature_cols,
            "threshold": rule.threshold,
            "retrained_at_utc": datetime.now(timezone.utc).isoformat(),
            "train_end_month": train_end_month,
            "val_month": val_month,
        },
        output_artifact,
    )

    summary = {
        "retrained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_end_month": train_end_month,
        "val_month": val_month,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "incumbent_on_val": incumbent_info,
        "selected_champion": champion["model_name"],
        "models": [{k: v for k, v in item.items() if k != "estimator"} for item in evaluated],
        "promotion_decisions": decisions,
        "artifact_path": str(output_artifact),
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Retrain complete train_end=%s val=%s train_rows=%d val_rows=%d champion=%s",
        train_end_month,
        val_month,
        len(train_df),
        len(val_df),
        champion["model_name"],
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrain and re-evaluate 14-day fleet repair model.")
    parser.add_argument("--data-dir", type=Path, default=Path("project/data"))
    parser.add_argument("--train-end-month", default="2025-09")
    parser.add_argument("--val-month", default="2025-10")
    parser.add_argument("--tracking-uri", default="sqlite:///project/mlflow.db")
    args = parser.parse_args()
    summary = run_retrain(
        config=IngestionConfig(data_dir=args.data_dir),
        train_end_month=args.train_end_month,
        val_month=args.val_month,
        tracking_uri=args.tracking_uri,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
