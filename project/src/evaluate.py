from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from project.src.preprocess import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@dataclass(frozen=True)
class PromotionRule:
    primary_cv_metric: str
    min_cv_pr_auc_gain: float
    max_val_roc_auc_drop: float
    max_val_f1_drop: float
    n_splits: int
    n_repeats: int
    random_state: int
    threshold: float = 0.5


def load_promotion_rule(rule_path: Path) -> PromotionRule:
    raw = json.loads(rule_path.read_text(encoding="utf-8-sig"))
    splitter = raw.get("cv_splitter", {})
    return PromotionRule(
        primary_cv_metric=raw.get("primary_cv_metric", "cv_pr_auc_mean"),
        min_cv_pr_auc_gain=float(raw.get("min_cv_pr_auc_gain", 0.015)),
        max_val_roc_auc_drop=float(raw.get("max_val_roc_auc_drop", 0.005)),
        max_val_f1_drop=float(raw.get("max_val_f1_drop", 0.02)),
        n_splits=int(splitter.get("n_splits", 5)),
        n_repeats=int(splitter.get("n_repeats", 2)),
        random_state=int(splitter.get("random_state", 42)),
        threshold=float(raw.get("classification_threshold", 0.5)),
    )


def _positive_proba(model: object, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.shape[1] == 1:
            return np.zeros(len(X), dtype=float)
        return proba[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores))
    return model.predict(X).astype(float)


def evaluate_candidates(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    rule: PromotionRule,
) -> list[dict[str, object]]:
    cv = RepeatedStratifiedKFold(
        n_splits=rule.n_splits,
        n_repeats=rule.n_repeats,
        random_state=rule.random_state,
    )

    candidates: list[tuple[str, object]] = [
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

    results: list[dict[str, object]] = []
    for name, estimator in candidates:
        cv_scores = cross_val_score(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring="average_precision",
            n_jobs=1,
        )
        estimator.fit(X_train, y_train)
        val_probs = _positive_proba(estimator, X_val)
        val_preds = (val_probs >= rule.threshold).astype(int)

        val_pr_auc = float(average_precision_score(y_val, val_probs))
        val_roc_auc = float(roc_auc_score(y_val, val_probs))
        val_f1 = float(f1_score(y_val, val_preds, zero_division=0))
        val_precision = float(precision_score(y_val, val_preds, zero_division=0))
        val_recall = float(recall_score(y_val, val_preds, zero_division=0))

        results.append(
            {
                "model_name": name,
                "estimator": estimator,
                "cv_pr_auc_mean": round(float(np.mean(cv_scores)), 6),
                "cv_pr_auc_std": round(float(np.std(cv_scores)), 6),
                "val_pr_auc": round(val_pr_auc, 6),
                "val_roc_auc": round(val_roc_auc, 6),
                "val_f1": round(val_f1, 6),
                "val_precision": round(val_precision, 6),
                "val_recall": round(val_recall, 6),
            }
        )
    return results


def select_champion(
    evaluated: list[dict[str, object]],
    rule: PromotionRule,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    if not evaluated:
        raise ValueError("No evaluated models available for promotion selection.")

    baseline = evaluated[0]
    champion = baseline
    decisions: list[dict[str, object]] = [
        {
            "model_name": baseline["model_name"],
            "promoted": True,
            "reason": "Initial baseline incumbent",
        }
    ]

    for cand in evaluated[1:]:
        cv_gain = float(cand["cv_pr_auc_mean"]) - float(champion["cv_pr_auc_mean"])
        roc_delta = float(cand["val_roc_auc"]) - float(champion["val_roc_auc"])
        f1_delta = float(cand["val_f1"]) - float(champion["val_f1"])

        meets_cv = cv_gain >= rule.min_cv_pr_auc_gain
        meets_roc = roc_delta >= -rule.max_val_roc_auc_drop
        meets_f1 = f1_delta >= -rule.max_val_f1_drop
        promoted = bool(meets_cv and meets_roc and meets_f1)

        reason = (
            f"cv_pr_auc_gain={cv_gain:+.6f} (req>={rule.min_cv_pr_auc_gain:+.6f}), "
            f"val_roc_delta={roc_delta:+.6f} (req>={-rule.max_val_roc_auc_drop:+.6f}), "
            f"val_f1_delta={f1_delta:+.6f} (req>={-rule.max_val_f1_drop:+.6f})"
        )
        decisions.append(
            {
                "model_name": cand["model_name"],
                "promoted": promoted,
                "reason": reason,
            }
        )
        if promoted:
            champion = cand

    return champion, decisions


def run_evaluation(
    train_parquet: Path = Path("project/data/processed/train_labeled.parquet"),
    val_parquet: Path = Path("project/data/processed/val_labeled.parquet"),
    pipeline_path: Path = Path("project/artifacts/preprocess_pipeline.joblib"),
    rule_path: Path = Path("project/docs/promotion_rule.json"),
    champion_out: Path = Path("project/artifacts/champion_model.joblib"),
    report_out: Path = Path("project/reports/evaluation_summary.json"),
    tracking_uri: str = "sqlite:///project/mlflow.db",
    experiment_name: str = "fleet_14d_repair_prediction",
) -> dict[str, object]:
    rule = load_promotion_rule(rule_path)
    train_df = pd.read_parquet(train_parquet)
    val_df = pd.read_parquet(val_parquet)
    preprocessor = joblib.load(pipeline_path)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train = preprocessor.transform(train_df[feature_cols])
    y_train = train_df["target_repair_14d"].to_numpy(dtype=int)
    X_val = preprocessor.transform(val_df[feature_cols])
    y_val = val_df["target_repair_14d"].to_numpy(dtype=int)

    evaluated = evaluate_candidates(X_train, y_train, X_val, y_val, rule)
    champion, decisions = select_champion(evaluated, rule)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    decision_map = {d["model_name"]: d for d in decisions}
    for item in evaluated:
        m_name = str(item["model_name"])
        dec = decision_map[m_name]
        with mlflow.start_run(run_name=m_name):
            mlflow.log_param("model_name", m_name)
            mlflow.log_param("cv_splits", rule.n_splits)
            mlflow.log_param("cv_repeats", rule.n_repeats)
            mlflow.log_param("threshold", rule.threshold)
            mlflow.log_param("promoted", bool(dec["promoted"]))
            for metric_key in [
                "cv_pr_auc_mean",
                "cv_pr_auc_std",
                "val_pr_auc",
                "val_roc_auc",
                "val_f1",
                "val_precision",
                "val_recall",
            ]:
                mlflow.log_metric(metric_key, float(item[metric_key]))

    champion_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": champion["model_name"],
            "estimator": champion["estimator"],
            "preprocessor": preprocessor,
            "feature_cols": feature_cols,
            "threshold": rule.threshold,
        },
        champion_out,
    )

    serializable_models = [
        {k: v for k, v in item.items() if k != "estimator"} for item in evaluated
    ]
    summary = {
        "experiment_name": experiment_name,
        "tracking_uri": tracking_uri,
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "promotion_rule": {
            "min_cv_pr_auc_gain": rule.min_cv_pr_auc_gain,
            "max_val_roc_auc_drop": rule.max_val_roc_auc_drop,
            "max_val_f1_drop": rule.max_val_f1_drop,
            "threshold": rule.threshold,
        },
        "models": serializable_models,
        "promotion_decisions": decisions,
        "champion_model": champion["model_name"],
        "champion_artifact": str(champion_out),
    }

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(summary, indent=2), encoding="utf-8-sig")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate baseline and candidate models with MLflow.")
    parser.add_argument("--tracking-uri", default="sqlite:///project/mlflow.db")
    parser.add_argument("--experiment-name", default="fleet_14d_repair_prediction")
    args = parser.parse_args()
    summary = run_evaluation(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
