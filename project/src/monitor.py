from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from project.src.ingest import IngestionConfig, list_available_months, load_months, load_vehicles
from project.src.preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_point_in_time_features,
    clean_raw_tables,
)

MONITOR_NUMERIC_COLS: list[str] = [
    "odometer_km",
    "km_today",
    "max_engine_temp_c",
    "min_oil_pressure_kpa",
    "min_battery_v",
    "fuel_l_per_100km",
    "active_fault_codes",
    "cargo_load_pct",
    "days_since_last_service",
    "km_since_last_service",
    "roll7_km_mean",
    "roll7_harsh_brake_sum",
    "roll7_max_engine_temp_mean",
]

LOGGER = logging.getLogger("fleet_monitor")


def setup_monitor_logger(log_path: Path = Path("project/logs/monitor.log")) -> logging.Logger:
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


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    ref = reference[np.isfinite(reference)]
    cur = current[np.isfinite(current)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 2:
        return 0.0

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-6
    ref_pct = np.maximum(ref_counts / max(len(ref), 1), eps)
    cur_pct = np.maximum(cur_counts / max(len(cur), 1), eps)

    psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(0.0, psi_val)


def classify_drift_status(psi: float, ks_stat: float) -> str:
    if psi >= 0.25 or ks_stat >= 0.20:
        return "DRIFT"
    if psi >= 0.10 or ks_stat >= 0.10:
        return "WARN"
    return "OK"


def score_dataframe(df: pd.DataFrame, bundle: dict[str, Any]) -> np.ndarray:
    preprocessor = bundle["preprocessor"]
    estimator = bundle["estimator"]
    feature_cols: list[str] = list(bundle.get("feature_cols", NUMERIC_FEATURES + CATEGORICAL_FEATURES))

    work = df.copy()
    for col in NUMERIC_FEATURES:
        if col not in work.columns:
            work[col] = np.nan
    for col in CATEGORICAL_FEATURES:
        if col not in work.columns:
            work[col] = "UNKNOWN"
        else:
            work[col] = work[col].fillna("UNKNOWN").astype(str)

    X = preprocessor.transform(work[feature_cols])
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        return np.zeros(len(work), dtype=float) if proba.shape[1] == 1 else proba[:, 1]
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
        return 1.0 / (1.0 + np.exp(-scores))
    return estimator.predict(X).astype(float)


def run_monitoring(
    config: IngestionConfig,
    ref_parquet: Path = Path("project/data/processed/train_labeled.parquet"),
    champion_path: Path = Path("project/artifacts/champion_model.joblib"),
    report_path: Path = Path("project/reports/drift_report.json"),
    log_path: Path = Path("project/logs/monitor.log"),
) -> dict[str, Any]:
    logger = setup_monitor_logger(log_path)
    ref_df = pd.read_parquet(ref_parquet)
    bundle = joblib.load(champion_path)
    threshold = float(bundle.get("threshold", 0.5))

    ref_probs = score_dataframe(ref_df, bundle)
    ref_pos_rate = float((ref_probs >= threshold).mean())
    ref_mean_prob = float(np.mean(ref_probs))

    discovered = list_available_months(config)
    batch_months = discovered.get("batches", [])
    if not batch_months:
        raise ValueError("No batch months found to monitor.")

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
        batch_months,
        config,
        logger,
        source_label="batches",
    )

    combined_t = pd.concat([hist_t, batch_t], ignore_index=True)
    combined_r = pd.concat([hist_r, batch_r], ignore_index=True) if not batch_r.empty else hist_r

    v_clean, t_clean, r_clean = clean_raw_tables(vehicles_df, combined_t, combined_r, logger)
    all_features = build_point_in_time_features(
        v_clean,
        t_clean,
        r_clean,
        horizon_days=14,
        max_observation_date=t_clean["date"].max(),
    )

    batch_summaries: list[dict[str, Any]] = []
    for month in batch_months:
        year_str, mon_str = month.split("-")
        y_int, m_int = int(year_str), int(mon_str)
        m_df = all_features.loc[
            (all_features["date"].dt.year == y_int) & (all_features["date"].dt.month == m_int)
        ].copy()
        if m_df.empty:
            logger.warning("Batch %s has 0 rows after date filter; skipping.", month)
            continue

        m_probs = score_dataframe(m_df, bundle)
        m_pos_rate = float((m_probs >= threshold).mean())
        m_mean_prob = float(np.mean(m_probs))

        prob_psi = compute_psi(ref_probs, m_probs)
        prob_ks_stat, prob_ks_pval = ks_2samp(ref_probs, m_probs)
        prob_status = classify_drift_status(prob_psi, float(prob_ks_stat))

        feature_metrics: list[dict[str, Any]] = []
        worst_status = prob_status
        status_rank = {"OK": 0, "WARN": 1, "DRIFT": 2}

        for feat in MONITOR_NUMERIC_COLS:
            if feat not in ref_df.columns or feat not in m_df.columns:
                continue
            r_vals = pd.to_numeric(ref_df[feat], errors="coerce").to_numpy(dtype=float)
            c_vals = pd.to_numeric(m_df[feat], errors="coerce").to_numpy(dtype=float)
            r_clean_vals = r_vals[np.isfinite(r_vals)]
            c_clean_vals = c_vals[np.isfinite(c_vals)]

            psi_val = compute_psi(r_clean_vals, c_clean_vals)
            ks_stat, ks_pval = ks_2samp(r_clean_vals, c_clean_vals)
            st = classify_drift_status(psi_val, float(ks_stat))
            if status_rank[st] > status_rank[worst_status]:
                worst_status = st

            feature_metrics.append(
                {
                    "feature": feat,
                    "psi": round(float(psi_val), 6),
                    "ks_stat": round(float(ks_stat), 6),
                    "ks_pvalue": round(float(ks_pval), 6),
                    "ref_mean": round(float(np.mean(r_clean_vals)), 4) if len(r_clean_vals) else None,
                    "batch_mean": round(float(np.mean(c_clean_vals)), 4) if len(c_clean_vals) else None,
                    "status": st,
                }
            )

        drifted_features = [fm["feature"] for fm in feature_metrics if fm["status"] != "OK"]
        batch_entry = {
            "month": month,
            "rows": len(m_df),
            "overall_status": worst_status,
            "drifted_or_warn_features": drifted_features,
            "prediction_monitoring": {
                "psi": round(float(prob_psi), 6),
                "ks_stat": round(float(prob_ks_stat), 6),
                "ks_pvalue": round(float(prob_ks_pval), 6),
                "ref_mean_prob": round(ref_mean_prob, 6),
                "batch_mean_prob": round(m_mean_prob, 6),
                "ref_predicted_positive_rate": round(ref_pos_rate, 6),
                "batch_predicted_positive_rate": round(m_pos_rate, 6),
                "status": prob_status,
            },
            "features": feature_metrics,
        }
        batch_summaries.append(batch_entry)
        logger.info(
            "Batch %s rows=%d status=%s prob_psi=%.4f prob_ks=%.4f flagged_features=%s",
            month,
            len(m_df),
            worst_status,
            prob_psi,
            prob_ks_stat,
            drifted_features,
        )

    report = {
        "reference_dataset": str(ref_parquet),
        "reference_rows": len(ref_df),
        "champion_model": bundle.get("model_name", "champion"),
        "thresholds": {"psi_warn": 0.10, "psi_drift": 0.25, "ks_warn": 0.10, "ks_drift": 0.20},
        "batches": batch_summaries,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Monitor batch telemetry and prediction drift.")
    parser.add_argument("--data-dir", type=Path, default=Path("project/data"))
    parser.add_argument(
        "--ref-parquet", type=Path, default=Path("project/data/processed/train_labeled.parquet")
    )
    parser.add_argument(
        "--champion-path", type=Path, default=Path("project/artifacts/champion_model.joblib")
    )
    parser.add_argument(
        "--report-path", type=Path, default=Path("project/reports/drift_report.json")
    )
    parser.add_argument("--log-path", type=Path, default=Path("project/logs/monitor.log"))
    args = parser.parse_args()

    cfg = IngestionConfig(data_dir=args.data_dir)
    report = run_monitoring(
        config=cfg,
        ref_parquet=args.ref_parquet,
        champion_path=args.champion_path,
        report_path=args.report_path,
        log_path=args.log_path,
    )
    compact = {
        "champion_model": report["champion_model"],
        "reference_rows": report["reference_rows"],
        "batches": [
            {
                "month": b["month"],
                "rows": b["rows"],
                "overall_status": b["overall_status"],
                "drifted_or_warn_features": b["drifted_or_warn_features"],
                "prediction_monitoring": b["prediction_monitoring"],
            }
            for b in report["batches"]
        ],
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
