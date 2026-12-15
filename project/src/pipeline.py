from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from project.src.evaluate import run_evaluation
from project.src.ingest import IngestionConfig, list_available_months, load_months, load_vehicles
from project.src.monitor import run_monitoring
from project.src.preprocess import (
    build_point_in_time_features,
    clean_raw_tables,
)
from project.src.retrain import _build_preprocessor
from project.src.validate import validate_raw_or_cleaned_tables
from project.src.versioning import create_snapshot

LOGGER = logging.getLogger("fleet_pipeline")


def setup_pipeline_logger(log_path: Path = Path("project/logs/pipeline.log")) -> logging.Logger:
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


def run_pipeline(
    data_dir: Path = Path("project/data"),
    processed_dir: Path = Path("project/data/processed"),
    versions_root: Path = Path("project/data/versions"),
    snapshot_version: str | None = None,
    tracking_uri: str = "sqlite:///project/mlflow.db",
    report_path: Path = Path("project/reports/pipeline_summary.json"),
) -> dict[str, Any]:
    logger = setup_pipeline_logger()
    cfg = IngestionConfig(data_dir=data_dir)
    discovered = list_available_months(cfg)

    vehicles_df = load_vehicles(cfg, logger)
    hist_t, hist_r, _ = load_months(
        cfg.history_dir,
        discovered.get("history", []),
        cfg,
        logger,
        source_label="history",
    )

    v_clean, t_clean, r_clean = clean_raw_tables(vehicles_df, hist_t, hist_r, logger)
    validate_raw_or_cleaned_tables(v_clean, t_clean, r_clean)

    features_df = build_point_in_time_features(
        v_clean,
        t_clean,
        r_clean,
        horizon_days=14,
        max_observation_date=t_clean["date"].max(),
    )

    labeled = features_df.loc[features_df["label_mature"]].copy()
    labeled = labeled.sort_values(["date", "vehicle_id"]).reset_index(drop=True)
    split_idx = max(1, int(len(labeled) * 0.75))
    train_df = labeled.iloc[:split_idx].copy()
    val_df = labeled.iloc[split_idx:].copy()

    preprocessor = _build_preprocessor()
    preprocessor.fit(train_df)

    processed_dir.mkdir(parents=True, exist_ok=True)
    hist_path = processed_dir / "history_features.parquet"
    train_path = processed_dir / "train_labeled.parquet"
    val_path = processed_dir / "val_labeled.parquet"

    features_df.to_parquet(hist_path, index=False)
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)

    pipeline_path = Path("project/artifacts/preprocess_pipeline.joblib")
    pipeline_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, pipeline_path)

    snap_tag = snapshot_version or f"pipeline-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    manifest = create_snapshot(
        version_id=snap_tag,
        source_dir=processed_dir,
        versions_root=versions_root,
        description="Automated pipeline snapshot",
    )

    eval_summary = run_evaluation(
        train_parquet=train_path,
        val_parquet=val_path,
        pipeline_path=pipeline_path,
        tracking_uri=tracking_uri,
    )
    drift_report = run_monitoring(
        config=cfg,
        ref_parquet=train_path,
    )

    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_version": manifest["version_id"],
        "champion_model": eval_summary["champion_model"],
        "monitored_batches": [
            {
                "month": b["month"],
                "rows": b["rows"],
                "overall_status": b["overall_status"],
                "prob_psi": b["prediction_monitoring"]["psi"],
                "prob_ks": b["prediction_monitoring"]["ks_stat"],
            }
            for b in drift_report["batches"]
        ],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Pipeline run complete snapshot=%s champion=%s", snap_tag, eval_summary["champion_model"])
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end fleet MLOps pipeline.")
    parser.add_argument("--data-dir", type=Path, default=Path("project/data"))
    parser.add_argument("--snapshot-version", default=None)
    parser.add_argument("--tracking-uri", default="sqlite:///project/mlflow.db")
    args = parser.parse_args()
    summary = run_pipeline(
        data_dir=args.data_dir,
        snapshot_version=args.snapshot_version,
        tracking_uri=args.tracking_uri,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
