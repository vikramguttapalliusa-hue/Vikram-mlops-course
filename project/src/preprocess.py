from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from project.src.ingest import (
    IngestionConfig,
    list_available_months,
    load_months,
    load_vehicles,
    setup_logger,
)

NUMERIC_FEATURES: list[str] = [
    "odometer_km",
    "km_today",
    "engine_hours_today",
    "idle_min",
    "avg_speed_kmh",
    "harsh_brake_count",
    "harsh_accel_count",
    "max_engine_temp_c",
    "min_oil_pressure_kpa",
    "min_battery_v",
    "min_tire_pressure_kpa",
    "fuel_l_per_100km",
    "active_fault_codes",
    "cargo_load_pct",
    "ambient_temp_c",
    "model_year",
    "vehicle_age_years",
    "days_since_last_service",
    "km_since_last_service",
    "roll7_km_mean",
    "roll7_harsh_brake_sum",
    "roll7_max_engine_temp_mean",
    "roll7_active_fault_max",
]

CATEGORICAL_FEATURES: list[str] = [
    "vehicle_type",
    "make",
    "depot",
    "fuel_type",
]

FORBIDDEN_FEATURE_COLS: set[str] = {
    "driver_name",
    "repair_id",
    "repair_date",
    "repair_type",
    "planned",
    "cost_usd",
    "downtime_days",
    "target_repair_14d",
    "label_mature",
}


def normalize_vehicle_ids(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper().str.replace("-", "", regex=False)


def standardize_telemetry_units(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    out = df.copy()
    if "max_engine_temp_c" not in out.columns and "max_engine_temp_f" in out.columns:
        temp_f = pd.to_numeric(out["max_engine_temp_f"], errors="coerce")
        out["max_engine_temp_c"] = (temp_f - 32.0) * 5.0 / 9.0
        out = out.drop(columns=["max_engine_temp_f"])
        logger.info("Converted max_engine_temp_f to max_engine_temp_c in telemetry rows=%d", len(out))
    elif "max_engine_temp_c" in out.columns and "max_engine_temp_f" in out.columns:
        temp_f = pd.to_numeric(out["max_engine_temp_f"], errors="coerce")
        temp_c = pd.to_numeric(out["max_engine_temp_c"], errors="coerce")
        out["max_engine_temp_c"] = temp_c.fillna((temp_f - 32.0) * 5.0 / 9.0)
        out = out.drop(columns=["max_engine_temp_f"])
        logger.info("Merged max_engine_temp_f fallback into max_engine_temp_c")

    if "driver_name" in out.columns:
        out = out.drop(columns=["driver_name"])
    return out


def clean_raw_tables(
    vehicles_df: pd.DataFrame,
    telemetry_df: pd.DataFrame,
    repairs_df: pd.DataFrame,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    v_df = vehicles_df.drop_duplicates().copy()
    v_df["vehicle_id"] = normalize_vehicle_ids(v_df["vehicle_id"])
    v_df["model_year"] = pd.to_numeric(v_df["model_year"], errors="coerce")

    t_df = standardize_telemetry_units(telemetry_df, logger)
    before_dups = len(t_df)
    t_df = t_df.drop_duplicates().copy()
    removed_dups = before_dups - len(t_df)

    t_df["vehicle_id"] = normalize_vehicle_ids(t_df["vehicle_id"])
    t_df["date"] = pd.to_datetime(t_df["date"], errors="coerce")
    t_df["last_service_date"] = pd.to_datetime(t_df["last_service_date"], errors="coerce")

    num_cols_raw = [
        "odometer_km",
        "km_today",
        "engine_hours_today",
        "idle_min",
        "avg_speed_kmh",
        "harsh_brake_count",
        "harsh_accel_count",
        "max_engine_temp_c",
        "min_oil_pressure_kpa",
        "min_battery_v",
        "min_tire_pressure_kpa",
        "fuel_l_per_100km",
        "active_fault_codes",
        "cargo_load_pct",
        "ambient_temp_c",
        "last_service_odometer_km",
    ]
    for col in num_cols_raw:
        if col in t_df.columns:
            t_df[col] = pd.to_numeric(t_df[col], errors="coerce")

    neg_km_count = 0
    if "km_today" in t_df.columns:
        neg_km_count = int((t_df["km_today"] < 0).sum())
        t_df.loc[t_df["km_today"] < 0, "km_today"] = 0.0

    r_df = repairs_df.drop_duplicates().copy()
    r_df["vehicle_id"] = normalize_vehicle_ids(r_df["vehicle_id"])
    r_df["repair_date"] = pd.to_datetime(r_df["repair_date"], errors="coerce")
    if "planned" in r_df.columns:
        r_df["planned"] = r_df["planned"].astype(str).str.strip().str.upper()

    logger.info(
        "Cleaned tables: removed_telemetry_dups=%d, clipped_negative_km=%d, telemetry_rows=%d, repairs_rows=%d",
        removed_dups,
        neg_km_count,
        len(t_df),
        len(r_df),
    )
    return v_df, t_df, r_df


def build_point_in_time_features(
    vehicles_df: pd.DataFrame,
    telemetry_df: pd.DataFrame,
    repairs_df: pd.DataFrame,
    horizon_days: int = 14,
    max_observation_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    df = telemetry_df.merge(vehicles_df, on="vehicle_id", how="left")
    df = df.sort_values(["vehicle_id", "date"]).reset_index(drop=True)

    obs_year = df["date"].dt.year
    df["vehicle_age_years"] = (obs_year - df["model_year"]).clip(lower=0)
    df["days_since_last_service"] = (df["date"] - df["last_service_date"]).dt.days
    df["km_since_last_service"] = df["odometer_km"] - df["last_service_odometer_km"]

    grouped = df.groupby("vehicle_id", sort=False)
    df["roll7_km_mean"] = grouped["km_today"].transform(
        lambda s: s.rolling(window=7, min_periods=1).mean()
    )
    df["roll7_harsh_brake_sum"] = grouped["harsh_brake_count"].transform(
        lambda s: s.rolling(window=7, min_periods=1).sum()
    )
    df["roll7_max_engine_temp_mean"] = grouped["max_engine_temp_c"].transform(
        lambda s: s.rolling(window=7, min_periods=1).mean()
    )
    df["roll7_active_fault_max"] = grouped["active_fault_codes"].transform(
        lambda s: s.rolling(window=7, min_periods=1).max()
    )

    unplanned = repairs_df.loc[repairs_df["planned"] == "N", ["vehicle_id", "repair_date"]].dropna()
    merged_repairs = df[["vehicle_id", "date"]].reset_index().merge(
        unplanned, on="vehicle_id", how="left"
    )
    delta_days = (merged_repairs["repair_date"] - merged_repairs["date"]).dt.days
    merged_repairs["hit"] = (delta_days > 0) & (delta_days <= horizon_days)
    hits_by_row = merged_repairs.groupby("index")["hit"].any()

    df["target_repair_14d"] = hits_by_row.reindex(df.index, fill_value=False).astype(int)

    cutoff_date = max_observation_date if max_observation_date is not None else df["date"].max()
    if pd.notna(cutoff_date):
        df["label_mature"] = df["date"] <= (cutoff_date - pd.Timedelta(days=horizon_days))
    else:
        df["label_mature"] = True

    return df


def create_preprocessing_pipeline() -> Pipeline:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocessor", preprocessor)])


def fit_and_transform_splits(
    train_df: pd.DataFrame,
    eval_dfs: dict[str, pd.DataFrame],
) -> tuple[Pipeline, np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    for col in FORBIDDEN_FEATURE_COLS:
        if col in NUMERIC_FEATURES or col in CATEGORICAL_FEATURES:
            raise ValueError(f"Forbidden column leaked into feature lists: {col}")

    pipeline = create_preprocessing_pipeline()
    X_train = pipeline.fit_transform(train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    y_train = train_df["target_repair_14d"].to_numpy(dtype=int)

    transformed_eval: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, split_df in eval_dfs.items():
        X_split = pipeline.transform(split_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
        y_split = split_df["target_repair_14d"].to_numpy(dtype=int)
        transformed_eval[name] = (X_split, y_split)

    return pipeline, X_train, y_train, transformed_eval


def run_preprocessing(
    config: IngestionConfig,
    output_dir: Path = Path("project/data/processed"),
    artifact_path: Path = Path("project/artifacts/preprocess_pipeline.joblib"),
) -> dict[str, object]:
    logger = setup_logger(config.log_file)
    discovered = list_available_months(config)
    vehicles_df = load_vehicles(config, logger)
    hist_t, hist_r, hist_months = load_months(
        config.history_dir,
        discovered["history"],
        config,
        logger,
        source_label="history",
    )

    v_clean, t_clean, r_clean = clean_raw_tables(vehicles_df, hist_t, hist_r, logger)
    max_hist_date = max(t_clean["date"].max(), r_clean["repair_date"].max())
    features_df = build_point_in_time_features(
        v_clean,
        t_clean,
        r_clean,
        horizon_days=14,
        max_observation_date=max_hist_date,
    )

    labeled_df = features_df.loc[features_df["label_mature"]].copy()
    train_df = labeled_df.loc[labeled_df["date"] < pd.Timestamp("2025-05-01")].copy()
    val_df = labeled_df.loc[labeled_df["date"] >= pd.Timestamp("2025-05-01")].copy()

    pipeline, X_train, y_train, eval_arrays = fit_and_transform_splits(
        train_df,
        {"val": val_df},
    )
    X_val, y_val = eval_arrays["val"]

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    features_df.to_parquet(output_dir / "history_features.parquet", index=False)
    train_df.to_parquet(output_dir / "train_labeled.parquet", index=False)
    val_df.to_parquet(output_dir / "val_labeled.parquet", index=False)
    joblib.dump(pipeline, artifact_path)

    summary = {
        "history_months": hist_months,
        "total_history_rows": len(features_df),
        "mature_labeled_rows": len(labeled_df),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "train_positive_rate": round(float(y_train.mean()), 4),
        "val_positive_rate": round(float(y_val.mean()), 4),
        "X_train_shape": list(X_train.shape),
        "X_val_shape": list(X_val.shape),
        "pipeline_artifact": str(artifact_path),
    }
    logger.info("Preprocessing summary: %s", json.dumps(summary))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean and preprocess fleet data.")
    parser.add_argument("--data-dir", type=Path, default=Path("project/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("project/data/processed"))
    parser.add_argument(
        "--artifact-path",
        type=Path,
        default=Path("project/artifacts/preprocess_pipeline.joblib"),
    )
    args = parser.parse_args()
    cfg = IngestionConfig(data_dir=args.data_dir)
    summary = run_preprocessing(cfg, output_dir=args.output_dir, artifact_path=args.artifact_path)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
