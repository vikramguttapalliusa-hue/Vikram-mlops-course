from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

REQUIRED_VEHICLE_COLS: set[str] = {
    "vehicle_id",
    "vehicle_type",
    "make",
    "model_year",
    "depot",
    "fuel_type",
}

REQUIRED_TELEMETRY_BASE_COLS: set[str] = {
    "date",
    "vehicle_id",
    "odometer_km",
    "km_today",
    "engine_hours_today",
    "idle_min",
    "avg_speed_kmh",
    "harsh_brake_count",
    "harsh_accel_count",
    "min_oil_pressure_kpa",
    "min_battery_v",
    "min_tire_pressure_kpa",
    "fuel_l_per_100km",
    "active_fault_codes",
    "cargo_load_pct",
    "ambient_temp_c",
    "last_service_date",
    "last_service_odometer_km",
}

REQUIRED_REPAIRS_COLS: set[str] = {
    "repair_id",
    "vehicle_id",
    "repair_date",
    "repair_type",
    "planned",
    "cost_usd",
    "downtime_days",
}

FORBIDDEN_IN_FEATURES: set[str] = {
    "driver_name",
    "repair_id",
    "repair_date",
    "repair_type",
    "planned",
    "cost_usd",
    "downtime_days",
    "target_repair_14d",
}


class DataValidationError(ValueError):
    """Raised when incoming or processed fleet data fails validation checks."""


@dataclass(frozen=True)
class ValidationReport:
    passed: bool
    checks_run: list[str]
    telemetry_rows: int
    repairs_rows: int
    vehicles_rows: int


def _require_columns(df: pd.DataFrame, required: set[str], table_name: str) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise DataValidationError(f"{table_name} missing required columns: {missing}")


def validate_feature_columns(feature_cols: Sequence[str]) -> None:
    leaked = sorted(set(feature_cols) & FORBIDDEN_IN_FEATURES)
    if leaked:
        raise DataValidationError(f"Forbidden/PII/label columns present in features: {leaked}")


def validate_raw_or_cleaned_tables(
    vehicles_df: pd.DataFrame,
    telemetry_df: pd.DataFrame,
    repairs_df: pd.DataFrame,
    require_clean_ranges: bool = True,
) -> ValidationReport:
    checks_run: list[str] = []

    if vehicles_df.empty:
        raise DataValidationError("vehicles table is empty")
    if telemetry_df.empty:
        raise DataValidationError("telemetry table is empty")
    if repairs_df.empty:
        raise DataValidationError("repairs table is empty")
    checks_run.append("non_empty_tables")

    _require_columns(vehicles_df, REQUIRED_VEHICLE_COLS, "vehicles")
    _require_columns(telemetry_df, REQUIRED_TELEMETRY_BASE_COLS, "telemetry")
    _require_columns(repairs_df, REQUIRED_REPAIRS_COLS, "repairs")

    has_temp_c = "max_engine_temp_c" in telemetry_df.columns
    has_temp_f = "max_engine_temp_f" in telemetry_df.columns
    if not (has_temp_c or has_temp_f):
        raise DataValidationError(
            "telemetry missing engine temperature column (expected max_engine_temp_c or max_engine_temp_f)"
        )
    checks_run.append("required_schemas")

    veh_ids = set(vehicles_df["vehicle_id"].dropna().astype(str).str.strip())
    if not veh_ids:
        raise DataValidationError("vehicles table has no valid vehicle_id values")

    tel_ids = set(telemetry_df["vehicle_id"].dropna().astype(str).str.strip())
    unknown_tel_ids = sorted(tel_ids - veh_ids)
    if unknown_tel_ids:
        raise DataValidationError(
            f"telemetry contains unknown vehicle_id values not in vehicles.csv: {unknown_tel_ids[:10]}"
        )
    checks_run.append("vehicle_id_referential_integrity")

    planned_vals = set(repairs_df["planned"].dropna().astype(str).str.strip().str.upper())
    invalid_planned = sorted(planned_vals - {"Y", "N"})
    if invalid_planned:
        raise DataValidationError(f"repairs contains invalid planned values: {invalid_planned}")

    costs = pd.to_numeric(repairs_df["cost_usd"], errors="coerce")
    if (costs < 0).any():
        raise DataValidationError("repairs contains negative cost_usd values")
    downtime = pd.to_numeric(repairs_df["downtime_days"], errors="coerce")
    if (downtime < 0).any():
        raise DataValidationError("repairs contains negative downtime_days values")
    checks_run.append("repairs_domain_checks")

    cargo = pd.to_numeric(telemetry_df["cargo_load_pct"], errors="coerce")
    if ((cargo < 0) | (cargo > 100)).any():
        raise DataValidationError("telemetry contains cargo_load_pct outside [0, 100]")

    odo = pd.to_numeric(telemetry_df["odometer_km"], errors="coerce")
    if (odo < 0).any():
        raise DataValidationError("telemetry contains negative odometer_km")

    eng_hrs = pd.to_numeric(telemetry_df["engine_hours_today"], errors="coerce")
    if ((eng_hrs < 0) | (eng_hrs > 24)).any():
        raise DataValidationError("telemetry contains engine_hours_today outside [0, 24]")

    if require_clean_ranges:
        km_today = pd.to_numeric(telemetry_df["km_today"], errors="coerce")
        if (km_today < 0).any():
            raise DataValidationError("cleaned telemetry contains negative km_today values")
    checks_run.append("telemetry_domain_checks")

    return ValidationReport(
        passed=True,
        checks_run=checks_run,
        telemetry_rows=len(telemetry_df),
        repairs_rows=len(repairs_df),
        vehicles_rows=len(vehicles_df),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate fleet datasets loudly.")
    parser.add_argument("--vehicles", type=Path, default=Path("project/data/history/vehicles.csv"))
    parser.add_argument(
        "--telemetry", type=Path, default=Path("project/data/history/telemetry_2025-01.csv")
    )
    parser.add_argument(
        "--repairs", type=Path, default=Path("project/data/history/repairs_2025-01.csv")
    )
    parser.add_argument(
        "--allow-negative-km",
        action="store_true",
        help="Allow negative km_today when inspecting uncleaned raw files.",
    )
    args = parser.parse_args()

    v_df = pd.read_csv(args.vehicles, low_memory=False)
    t_df = pd.read_csv(args.telemetry, low_memory=False)
    r_df = pd.read_csv(args.repairs, low_memory=False)

    report = validate_raw_or_cleaned_tables(
        v_df,
        t_df,
        r_df,
        require_clean_ranges=not args.allow_negative_km,
    )
    print(
        json.dumps(
            {
                "passed": report.passed,
                "checks_run": report.checks_run,
                "vehicles_rows": report.vehicles_rows,
                "telemetry_rows": report.telemetry_rows,
                "repairs_rows": report.repairs_rows,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
