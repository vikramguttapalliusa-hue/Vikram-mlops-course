from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

MONTH_PATTERN = re.compile(r"^\d{4}-\d{2}$")


@dataclass(frozen=True)
class IngestionConfig:
    data_dir: Path = Path("project/data")
    log_file: Path = Path("project/logs/ingest.log")
    max_retries: int = 3
    backoff_base_sec: float = 0.25

    @property
    def history_dir(self) -> Path:
        return self.data_dir / "history"

    @property
    def batches_dir(self) -> Path:
        return self.data_dir / "batches"


def setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("fleet_ingest")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
        logger.addHandler(file_handler)

    return logger


def read_csv_with_retry(
    csv_path: Path,
    logger: logging.Logger,
    max_retries: int = 3,
    backoff_base_sec: float = 0.25,
) -> pd.DataFrame:
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1")

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            if not csv_path.exists():
                raise FileNotFoundError(f"Missing required CSV file: {csv_path}")
            if not csv_path.is_file():
                raise OSError(f"Expected file path but found non-file: {csv_path}")
            df = pd.read_csv(csv_path, low_memory=False)
            logger.info(
                "Loaded %s (rows=%d, cols=%d) on attempt %d/%d",
                csv_path,
                len(df),
                len(df.columns),
                attempt,
                max_retries,
            )
            return df
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                sleep_sec = backoff_base_sec * (2 ** (attempt - 1))
                logger.warning(
                    "Read failed for %s (attempt %d/%d): %s. Retrying in %.2fs...",
                    csv_path,
                    attempt,
                    max_retries,
                    exc,
                    sleep_sec,
                )
                time.sleep(sleep_sec)
            else:
                logger.error(
                    "Exhausted all %d read attempts for %s: %s",
                    max_retries,
                    csv_path,
                    exc,
                )

    assert last_exc is not None
    raise last_exc


def _discover_months(directory: Path) -> list[str]:
    if not directory.exists():
        return []
    months: set[str] = set()
    for path in directory.glob("telemetry_*.csv"):
        token = path.stem.removeprefix("telemetry_")
        if MONTH_PATTERN.match(token) and (directory / f"repairs_{token}.csv").exists():
            months.add(token)
    return sorted(months)


def list_available_months(config: IngestionConfig) -> dict[str, list[str]]:
    return {
        "history": _discover_months(config.history_dir),
        "batches": _discover_months(config.batches_dir),
    }


def load_vehicles(config: IngestionConfig, logger: logging.Logger) -> pd.DataFrame:
    vehicles_path = config.history_dir / "vehicles.csv"
    return read_csv_with_retry(
        vehicles_path,
        logger=logger,
        max_retries=config.max_retries,
        backoff_base_sec=config.backoff_base_sec,
    )


def load_month_pair(
    directory: Path,
    month: str,
    config: IngestionConfig,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not MONTH_PATTERN.match(month):
        raise ValueError(f"Invalid month format '{month}'; expected YYYY-MM")

    telemetry_path = directory / f"telemetry_{month}.csv"
    repairs_path = directory / f"repairs_{month}.csv"

    telemetry_df = read_csv_with_retry(
        telemetry_path,
        logger=logger,
        max_retries=config.max_retries,
        backoff_base_sec=config.backoff_base_sec,
    )
    repairs_df = read_csv_with_retry(
        repairs_path,
        logger=logger,
        max_retries=config.max_retries,
        backoff_base_sec=config.backoff_base_sec,
    )
    return telemetry_df, repairs_df


def load_months(
    directory: Path,
    months: Iterable[str],
    config: IngestionConfig,
    logger: logging.Logger,
    source_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    month_list = sorted(set(months))
    if not month_list:
        raise ValueError(f"No {source_label} months specified or discovered in {directory}")

    telemetry_frames: list[pd.DataFrame] = []
    repairs_frames: list[pd.DataFrame] = []

    for month in month_list:
        t_df, r_df = load_month_pair(directory, month, config, logger)
        t_df = t_df.copy()
        r_df = r_df.copy()
        t_df["_source_period"] = month
        t_df["_source_split"] = source_label
        r_df["_source_period"] = month
        r_df["_source_split"] = source_label
        telemetry_frames.append(t_df)
        repairs_frames.append(r_df)

    combined_telemetry = pd.concat(telemetry_frames, ignore_index=True)
    combined_repairs = pd.concat(repairs_frames, ignore_index=True)
    logger.info(
        "Ingested %s months=%s -> telemetry_rows=%d, repairs_rows=%d",
        source_label,
        month_list,
        len(combined_telemetry),
        len(combined_repairs),
    )
    return combined_telemetry, combined_repairs, month_list


def run_ingestion(
    config: IngestionConfig,
    include_history: bool = True,
    batches: list[str] | None = None,
) -> dict[str, object]:
    logger = setup_logger(config.log_file)
    discovered = list_available_months(config)
    logger.info("Discovered datasets: %s", json.dumps(discovered))

    vehicles_df = load_vehicles(config, logger)
    summary: dict[str, object] = {
        "discovered": discovered,
        "vehicles_rows": len(vehicles_df),
        "vehicles_cols": list(vehicles_df.columns),
    }

    if include_history:
        hist_t, hist_r, hist_months = load_months(
            config.history_dir,
            discovered["history"],
            config,
            logger,
            source_label="history",
        )
        summary["history"] = {
            "months": hist_months,
            "telemetry_rows": len(hist_t),
            "repairs_rows": len(hist_r),
        }

    selected_batches = discovered["batches"] if batches is None else batches
    if selected_batches:
        batch_t, batch_r, batch_months = load_months(
            config.batches_dir,
            selected_batches,
            config,
            logger,
            source_label="batch",
        )
        summary["batches"] = {
            "months": batch_months,
            "telemetry_rows": len(batch_t),
            "repairs_rows": len(batch_r),
        }
    else:
        summary["batches"] = {"months": [], "telemetry_rows": 0, "repairs_rows": 0}

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest fleet telemetry and repair data.")
    parser.add_argument("--data-dir", type=Path, default=Path("project/data"))
    parser.add_argument("--log-file", type=Path, default=Path("project/logs/ingest.log"))
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--backoff-base-sec", type=float, default=0.25)
    parser.add_argument("--skip-history", action="store_true")
    parser.add_argument(
        "--batches",
        nargs="*",
        default=None,
        help="Specific YYYY-MM batch months to load (defaults to all discovered batches).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = IngestionConfig(
        data_dir=args.data_dir,
        log_file=args.log_file,
        max_retries=args.max_retries,
        backoff_base_sec=args.backoff_base_sec,
    )
    result = run_ingestion(
        cfg,
        include_history=not args.skip_history,
        batches=args.batches,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
