from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from project.src.preprocess import CATEGORICAL_FEATURES, NUMERIC_FEATURES

LOGGER = logging.getLogger("fleet_serve")


def setup_serve_logger(log_path: Path = Path("project/logs/serve.log")) -> logging.Logger:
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


def _is_authorized(headers: Any, expected_api_key: str) -> bool:
    if not expected_api_key:
        return True
    provided = (headers.get("X-API-Key") or "").strip()
    if not provided:
        return False
    return hmac.compare_digest(provided, expected_api_key)


class FleetPredictor:
    def __init__(self, artifact_path: Path = Path("project/artifacts/champion_model.joblib")) -> None:
        if not artifact_path.exists():
            raise FileNotFoundError(f"Champion artifact not found: {artifact_path}")
        bundle = joblib.load(artifact_path)
        self.model_name: str = str(bundle.get("model_name", "champion"))
        self.estimator: Any = bundle["estimator"]
        self.preprocessor: Any = bundle["preprocessor"]
        self.feature_cols: list[str] = list(
            bundle.get("feature_cols", NUMERIC_FEATURES + CATEGORICAL_FEATURES)
        )
        self.threshold: float = float(bundle.get("threshold", 0.5))
        self.artifact_path: Path = artifact_path

    def _prepare_records(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        if not records:
            raise ValueError("Payload 'records' must be a non-empty list of objects.")
        df = pd.DataFrame(records).copy()

        if "max_engine_temp_c" not in df.columns and "max_engine_temp_f" in df.columns:
            temp_f = pd.to_numeric(df["max_engine_temp_f"], errors="coerce")
            df["max_engine_temp_c"] = (temp_f - 32.0) * 5.0 / 9.0
        elif "max_engine_temp_c" in df.columns and "max_engine_temp_f" in df.columns:
            temp_f = pd.to_numeric(df["max_engine_temp_f"], errors="coerce")
            temp_c = pd.to_numeric(df["max_engine_temp_c"], errors="coerce")
            df["max_engine_temp_c"] = temp_c.fillna((temp_f - 32.0) * 5.0 / 9.0)

        for col in NUMERIC_FEATURES:
            if col not in df.columns:
                df[col] = np.nan
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        for col in CATEGORICAL_FEATURES:
            if col not in df.columns:
                df[col] = "UNKNOWN"
            else:
                df[col] = df[col].fillna("UNKNOWN").astype(str).str.strip()

        return df[self.feature_cols]

    def predict(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prepared = self._prepare_records(records)
        X = self.preprocessor.transform(prepared)

        if hasattr(self.estimator, "predict_proba"):
            proba = self.estimator.predict_proba(X)
            probs = np.zeros(len(prepared), dtype=float) if proba.shape[1] == 1 else proba[:, 1]
        elif hasattr(self.estimator, "decision_function"):
            scores = self.estimator.decision_function(X)
            probs = 1.0 / (1.0 + np.exp(-scores))
        else:
            probs = self.estimator.predict(X).astype(float)

        preds = (probs >= self.threshold).astype(int)
        results: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            raw_vid = str(rec.get("vehicle_id", f"row_{idx}")).strip()
            norm_vid = raw_vid.upper().replace("-", "")
            prob_val = round(float(probs[idx]), 6)
            results.append(
                {
                    "index": idx,
                    "vehicle_id": norm_vid,
                    "repair_probability_14d": prob_val,
                    "predicted_repair_14d": int(preds[idx]),
                    "threshold": self.threshold,
                    "model_name": self.model_name,
                }
            )
        return results


def build_handler(
    predictor: FleetPredictor,
    api_key: str = "",
) -> type[BaseHTTPRequestHandler]:
    expected_key = api_key.strip()

    class FleetHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model_name": predictor.model_name,
                        "threshold": predictor.threshold,
                        "artifact": str(predictor.artifact_path),
                        "auth_enabled": bool(expected_key),
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    },
                )
                return
            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/predict":
                self._send_json(404, {"error": f"Unknown path: {self.path}"})
                return

            if not _is_authorized(self.headers, expected_key):
                LOGGER.warning("Unauthorized /predict request from %s", self.client_address)
                self._send_json(401, {"error": "Unauthorized: missing or invalid X-API-Key"})
                return

            content_len = int(self.headers.get("Content-Length", "0"))
            if content_len <= 0:
                self._send_json(400, {"error": "Empty request body"})
                return

            try:
                body = json.loads(self.rfile.read(content_len).decode("utf-8"))
                records = body.get("records") if isinstance(body, dict) else body
                if not isinstance(records, list):
                    raise ValueError("Request JSON must contain a 'records' list or be a list of dicts.")
                predictions = predictor.predict(records)
                LOGGER.info(
                    "Served /predict batch_size=%d model=%s",
                    len(predictions),
                    predictor.model_name,
                )
                self._send_json(
                    200,
                    {
                        "count": len(predictions),
                        "model_name": predictor.model_name,
                        "predictions": predictions,
                    },
                )
            except Exception as exc:
                LOGGER.warning("Bad /predict request: %s", exc)
                self._send_json(400, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return FleetHandler


def start_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    artifact_path: Path = Path("project/artifacts/champion_model.joblib"),
    log_path: Path = Path("project/logs/serve.log"),
    api_key: str | None = None,
) -> ThreadingHTTPServer:
    setup_serve_logger(log_path)
    predictor = FleetPredictor(artifact_path=artifact_path)
    resolved_key = os.environ.get("API_KEY", "").strip() if api_key is None else api_key.strip()
    server = ThreadingHTTPServer((host, port), build_handler(predictor, api_key=resolved_key))
    LOGGER.info(
        "Serving model=%s on http://%s:%d auth_enabled=%s",
        predictor.model_name,
        host,
        port,
        bool(resolved_key),
    )
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve promoted 14-day fleet repair model.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--artifact-path",
        type=Path,
        default=Path("project/artifacts/champion_model.joblib"),
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=Path("project/logs/serve.log"),
    )
    args = parser.parse_args()

    server = start_server(
        host=args.host,
        port=args.port,
        artifact_path=args.artifact_path,
        log_path=args.log_path,
    )
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        LOGGER.info("Shutting down serving server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())