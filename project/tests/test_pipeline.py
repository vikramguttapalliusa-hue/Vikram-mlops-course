from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from project.src.evaluate import PromotionRule, select_champion
from project.src.monitor import classify_drift_status, compute_psi
from project.src.serve import LOGGER as SERVE_LOGGER, start_server
from project.src.validate import DataValidationError, validate_raw_or_cleaned_tables
from project.src.versioning import create_snapshot


class TestPipelineVerification(unittest.TestCase):
    def test_validate_catches_negative_or_bad_fk(self) -> None:
        vehicles = pd.DataFrame({"vehicle_id": ["V001", "V002"]})
        telemetry = pd.DataFrame(
            {
                "vehicle_id": ["V001", "V999"],
                "date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
                "km_today": [-5.0, 120.0],
                "odometer_km": [10000.0, 10120.0],
            }
        )
        repairs = pd.DataFrame(
            {
                "vehicle_id": ["V001"],
                "date": pd.to_datetime(["2025-01-05"]),
                "planned": ["N"],
            }
        )
        with self.assertRaises(DataValidationError):
            validate_raw_or_cleaned_tables(vehicles, telemetry, repairs)

    def test_snapshot_creation_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "processed"
            versions_root = root / "versions"
            src_dir.mkdir(parents=True)

            sample_file = src_dir / "data.txt"
            sample_file.write_text("v1-payload", encoding="utf-8")

            manifest = create_snapshot(
                version_id="snap-v1",
                source_dir=src_dir,
                versions_root=versions_root,
                description="Test snapshot",
            )
            self.assertEqual(manifest["version_id"], "snap-v1")
            self.assertTrue((versions_root / "snap-v1").exists())

    def test_promotion_rule_blocks_f1_regression(self) -> None:
        rule = PromotionRule(
            primary_cv_metric="cv_pr_auc_mean",
            min_cv_pr_auc_gain=0.015,
            max_val_roc_auc_drop=0.005,
            max_val_f1_drop=0.02,
            n_splits=5,
            n_repeats=2,
            random_state=42,
            threshold=0.5,
        )
        evaluated = [
            {"model_name": "dummy_prior", "cv_pr_auc_mean": 0.12, "val_roc_auc": 0.50, "val_f1": 0.00},
            {"model_name": "lr", "cv_pr_auc_mean": 0.24, "val_roc_auc": 0.71, "val_f1": 0.30},
            {"model_name": "hgb", "cv_pr_auc_mean": 0.58, "val_roc_auc": 0.73, "val_f1": 0.15},
        ]
        champion, decisions = select_champion(evaluated, rule)
        self.assertEqual(champion["model_name"], "lr")
        by_name = {d["model_name"]: d["promoted"] for d in decisions}
        self.assertTrue(by_name["lr"])
        self.assertFalse(by_name["hgb"])

    def test_psi_and_drift_classification(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(loc=85.0, scale=5.0, size=2000)
        same = rng.normal(loc=85.1, scale=5.0, size=2000)
        shifted = rng.normal(loc=102.0, scale=8.0, size=2000)

        psi_same = compute_psi(ref, same)
        psi_shifted = compute_psi(ref, shifted)
        self.assertLess(psi_same, 0.10)
        self.assertEqual(classify_drift_status(psi_same, 0.02), "OK")
        self.assertGreater(psi_shifted, 0.25)
        self.assertEqual(classify_drift_status(psi_shifted, 0.40), "DRIFT")

    def test_http_health_predict_and_bad_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            X_df = pd.DataFrame(
                {
                    "km_today": [1.0, 2.0, 3.0, 4.0],
                    "max_engine_temp_c": [2.0, 3.0, 4.0, 5.0],
                }
            )
            y = np.array([0, 0, 1, 1])
            scaler = StandardScaler().fit(X_df)
            clf = LogisticRegression(random_state=42).fit(scaler.transform(X_df), y)

            artifact_path = root / "champion.joblib"
            joblib.dump(
                {
                    "model_name": "test_lr",
                    "estimator": clf,
                    "preprocessor": scaler,
                    "feature_cols": ["km_today", "max_engine_temp_c"],
                    "threshold": 0.5,
                },
                artifact_path,
            )

            server = start_server(
                host="127.0.0.1",
                port=0,
                artifact_path=artifact_path,
                log_path=root / "serve.log",
            )
            port = server.server_address[1]
            thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.05},
                daemon=True,
            )
            thread.start()
            try:
                health = json.loads(
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health").read().decode("utf-8")
                )
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["model_name"], "test_lr")

                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/predict",
                    data=json.dumps(
                        {"records": [{"vehicle_id": "V-007", "km_today": 150.0, "max_engine_temp_f": 194.0}]}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                pred = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
                self.assertEqual(pred["count"], 1)
                self.assertEqual(pred["predictions"][0]["vehicle_id"], "V007")

                bad_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/predict",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                for handler in list(SERVE_LOGGER.handlers):
                    handler.close()
                    SERVE_LOGGER.removeHandler(handler)


if __name__ == "__main__":
    unittest.main()
