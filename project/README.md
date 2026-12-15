## CI Runs (Red & Green)

- **Red run:** [CI #8 on commit 6d3b20f](https://github.com/vikramguttapalliusa-hue/Vikram-mlops-course/actions/runs/49453123820) - Failed during dependency installation because `contourpy==1.4.0` requires Python `>=3.12` while CI was set to Python `3.11`.

- **Green run:** [CI #9 on commit 5b26426](https://github.com/vikramguttapalliusa-hue/Vikram-mlops-course/actions/runs/49453648319) - Passed after updating `.github/workflows/ci.yml` to Python `3.13` and running `python -m unittest discover -s project/tests -p "test_*.py" -v`.

# Fleet 14-Day Unplanned Repair Prediction - MLOps Pipeline

End-to-end MLOps pipeline predicting whether a delivery vehicle (~200-vehicle fleet) will require an unplanned repair within 14 days, covering ingestion, validation, data versioning/rollback, preprocessing, model evaluation and promotion gating, HTTP serving, drift monitoring, gated retraining, unit/integration tests, and GitHub Actions CI.

## CI Runs (Red & Green)
- **Red run:** [CI #8 on commit 6d3b20f](https://github.com/vikramguttapalliusa-hue/Vikram-mlops-course/actions/runs/49453123820) - Failed during dependency installation because `contourpy==1.4.0` requires Python `>=3.12` while CI was set to Python `3.11`.
- **Green run:** [CI #9 on commit 5b26426](https://github.com/vikramguttapalliusa-hue/Vikram-mlops-course/actions/runs/49453648319) - Passed after updating `.github/workflows/ci.yml` to Python `3.13` and running `python -m unittest discover -s project/tests -p "test_*.py" -v`.

## Run From Scratch (Fresh Clone)
1. Clone the repository and check out the `final-project` branch (or `final` tag):
   ```bash
   git clone [https://github.com/vikramguttapalliusa-hue/Vikram-mlops-course.git](https://github.com/vikramguttapalliusa-hue/Vikram-mlops-course.git)
   cd Vikram-mlops-course
   git checkout final-project
