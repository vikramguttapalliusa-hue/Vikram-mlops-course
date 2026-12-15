## CI Runs (Red & Green)

- **Red run:** [CI #8 on commit 6d3b20f](https://github.com/vikramguttapalliusa-hue/Vikram-mlops-course/actions/runs/49453123820) - Failed during dependency installation because `contourpy==1.4.0` requires Python `>=3.12` while CI was set to Python `3.11`.

- **Green run:** [CI #9 on commit 5b26426](https://github.com/vikramguttapalliusa-hue/Vikram-mlops-course/actions/runs/49453648319) - Passed after updating `.github/workflows/ci.yml` to Python `3.13` and running `python -m unittest discover -s project/tests -p "test_*.py" -v`.

