# Code

Python 3, scikit-learn ≥ 1.8, pandas, matplotlib, joblib.

## Data

Download `UCI_Credit_Card.csv` and put it in a `data/` folder at the top of the repository (`data/UCI_Credit_Card.csv`). This is the CSV version of the UCI Default of Credit Card Clients dataset (https://doi.org/10.24432/C55S3H) distributed on Kaggle; the loader expects its column names (for example `default.payment.next.month`) and its original row order. The UCI download is an .xls file with different headers, so it needs converting first.

## Output folders

All paths are relative to the repository, so the scripts run from any folder:

- `results/`: CV folds, frozen choices (`frozen.json`), test results
- `figures/`: figures (PDF and PNG)
- `latex/`: LaTeX table rows

## Running

```
python code/dev_cv.py lr2                       # baseline nested CV (~5 s)
python code/dev_cv.py ridge20 ridge23 hgb20     # expanded rungs (~15 min on 2 cores)
python code/calibration.py                      # reliability diagram (dev predictions only)
python code/freeze_and_test.py                  # 1st run: freeze choices -> results/frozen.json
python code/freeze_and_test.py                  # 2nd run: score test ONCE (refuses to rerun)
python code/figures_tables.py                   # figures + LaTeX table rows
```

`results/frozen.json` from our run is included, so the first `freeze_and_test.py` call goes straight to scoring the test set with our frozen choices. Delete it to redo the freeze step from scratch.

## Files

- `common.py`: loading, recoding, the repayment-status indicators (six PAY status columns only), feature sets, models, cost, threshold search, inner CV, folder paths.
- `dev_cv.py`: nested 10×10 CV on the 24,000-client development set.
- `calibration.py`: reliability analysis and isotonic diagnostic for LR-2.
- `freeze_and_test.py`: freezes all choices, then scores the 6,000 test clients once with paired bootstrap and permutation tests.
- `figures_tables.py`: Figures 1 and 2 and the LaTeX tables.
- Split: stratified 80/20, seed 42. Outer and inner CV: stratified 10-fold, shuffled, seed 42.
