# Final experiment results

Everything below was produced by the scripts in `code/`. The test set (6,000 clients) was scored **once**, after every choice was frozen on the development set (`results/frozen.json`).

Cost per client uses c_FP = 1 and c_FN = r. The main ratio is r = 5. Lower is better.

## Models (the ladder)
- **LR-2**: unpenalized logistic regression on log credit limit + PAY_0 (ordinal). This is the baseline.
- **Ridge-20**: L2 logistic regression on the 20 original inputs other than sex, marital status and age:
  - log LIMIT_BAL
  - EDUCATION (one-hot)
  - PAY_0, PAY_2–PAY_6 (ordinal), plus indicators for codes −2/−1/0 on **those six columns only** (an earlier version also created them for the PAY_AMT columns by mistake)
  - BILL_AMT1–6 and PAY_AMT1–6 (standardized)
  - C chosen from 10^-4 … 10^4 (9 values).
- **Boosting-20**: HistGradientBoosting on the same inputs; learning rate {0.03, 0.1, 0.2} × max leaves {7, 15, 31}; 100 iterations.
- **Ridge-23**: Ridge-20 + SEX, MARRIAGE (one-hot), AGE. This is the demographic sensitivity check.

Hyperparameters are chosen by inner 10-fold CV log loss. Thresholds are chosen from the inner out-of-fold probabilities on the grid 0.005…0.995.

## Table 1 — Development set, nested 10×10 CV (mean ± fold SE)
| Rule | r=1 | r=3 | r=5 | r=10 |
|---|---|---|---|---|
| Always no default | 0.221 | 0.664 | 1.106 | 2.212 |
| Always default | 0.779 | 0.779 | 0.779 | 0.779 |
| LR-2, threshold 0.5 | 0.193 ± .001 | 0.539 ± .004 | 0.885 ± .006 | 1.750 ± .013 |
| LR-2, formula threshold | 0.193 ± .001 | 0.439 ± .004 | 0.688 ± .007 | 0.836 ± .008 |
| LR-2, CV threshold | 0.183 ± .001 | 0.432 ± .004 | 0.623 ± .006 | 0.779 ± .000 |
| Ridge-20, CV threshold | 0.180 ± .002 | 0.411 ± .003 | 0.576 ± .005 | 0.722 ± .009 |
| Boosting-20, CV threshold | 0.177 ± .001 | 0.399 ± .005 | 0.551 ± .008 | 0.701 ± .009 |
| Ridge-23, CV threshold | 0.180 ± .002 | 0.411 ± .004 | 0.570 ± .006 | 0.718 ± .007 |

Dev AUC / AP:
- LR-2: 0.719 / 0.495
- Ridge-20: 0.771 / 0.538
- Boosting-20: 0.783 / 0.561
- Ridge-23: 0.771 / 0.538

Formula vs CV thresholds:
- **LR-2**: the formula threshold is clearly worse (0.688 vs 0.623 at r=5).
- **Ridge-20 and Boosting-20**: the formula and CV thresholds are essentially equal (Ridge 0.574 vs 0.576; Boosting 0.550 vs 0.551). The bigger models are well calibrated enough that 1/(1+r) works.

CV threshold stability at r=5 (range across the 10 outer folds):
- LR-2: 0.22–0.235
- Ridge-20: 0.135–0.165
- Boosting-20: 0.165–0.195

## Test set (6,000 clients, scored once), cost with 95% bootstrap CI
| Rule | r=1 | r=3 | r=5 | r=10 |
|---|---|---|---|---|
| Always no default | 0.221 | 0.664 | 1.106 | 2.212 |
| Always default | 0.779 | 0.779 | 0.779 | 0.779 |
| LR-2, threshold 0.5 | 0.193 | 0.534 | 0.874 [0.827, 0.922] | 1.726 |
| LR-2, formula threshold | 0.193 | 0.454 | 0.714 [0.685, 0.744] | 0.874 |
| LR-2, CV threshold | 0.186 | 0.449 | 0.649 [0.614, 0.684] | 0.779 |
| Ridge-20, CV threshold | 0.182 | 0.429 | 0.594 [0.565, 0.622] | 0.716 |
| Boosting-20, CV threshold | 0.181 | 0.404 | 0.562 [0.531, 0.593] | 0.699 |
| Ridge-23, CV threshold | 0.183 | 0.426 | 0.598 [0.568, 0.628] | 0.725 |

All intervals are in `results/test_costs.csv` and the ready-made LaTeX table is `latex/table_test.tex`.

Test AUC / AP:
- LR-2: 0.698 / 0.478
- Ridge-20: 0.759 / 0.526
- Boosting-20: 0.778 / 0.553
- Ridge-23: 0.759 / 0.531

## Paired ladder steps on the test set, r = 5
Paired bootstrap over test clients (B = 5000; the same resampled clients for both rules). p-values come from a paired sign-flip permutation test (10,000 permutations; smallest possible p ≈ 0.0001).

| Step | Δ cost | 95% CI | Relative | p |
|---|---|---|---|---|
| Threshold: LR-2 CV vs LR-2 at 0.5 | −0.225 | [−0.265, −0.187] | −25.8% | <0.001 |
| Threshold: LR-2 CV vs better trivial rule (always default) | −0.130 | [−0.171, −0.089] | −16.7% | <0.001 |
| Features: Ridge-20 vs LR-2 (both CV) | −0.055 | [−0.085, −0.026] | −8.5% | <0.001 |
| Flexibility: Boosting-20 vs Ridge-20 | −0.032 | [−0.055, −0.009] | −5.4% | 0.006 |
| Whole ladder: Boosting-20 vs LR-2 at 0.5 | −0.313 | [−0.357, −0.270] | −35.8% | <0.001 |
| Demographics: Ridge-23 vs Ridge-20 | +0.004 | [−0.011, +0.020] | +0.7% | 0.61 |

Results for all four ratios are in `results/test_steps.csv` and `latex/table_steps.tex`.

Patterns at the other ratios:
- **r = 1**: every step is small. Only the threshold steps are significant.
- **r = 3**: every step except demographics is significant.
- **r = 10**: the LR-2 CV threshold is 0.005, so it flags everyone and is *identical* to always predicting default (Δ = 0, p = 1). Features still help (−0.063, p < 0.001). Boosting vs ridge is not significant (−0.017, CI [−0.049, +0.013], p = 0.28).

## Calibration — Figure 3
Computed from development out-of-fold probabilities only (no test data).
- LR-2 ECE ≈ 0.064 (12 quantile bins).
- **The formula/CV gap is mostly miscalibration**, caused by treating PAY_0 as ordinal:
  - PAY_0 = 0 (11,781 dev clients, about half) is predicted 0.200 but observed 0.128.
  - Codes −2 and −1 are under-predicted: 0.049 vs 0.127, and 0.101 vs 0.166.
  - Code 2 is under-predicted: 0.518 vs 0.694.
  - The model forces one monotone slope through codes whose risk is not monotone (−1 is riskier than 0).
- The 5,595 dev clients between t_formula = 0.167 and t_CV ≈ 0.224 have mean predicted risk 0.19 but an observed default rate of 0.118. That is below 1/6, so flagging them (as the formula threshold does) raises cost at r = 5.
- Check: cross-fitted isotonic recalibration, then the formula threshold, gives a dev cost of 0.625 at r = 5, close to the CV threshold (0.623) and well below the raw formula (0.688). This is an in-sample diagnostic: the recalibration is fitted and scored on the same development predictions.

## Summary
- At r = 5, changing only the threshold of LR-2 cuts test cost from 0.874 to 0.649 (−26%). Against the better trivial rule, *always predict default* (0.779), the gain is −17%.
- At r = 10, thresholded LR-2 adds nothing over always predicting default.
- Adding the other 18 inputs except sex, marital status and age (ridge) cuts a further 0.055 (−8.5%). Switching to boosting cuts another 0.032 (−5.4%). Both are significant at r = 5.
- Thresholding is the biggest single step. Features and flexibility together save a further 0.087.
- Demographics add nothing (Δ = +0.004, p = 0.61).

## Figures (PDF for LaTeX, PNG for preview)
- `figures/fig_cost_ratio.pdf`: Figure 1, dev cost vs r for all rungs, fold-SE error bars.
- `figures/fig_reliability.pdf`: Figure 3, LR-2 reliability (a) quantile bins, (b) by PAY_0 code, 95% binomial bars.
- `figures/fig_test_steps.pdf`: Figure 2, forest plot of the paired test differences at r = 5.

## Limitations
- The meanings of PAY codes −2/−1/0 are undocumented, and calibration shows they matter.
- Cost ratios are assumed, not measured. Results change at r = 10.
- There is one 2005 Taiwanese portfolio and one test split; transfer to current lending is unknown.
- Fold SEs on dev are descriptive, because the folds share training data.
- Ridge's selected C varied across outer folds (log loss is flat in C). Boosting used a small grid with a fixed 100 iterations.
- Leaving demographics out does not make the model fair, because proxies remain. The demographic comparison is about predictive value only.

## Reproduce
See `code/README.md`.
