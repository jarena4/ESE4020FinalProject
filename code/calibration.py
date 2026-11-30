"""Reliability diagram for the two-input LR, from development outer-fold
out-of-fold probabilities (no test data)."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold
from common import *
from style import *

d = load(); dev, _ = split(d); D = d.iloc[dev].reset_index(drop=True)
y = D.y.values
p = np.load(f"{OUT}/dev_oof_lr2.npy")
folds = pd.read_csv(f"{OUT}/dev_folds_lr2.csv")
t_cv = folds["tcv_5"].mean(); t_f = 1 / 6

# Quantile-binned reliability with normal-approximation binomial SE
q = pd.qcut(p, 12, duplicates="drop")
g = pd.DataFrame(dict(p=p, y=y, b=q)).groupby("b", observed=True).agg(mp=("p", "mean"), oy=("y", "mean"), n=("y", "size"))
g["se"] = np.sqrt(g.oy * (1 - g.oy) / g.n)
ece = (g.n * (g.mp - g.oy).abs()).sum() / g.n.sum()

# By PAY_0 level (the ordinal coding is the suspected cause)
h = pd.DataFrame(dict(p=p, y=y, pay=D.PAY_0)).groupby("pay").agg(mp=("p", "mean"), oy=("y", "mean"), n=("y", "size"))
h["se"] = np.sqrt(h.oy * (1 - h.oy) / h.n)

# Clients between the two thresholds: is the formula flagging people whose
# observed default rate is below 1/6?
band = (p >= t_f) & (p < t_cv)
band_stats = dict(n=int(band.sum()), mean_pred=float(p[band].mean()), obs_rate=float(y[band].mean()))

# Diagnostic: cross-fitted isotonic recalibration, then the formula threshold
pc = np.zeros_like(p)
for tr, te in StratifiedKFold(10, shuffle=True, random_state=SEED).split(p, y):
    iso = IsotonicRegression(out_of_bounds="clip").fit(p[tr], y[tr])
    pc[te] = iso.predict(p[te])
recal = {r: dict(raw_formula=cost(y, (p >= 1/(1+r)).astype(int), r),
                 recal_formula=cost(y, (pc >= 1/(1+r)).astype(int), r),
                 raw_best=min(cost(y, (p >= t).astype(int), r) for t in GRID)) for r in RATIOS}

out = dict(ece=float(ece), t_cv5=float(t_cv), band=band_stats, recal=recal,
           pay0=h.reset_index().to_dict("records"), bins=g.reset_index(drop=True).to_dict("records"))
json.dump(out, open(f"{OUT}/calibration.json", "w"), indent=1, default=float)
print(json.dumps({k: out[k] for k in ["ece", "t_cv5", "band", "recal"]}, indent=1, default=float))
print(h)

fig, ax = plt.subplots(1, 2, figsize=(6.75, 2.9))
a = ax[0]
a.plot([0, 1], [0, 1], color=GRIDC, lw=1, zorder=0)
a.errorbar(g.mp, g.oy, yerr=1.96 * g.se, fmt="o", ms=4, color=C[1], ecolor=C[1], elinewidth=1, capsize=0)
a.axvline(t_f, color=INK2, ls=":", lw=1); a.axvline(t_cv, color=INK2, ls="--", lw=1)
a.text(t_f - 0.01, 0.72, r"$t_{\mathrm{formula}}$", ha="right", fontsize=7, color=INK2)
a.text(t_cv + 0.01, 0.72, r"$t_{\mathrm{CV}}$", ha="left", fontsize=7, color=INK2)
a.set(xlim=(0, 0.8), ylim=(0, 0.8), xlabel="Mean predicted probability (bin)", ylabel="Observed default rate",
      title="(a) Quantile bins, 12 groups")
b = ax[1]
b.plot([0, 1], [0, 1], color=GRIDC, lw=1, zorder=0)
s = 6 + 60 * np.sqrt(h.n / h.n.max())
b.errorbar(h.mp, h.oy, yerr=1.96 * h.se, fmt="none", ecolor=C[1], elinewidth=1)
b.scatter(h.mp, h.oy, s=s, color=C[1], zorder=3)
for pay, row in h.iterrows():
    if row.n >= 50:
        b.annotate(f"{pay:d}", (row.mp, row.oy), xytext=(4, -3), textcoords="offset points", fontsize=6.5, color=INK2)
b.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability", ylabel="Observed default rate",
      title="(b) By PAY_0 code (labels; n ≥ 50)")
for x in ax: tidy(x)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_reliability.pdf"); fig.savefig(f"{FIG}/fig_reliability.png", dpi=150)
