"""Figure 1 (dev CV cost vs ratio), Figure 2 (test paired differences),
LaTeX tables for dev CV (Table 1) and test (Table 2)."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RATIOS, OUT, FIG, TEX
from style import *

O = OUT
f = pd.concat([pd.read_csv(f"{O}/dev_folds_lr2.csv"), pd.read_csv(f"{O}/dev_folds_ridge20_ridge23_hgb20.csv")])
se = lambda s: s.std(ddof=1) / np.sqrt(len(s))
lab = {"lr2": "LR-2", "ridge20": "Ridge-20", "hgb20": "Boosting-20", "ridge23": "Ridge-23 (+demog.)"}

# ---------- Table 1: development nested CV ----------
rows = []
g0 = f[f.model == "lr2"]
rows.append(("Always no default", [(g0[f"none_{r}"].mean(), None) for r in RATIOS]))
rows.append(("Always default", [(g0[f"all_{r}"].mean(), None) for r in RATIOS]))
for rule, name in [("half", "LR-2, threshold 0.5"), ("formula", "LR-2, formula threshold"), ("cv", "LR-2, CV threshold")]:
    rows.append((name, [(g0[f"{rule}_{r}"].mean(), se(g0[f"{rule}_{r}"])) for r in RATIOS]))
for m in ["ridge20", "hgb20", "ridge23"]:
    g = f[f.model == m]
    rows.append((f"{lab[m]}, CV threshold", [(g[f"cv_{r}"].mean(), se(g[f"cv_{r}"])) for r in RATIOS]))
fmt = lambda m, s: f"{m:.3f}" if s is None else f"{m:.3f} $\\pm$ .{round(s*1000):03d}"
with open(f"{TEX}/table_dev.tex", "w") as t:
    for name, vals in rows:
        if name.startswith("LR-2, threshold"): t.write("\\midrule\n")
        if name.startswith("Ridge-20"): t.write("\\midrule\n")
        t.write(f"{name} & " + " & ".join(fmt(*v) for v in vals) + " \\\\\n")
summ = f.groupby("model").agg(auc=("auc", "mean"), auc_se=("auc", se), ap=("ap", "mean"), ap_se=("ap", se))
summ.to_csv(f"{O}/dev_auc.csv"); print(summ.round(3))
thr = f.groupby("model")[[f"tcv_{r}" for r in RATIOS]].agg(["mean", "min", "max"]).round(3)
thr.to_csv(f"{O}/dev_thresholds.csv"); print(thr)
print(f.groupby("model").hp.value_counts())

# ---------- Figure 1: cost vs ratio, all rungs ----------
fig, ax = plt.subplots(figsize=(5.5, 3.0))
x = np.array(RATIOS, float)
ax.plot(x, [g0[f"all_{r}"].mean() for r in RATIOS], color=C[0], ls="--", lw=1, label="Always default")
ax.plot(x, [g0[f"none_{r}"].mean() for r in RATIOS], color=C[0], ls=":", lw=1, label="Always no default")
series = [("lr2", "half", "LR-2, threshold 0.5", C[0], "s", -0.03), ("lr2", "cv", "LR-2, CV threshold", C[1], "o", -0.01),
          ("ridge20", "cv", "Ridge-20, CV threshold", C[2], "D", 0.01), ("hgb20", "cv", "Boosting-20, CV threshold", C[3], "^", 0.03)]
for m, rule, name, col, mk, off in series:
    g = f[f.model == m]
    ax.errorbar(x * (1 + off), [g[f"{rule}_{r}"].mean() for r in RATIOS], yerr=[se(g[f"{rule}_{r}"]) for r in RATIOS],
                color=col, marker=mk, ms=4, lw=1.3, capsize=2, label=name)
ax.set_xscale("log"); ax.set_xticks(RATIOS); ax.set_xticklabels(RATIOS); ax.minorticks_off()
ax.set(xlabel=r"Cost ratio $r = c_{FN}/c_{FP}$ (log scale)", ylabel="Expected cost per client", ylim=(0, 1.3))
tidy(ax); ax.legend(frameon=False, loc="upper left", ncol=2)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_cost_ratio.pdf", bbox_inches="tight"); fig.savefig(f"{FIG}/fig_cost_ratio.png", dpi=150, bbox_inches="tight")

# ---------- Test outputs (if scored) ----------
try:
    tc = pd.read_csv(f"{O}/test_costs.csv"); ts = pd.read_csv(f"{O}/test_steps.csv")
except FileNotFoundError:
    raise SystemExit("test not yet scored")
order = ["Always no default", "Always default", "LR-2, threshold 0.5", "LR-2, formula threshold", "LR-2, CV threshold",
         "Ridge-20, CV threshold", "Boosting-20, CV threshold", "Ridge-23 (+demog.), CV threshold"]
with open(f"{TEX}/table_test.tex", "w") as t:
    for k in order:
        if k in ("LR-2, threshold 0.5", "Ridge-20, CV threshold"): t.write("\\midrule\n")
        cells = []
        for r in RATIOS:
            q = tc[(tc.r == r) & (tc.rule == k)].iloc[0]
            cells.append(f"{q.cost:.3f} [{q.lo:.3f}, {q.hi:.3f}]")
        t.write(k.replace("(+demog.)", "(+demog.)") + " & " + " & ".join(cells) + " \\\\\n")
pfmt = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
with open(f"{TEX}/table_steps.tex", "w") as t:
    for r in RATIOS:
        t.write(f"\\midrule\n\\multicolumn{{5}}{{l}}{{\\emph{{r = {r}}}}} \\\\\n")
        for _, q in ts[ts.r == r].iterrows():
            t.write(f"{q.step} & {q['diff']:+.3f} & [{q.lo:+.3f}, {q.hi:+.3f}] & {100*q.rel:+.1f}\\% & {pfmt(q.p)} \\\\\n")

# Figure 2: forest plot of paired test differences at r = 5
s5 = ts[ts.r == 5].iloc[::-1]
fig, ax = plt.subplots(figsize=(5.5, 2.4))
yy = np.arange(len(s5))
ax.axvline(0, color=INK2, lw=0.8)
ax.errorbar(s5["diff"], yy, xerr=[s5["diff"] - s5.lo, s5.hi - s5["diff"]], fmt="o", color=C[1], ms=4, capsize=2, lw=1.2)
ax.set_yticks(yy); ax.set_yticklabels(s5.step)
ax.set_xlabel(r"Paired change in test cost per client at $r=5$ (negative = better)")
tidy(ax); fig.tight_layout(); fig.savefig(f"{FIG}/fig_test_steps.pdf", bbox_inches="tight"); fig.savefig(f"{FIG}/fig_test_steps.png", dpi=150, bbox_inches="tight")
print("test tables + figure written")
