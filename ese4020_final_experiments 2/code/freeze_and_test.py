"""Step 1 (freeze): refit every rung on the full development set; choose
hyperparameters by 10-fold CV log loss and thresholds from development
out-of-fold probabilities. Write frozen.json.
Step 2 (test, run once): score the 6,000 untouched test clients, paired
bootstrap (B=5000) and paired sign-flip permutation (10,000) per ladder step."""
import json, os, sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from common import *

d = load(); dev, test = split(d)
assert np.array_equal(test, np.load(f"{OUT}/test_idx.npy"))
D, T = d.iloc[dev].reset_index(drop=True), d.iloc[test].reset_index(drop=True)
yd, yt = D.y.values, T.y.values
FROZEN = f"{OUT}/frozen.json"

if not os.path.exists(FROZEN):
    frozen = {}
    for n in ["lr2", "ridge20", "ridge23", "hgb20"]:
        hp, oof = tune_and_oof(n, D[columns(n)], yd)
        frozen[n] = dict(hp=hp if not isinstance(hp, (np.floating, float)) else float(hp),
                         t_cv={r: float(best_threshold(yd, oof, r)) for r in RATIOS})
    # better trivial rule, chosen on development data
    frozen["trivial"] = {r: ("all" if cost(yd, np.ones_like(yd), r) < cost(yd, np.zeros_like(yd), r) else "none") for r in RATIOS}
    json.dump(frozen, open(FROZEN, "w"), indent=1)
    print("frozen:", json.dumps(frozen)); sys.exit(0)

frozen = json.load(open(FROZEN))
assert not os.path.exists(f"{OUT}/test_preds.npz"), "test set already scored"
P = {}
for n in ["lr2", "ridge20", "ridge23", "hgb20"]:
    hp = frozen[n]["hp"]; hp = tuple(hp) if isinstance(hp, list) else hp
    m = make(n, hp).fit(D[columns(n)], yd)
    P[n] = m.predict_proba(T[columns(n)])[:, 1]
np.savez(f"{OUT}/test_preds.npz", y=yt, **P)

rng = np.random.default_rng(SEED)
B, NPERM = 5000, 10000
boot = rng.integers(0, len(yt), (B, len(yt)))
flips = rng.choice([-1, 1], (NPERM, len(yt)))


def rule_costs(r):
    rs = str(r)
    c = {"Always no default": per_client_cost(yt, np.zeros_like(yt), r),
         "Always default": per_client_cost(yt, np.ones_like(yt), r)}
    c["Better trivial rule"] = c["Always default" if frozen["trivial"][rs] == "all" else "Always no default"]
    c["LR-2, threshold 0.5"] = per_client_cost(yt, (P["lr2"] >= 0.5).astype(int), r)
    c["LR-2, formula threshold"] = per_client_cost(yt, (P["lr2"] >= 1/(1+r)).astype(int), r)
    for n, lab in [("lr2", "LR-2"), ("ridge20", "Ridge-20"), ("hgb20", "Boosting-20"), ("ridge23", "Ridge-23 (+demog.)")]:
        c[f"{lab}, CV threshold"] = per_client_cost(yt, (P[n] >= frozen[n]["t_cv"][rs]).astype(int), r)
    return c


STEPS = [("Threshold: LR-2 CV vs LR-2 at 0.5", "LR-2, CV threshold", "LR-2, threshold 0.5"),
         ("Threshold: LR-2 CV vs better trivial rule", "LR-2, CV threshold", "Better trivial rule"),
         ("Features: Ridge-20 vs LR-2 (both CV)", "Ridge-20, CV threshold", "LR-2, CV threshold"),
         ("Flexibility: Boosting-20 vs Ridge-20", "Boosting-20, CV threshold", "Ridge-20, CV threshold"),
         ("Whole ladder: Boosting-20 vs LR-2 at 0.5", "Boosting-20, CV threshold", "LR-2, threshold 0.5"),
         ("Demographics: Ridge-23 vs Ridge-20", "Ridge-23 (+demog.), CV threshold", "Ridge-20, CV threshold")]

rows, steps = [], []
for r in RATIOS:
    c = rule_costs(r)
    for k, v in c.items():
        bm = v[boot].mean(1)
        rows.append(dict(r=r, rule=k, cost=v.mean(), lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5)))
    for name, a, b in STEPS:
        dlt = c[a] - c[b]
        bm = dlt[boot].mean(1)
        obs = dlt.mean()
        perm = (flips * dlt).mean(1)
        pval = (1 + (np.abs(perm) >= abs(obs) - 1e-12).sum()) / (NPERM + 1)
        steps.append(dict(r=r, step=name, diff=obs, lo=np.percentile(bm, 2.5), hi=np.percentile(bm, 97.5), p=pval,
                          rel=obs / c[b].mean()))
auc = {n: dict(auc=roc_auc_score(yt, p), ap=average_precision_score(yt, p)) for n, p in P.items()}
pd.DataFrame(rows).to_csv(f"{OUT}/test_costs.csv", index=False)
pd.DataFrame(steps).to_csv(f"{OUT}/test_steps.csv", index=False)
json.dump(auc, open(f"{OUT}/test_auc.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(3).to_string()); print(pd.DataFrame(steps).round(4).to_string()); print(auc)
