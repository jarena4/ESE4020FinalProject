"""Nested CV on the 24,000-client development set. Never touches test rows."""
import sys, json, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from common import *

d = load()
dev, test = split(d)
np.save(f"{OUT}/test_idx.npy", test)
D = d.iloc[dev].reset_index(drop=True)
y = D.y.values
models = sys.argv[1:] or ["lr2", "ridge20", "ridge23", "hgb20"]
outer = list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(D, y))


def run_fold(name, k, tr, te):
    X = D[columns(name)]
    hp, oof = tune_and_oof(name, X.iloc[tr], y[tr])
    m = make(name, hp).fit(X.iloc[tr], y[tr])
    p = m.predict_proba(X.iloc[te])[:, 1]
    rec = dict(model=name, fold=k, hp=str(hp), auc=roc_auc_score(y[te], p),
               ap=average_precision_score(y[te], p))
    for r in RATIOS:
        tcv = best_threshold(y[tr], oof, r)
        rec[f"tcv_{r}"] = tcv
        rec[f"cv_{r}"] = cost(y[te], (p >= tcv).astype(int), r)
        rec[f"half_{r}"] = cost(y[te], (p >= 0.5).astype(int), r)
        rec[f"formula_{r}"] = cost(y[te], (p >= 1 / (1 + r)).astype(int), r)
        rec[f"none_{r}"] = cost(y[te], np.zeros(len(te), int), r)
        rec[f"all_{r}"] = cost(y[te], np.ones(len(te), int), r)
    return rec, (name, te, p)


jobs = [(n, k, tr, te) for n in models for k, (tr, te) in enumerate(outer)]
res = Parallel(n_jobs=-1, verbose=0)(delayed(run_fold)(*j) for j in jobs)
recs = pd.DataFrame([r for r, _ in res])
recs.to_csv(f"{OUT}/dev_folds_{'_'.join(models)}.csv", index=False)
oof = {}
for _, (n, te, p) in res:
    oof.setdefault(n, np.zeros(len(y)))[te] = p
for n, p in oof.items():
    np.save(f"{OUT}/dev_oof_{n}.npy", p)
np.save(f"{OUT}/dev_y.npy", y)

se = lambda s: s.std(ddof=1) / np.sqrt(len(s))
for n, g in recs.groupby("model"):
    print(f"== {n}  AUC {g.auc.mean():.3f}±{se(g.auc):.3f}  AP {g.ap.mean():.3f}±{se(g.ap):.3f}  hp {g.hp.value_counts().to_dict()}")
    for rule in ["none", "all", "half", "formula", "cv"]:
        print(f"  {rule:8s}", "  ".join(f"r={r}: {g[f'{rule}_{r}'].mean():.3f}±{se(g[f'{rule}_{r}']):.3f}" for r in RATIOS))
    print("  tcv     ", "  ".join(f"r={r}: {g[f'tcv_{r}'].mean():.3f} [{g[f'tcv_{r}'].min():.3f},{g[f'tcv_{r}'].max():.3f}]" for r in RATIOS))
