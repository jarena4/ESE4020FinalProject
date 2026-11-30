"""Shared data loading, feature sets, models and cost utilities."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
DATA = os.path.join(ROOT, "data", "UCI_Credit_Card.csv")
OUT = os.path.join(ROOT, "results")   # CV folds, frozen choices, test results
FIG = os.path.join(ROOT, "figures")   # figures (PDF + PNG)
TEX = os.path.join(ROOT, "latex")     # LaTeX table rows
for _d in (OUT, FIG, TEX):
    os.makedirs(_d, exist_ok=True)
RATIOS = [1, 3, 5, 10]
GRID = np.round(np.arange(0.005, 0.9951, 0.005), 3)
SEED = 42
PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT = [f"PAY_AMT{i}" for i in range(1, 7)]


def load():
    d = pd.read_csv(DATA)
    d = d.rename(columns={"default.payment.next.month": "y"})
    d.loc[d.EDUCATION.isin([0, 5, 6]), "EDUCATION"] = 4
    d.loc[d.MARRIAGE == 0, "MARRIAGE"] = 3
    d["LOG_LIMIT"] = np.log(d.LIMIT_BAL)
    # Repayment-status indicators for the six status columns only. An earlier
    # version matched the 'PAY_' prefix, which also caught the PAY_AMT columns.
    for c in PAY_STATUS:
        for k, name in [(-2, "m2"), (-1, "m1"), (0, "z")]:
            d[f"{c}_is_{name}"] = (d[c] == k).astype(int)
    return d


def split(d):
    idx = np.arange(len(d))
    dev, test = train_test_split(idx, test_size=0.2, stratify=d.y, random_state=SEED)
    return dev, test


IND = [f"{c}_is_{n}" for c in PAY_STATUS for n in ["m2", "m1", "z"]]
NUM20 = ["LOG_LIMIT"] + PAY_STATUS + BILL + PAYAMT  # + EDUCATION (categorical) = 20 originals
FEATS = {
    "lr2": dict(num=["LOG_LIMIT", "PAY_0"], cat=[], ind=[]),
    "ridge20": dict(num=NUM20, cat=["EDUCATION"], ind=IND),
    "ridge23": dict(num=NUM20 + ["AGE"], cat=["EDUCATION", "SEX", "MARRIAGE"], ind=IND),
    "hgb20": dict(num=NUM20, cat=["EDUCATION"], ind=IND),
}


def columns(name):
    f = FEATS[name]
    return f["num"] + f["cat"] + f["ind"]


def make(name, hp=None):
    f = FEATS[name]
    tr = [("num", StandardScaler(), f["num"])]
    if f["cat"]:
        tr.append(("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), f["cat"]))
    if f["ind"]:
        tr.append(("ind", "passthrough", f["ind"]))
    pre = ColumnTransformer(tr)
    if name == "lr2":
        clf = LogisticRegression(C=np.inf, max_iter=5000)
    elif name.startswith("ridge"):
        clf = LogisticRegression(C=hp, max_iter=5000)
    else:
        lr, leaves = hp
        clf = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves,
                                             max_iter=100, early_stopping=False,
                                             random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


HP = {
    "lr2": [None],
    "ridge20": list(np.logspace(-4, 4, 9)),
    "ridge23": list(np.logspace(-4, 4, 9)),
    "hgb20": [(lr, l) for lr in [0.03, 0.1, 0.2] for l in [7, 15, 31]],
}


def cost(y, pred, r):
    """Cost per client with c_FP = 1, c_FN = r."""
    return (r * ((y == 1) & (pred == 0)).sum() + ((y == 0) & (pred == 1)).sum()) / len(y)


def per_client_cost(y, pred, r):
    return r * ((y == 1) & (pred == 0)) + ((y == 0) & (pred == 1))


def best_threshold(y, p, r):
    costs = [cost(y, (p >= t).astype(int), r) for t in GRID]
    return GRID[int(np.argmin(costs))]


def tune_and_oof(name, X, y, seed=SEED):
    """Inner 10-fold CV: pick hyperparameters by log loss, return the chosen
    hp and the inner out-of-fold probabilities for that hp."""
    skf = StratifiedKFold(10, shuffle=True, random_state=seed)
    folds = list(skf.split(X, y))
    best = None
    for hp in HP[name]:
        oof = np.zeros(len(y))
        for tr, va in folds:
            m = make(name, hp).fit(X.iloc[tr], y[tr])
            oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        ll = log_loss(y, oof)
        if best is None or ll < best[0]:
            best = (ll, hp, oof)
    return best[1], best[2]
