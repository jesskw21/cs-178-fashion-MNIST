"""
shared evaluation helpers for the tuning notebooks (03_*).

use these instead of writing your own scoring code, so every person's
results table has the same columns. that makes it easy to combine
everything into one table for the report.

the main metric for picking hyperparameters is validation accuracy.
the classes are perfectly balanced (6,000 each), so accuracy is a fair
summary here. macro f1 is also reported and will be almost identical.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

from src.prep import SEED

# best settings from each notebook get saved here as json, so the final
# test-set notebook can rebuild every model without re-running the tuning
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def score(model, X, y, prefix):
    """accuracy and macro f1 for one dataset, keys start with prefix (train or val)."""
    p = model.predict(X)
    return {f"{prefix}_acc": accuracy_score(y, p),
            f"{prefix}_macroF1": f1_score(y, p, average="macro")}


def evaluate(model, d, **params):
    """
    fit on train, score on train and validation. never scores the test set.
    any keyword arguments (like C=0.1) are copied into the output row so the
    results table shows which setting produced which score.
    """
    t = time.time()
    model.fit(d["X_train"], d["y_train"])
    row = {k: ("none" if v is None else v) for k, v in params.items()}
    row.update(score(model, d["X_train"], d["y_train"], "train"))
    row.update(score(model, d["X_val"], d["y_val"], "val"))
    row["sec"] = round(time.time() - t, 2)
    return row


def grid_search(make_model, grid, d, verbose=True):
    """
    tries every combination in grid (a list of dicts) and returns a dataframe
    sorted from best to worst validation accuracy. make_model(**params) must
    return a fresh, unfitted model for one combination.
    note: None values show up as the text "none" in the table so they plot correctly.
    """
    rows = []
    for i, params in enumerate(grid):
        rows.append(evaluate(make_model(**params), d, **params))
        if verbose:
            print(f"{i + 1}/{len(grid)} {params} -> val acc {rows[-1]['val_acc']:.4f}")
    return pd.DataFrame(rows).sort_values("val_acc", ascending=False).reset_index(drop=True)


def learning_curve(model, d, fractions=(0.05, 0.1, 0.25, 0.5, 0.75, 1.0)):
    """
    trains on growing random subsets of the training set and scores on the
    full validation set. if validation keeps rising at 100%, more data would
    still help. if train and val stay far apart, the model is overfitting.
    """
    rng = np.random.default_rng(SEED)
    n = len(d["y_train"])
    rows = []
    for f in fractions:
        idx = rng.choice(n, size=int(f * n), replace=False)
        m = clone(model).fit(d["X_train"][idx], d["y_train"][idx])
        row = {"fraction": f, "n_train": len(idx)}
        row.update(score(m, d["X_train"][idx], d["y_train"][idx], "train"))
        row.update(score(m, d["X_val"], d["y_val"], "val"))
        rows.append(row)
    return pd.DataFrame(rows)


def save_best(name, params, val_row):
    """saves the chosen hyperparameters and their scores to results/<name>.json."""
    RESULTS_DIR.mkdir(exist_ok=True)
    out = {"model": name, "params": params,
           "scores": {k: float(v) for k, v in val_row.items() if k.startswith(("val_", "train_"))}}
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print("saved", path)
