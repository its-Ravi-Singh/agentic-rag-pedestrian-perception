import json
from pathlib import Path

import numpy as np


def scale(p, t):
    # temperature on probs, same thing as logits / t
    lp = np.log(np.clip(p, 1e-8, 1.0)) / t
    lp = lp - lp.max(axis=1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(axis=1, keepdims=True)


def nll(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-8, 1.0))))


def fit_temp(p, y):
    ok = y >= 0
    p, y = p[ok], y[ok]
    best_t = 1.0
    best = nll(p, y)
    # simple grid search, its only one number so no need for optimizer
    # went up to 5 before but some adapters hit the edge, so 10
    for t in np.arange(0.5, 10.01, 0.05):
        v = nll(scale(p, t), y)
        if v < best:
            best_t, best = float(t), v
    return round(best_t, 2)


def ece(p, y, bins=10):
    ok = y >= 0
    p, y = p[ok], y[ok]
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def save_temps(temps, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(temps, f, indent=2)


def load_temps(path):
    if not Path(path).exists():
        return {}
    with open(path) as f:
        return json.load(f)
