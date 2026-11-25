import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from apr.data.cache import ALL


def score(res):
    # accuracy and macro f1 for every attribute, skipping rows with no label
    out = {}
    for n in ALL:
        y, p = res["ys"][n], res["preds"][n]
        ok = y >= 0
        if ok.sum() == 0:
            out[n + "_acc"], out[n + "_f1"] = np.nan, np.nan
            continue
        out[n + "_acc"] = accuracy_score(y[ok], p[ok])
        out[n + "_f1"] = f1_score(y[ok], p[ok], average="macro", zero_division=0)
    out["mean_acc"] = float(np.nanmean([out[n + "_acc"] for n in ALL]))
    out["adapters"] = res["adapters_per_frame"]
    out["ms"] = res["ms_per_frame"]
    out["esc_rate"] = res["esc_rate"]
    return out
