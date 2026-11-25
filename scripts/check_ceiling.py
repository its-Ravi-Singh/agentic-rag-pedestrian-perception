import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from apr.data.cache import ALL, PB, SC, adapter_info
from apr.data.jaad import load_annotations

info = adapter_info()


def ids(n, col):
    l2i = info[n]["label2id"]
    return np.array([l2i.get(v, -1) if isinstance(v, str) else -1 for v in col])


def load(cache, split):
    pm = pd.read_csv(cache / f"jaad_{split}_ped_meta.csv", dtype={"video_id": str, "track_id": str})
    sm = pd.read_csv(cache / f"jaad_{split}_scene_meta.csv", dtype={"video_id": str})
    pm["video_id"] = pm.video_id.str.zfill(4)
    sm["video_id"] = sm.video_id.str.zfill(4)
    return pm, dict(np.load(cache / f"jaad_{split}_ped.npz")), sm, dict(np.load(cache / f"jaad_{split}_scene.npz"))


def road_fixed(sm, ann):
    # frame label = majority of real pedestrians, ped and people are always narrow
    real = ann[ann.label == "pedestrian"]
    wide = real.groupby(["video_id", "frame_id"]).road_presence.agg(lambda s: (s == "wide_road").mean())
    out = []
    for v, fr in zip(sm.video_id, sm.frame_id):
        k = (v, int(fr))
        if k not in wide.index:
            out.append(-1)
        else:
            out.append(info["road_presence"]["label2id"]["wide_road" if wide[k] >= 0.5 else "narrow_road"])
    return np.array(out)


def labels(split_data, n, ann):
    pm, pa, sm, sa = split_data
    if n in PB:
        y = ids(n, pm[n])
        if n != "occlusion":
            y[pm.label.values != "pedestrian"] = -1
        return y
    if n == "road_presence":
        return road_fixed(sm, ann)
    return ids(n, sm[n])


def feats(split_data, n):
    pm, pa, sm, sa = split_data
    if n in PB:
        return pa["cls"].astype(np.float32), pa["p_" + n], list(zip(pm.video_id, pm.track_id)), pm.frame_id.values
    return sa["cls"].astype(np.float32), sa["p_" + n], [(v, "scene") for v in sm.video_id], sm.frame_id.values


def probe(Xtr, ytr, Xs, ncls, seed=0):
    ok = ytr >= 0
    Xa, ya = Xtr[ok], ytr[ok]
    if len(Xa) > 40000:
        sel = np.random.default_rng(seed).choice(len(Xa), 40000, replace=False)
        Xa, ya = Xa[sel], ya[sel]
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-4
    clf = LogisticRegression(max_iter=400, C=0.5, class_weight="balanced").fit((Xa - mu) / sd, ya)
    outs = []
    for X in Xs:
        p = np.zeros((len(X), ncls), dtype=np.float32)
        pr = clf.predict_proba((X - mu) / sd)
        for j, c in enumerate(clf.classes_):
            p[:, c] = pr[:, j]
        outs.append(p)
    return outs


def knn(Xtr, ytr, Xs, ncls, k=10):
    # vote of the 10 most similar train cls vectors
    ok = ytr >= 0
    a = Xtr[ok] / np.linalg.norm(Xtr[ok], axis=1, keepdims=True)
    ya = ytr[ok]
    outs = []
    for X in Xs:
        b = X / np.linalg.norm(X, axis=1, keepdims=True)
        p = np.zeros((len(X), ncls), dtype=np.float32)
        for i in range(0, len(b), 2000):
            s = b[i:i + 2000] @ a.T
            idx = np.argpartition(-s, k, axis=1)[:, :k]
            for r, row in enumerate(idx):
                for c in ya[row]:
                    p[i + r, c] += 1.0 / k
        outs.append(p)
    return outs


def smooth(P, keys, frames, mode):
    if mode == "none":
        return P
    order = np.lexsort((frames, [str(k) for k in keys]))
    out = P.copy()
    mem, cnt = {}, {}
    for i in order:
        k = keys[i]
        if mode == "ema":
            m = 0.5 * mem[k] + 0.5 * P[i] if k in mem else P[i]
        else:
            c = cnt.get(k, 0)
            m = (mem[k] * c + P[i]) / (c + 1) if k in mem else P[i]
            cnt[k] = c + 1
        mem[k] = m
        out[i] = m
    return out


def acc(P, y):
    ok = y >= 0
    return float((P.argmax(1)[ok] == y[ok]).mean()) if ok.any() else np.nan


def mf1(P, y):
    ok = y >= 0
    return float(f1_score(y[ok], P.argmax(1)[ok], average="macro")) if ok.any() else np.nan


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="Generated_Data/cache_old_adapters")
    ap.add_argument("--train", default="train")
    ap.add_argument("--val", default="val")
    ap.add_argument("--test", default="test")
    args = ap.parse_args()
    cache = Path(args.cache)
    ann = load_annotations()
    D = {s: load(cache, getattr(args, s)) for s in ["train", "val", "test"]}

    rows = []
    for n in ALL:
        ncls = len(info[n]["id2label"])
        y = {s: labels(D[s], n, ann) for s in D}
        F = {s: feats(D[s], n) for s in D}
        cand = {"adapter": {s: F[s][1] for s in ["val", "test"]}}
        if len(set(y["train"][y["train"] >= 0])) >= 2:
            pv, pt = probe(F["train"][0], y["train"], [F["val"][0], F["test"][0]], ncls)
            kv, kt = knn(F["train"][0], y["train"], [F["val"][0], F["test"][0]], ncls)
            cand["probe"] = {"val": pv, "test": pt}
            cand["retrieval"] = {"val": kv, "test": kt}
            for w in [0.25, 0.5, 0.75]:
                cand[f"adapter+probe {w}"] = {s: (1 - w) * cand["adapter"][s] + w * cand["probe"][s] for s in ["val", "test"]}
                cand[f"adapter+retrieval {w}"] = {s: (1 - w) * cand["adapter"][s] + w * cand["retrieval"][s] for s in ["val", "test"]}
        # pick the method on val, test only reported
        best, results = None, []
        for name, P in cand.items():
            for mode in ["none", "ema", "running mean"]:
                Pv = smooth(P["val"], F["val"][2], F["val"][3], mode)
                Pt = smooth(P["test"], F["test"][2], F["test"][3], mode)
                r = (acc(Pv, y["val"]), name + ("" if mode == "none" else " + " + mode), acc(Pt, y["test"]), mf1(Pt, y["test"]))
                results.append(r)
                if best is None or r[0] > best[0]:
                    best = r
        base = acc(cand["adapter"]["test"], y["test"])
        rows.append({"attribute": n, "adapter_test": round(base, 3), "picked_on_val": best[1],
                     "val_acc": round(best[0], 3), "test_acc": round(best[2], 3), "test_macro_f1": round(best[3], 3),
                     "test_rows": int((y["test"] >= 0).sum())})
        print(rows[-1], flush=True)

    sm = D["test"][2]
    yd = ids("ped_density", sm["ped_density"])
    cnt = sm.num_peds.values
    rule = np.where(cnt > 7, "high_pedestrian_density", np.where(cnt >= 4, "medium_pedestrian_density", "low_pedestrian_density"))
    print("ped_density from box count (gt boxes):", round(float((ids("ped_density", rule) == yd).mean()), 3))
    print("road_presence old label vs fixed label agree:",
          round(float((ids("road_presence", sm["road_presence"]) == road_fixed(sm, ann))[road_fixed(sm, ann) >= 0].mean()), 3))
    print(pd.DataFrame(rows).to_string(index=False))
