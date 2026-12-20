import argparse
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from apr.agent.controller import Agent
from apr.agent.policies import AllPolicy, RouterPolicy
from apr.agent.router import load_router
from apr.config import ROOT
from apr.data.cache import ALL, PB, adapter_info, load_frames, to_ids
from apr.data.jaad import load_splits
from apr.perception.calibration import load_temps

# tries to push accuracy up with things the agent knows at that moment
# memory smooths each person's answers and the scene answers over past frames
# motion looks at how the box moved in the last second (helps walking and crossing)
# bigger models (frozen clip / dinov2 probes, fine tuned dinov2 large expert) give a second opinion if given
# a small mix of all of these is fitted on jaad val with folds over videos
# only past frames are used so it would also work live, test is scored once at the end
# --extra runs the same fitted choices on another dataset (pie) without fitting anything on it

LAGS = [3, 6, 10, 15, 30]
KEYS = ["video_id", "track_id", "frame_id"]


def video_sizes(vids, clip_dir, fixed=None):
    sizes = {}
    for v in vids:
        if fixed:
            sizes[v] = fixed
            continue
        cap = cv2.VideoCapture(str(clip_dir / f"video_{v}.mp4"))
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        cap.release()
        sizes[v] = (w or 1920.0, h or 1080.0)
    return sizes


def load_ann(path):
    ann = pd.read_csv(path, dtype={"video_id": str, "track_id": str}, keep_default_na=False)
    ann["video_id"] = ann["video_id"].str.zfill(4)
    return ann


def motion_feats(ann, sizes):
    # where the box is now and how it moved over the last few frames
    W = ann.video_id.map(lambda v: sizes[v][0]).values
    H = ann.video_id.map(lambda v: sizes[v][1]).values
    cx = ((ann.bbox_xtl + ann.bbox_xbr) / 2).values
    by = ann.bbox_ybr.values
    bh = np.maximum((ann.bbox_ybr - ann.bbox_ytl).values, 1.0)
    bw = np.maximum((ann.bbox_xbr - ann.bbox_xtl).values, 1.0)
    out = pd.DataFrame({"x": cx / W, "y": by / H, "h": bh / H, "ar": bw / bh})
    out["side"] = (out.x - 0.5).abs()

    now = ann[KEYS].copy()
    now["cx"], now["by"], now["bh"] = cx, by, bh
    for L in LAGS:
        past = now.copy()
        past["frame_id"] = past.frame_id + L
        # duplicates on the right would add rows and shift everything
        past = past.drop_duplicates(KEYS)
        m = ann[KEYS].merge(past, on=KEYS, how="left")
        # missing past box stays nan, the boosted trees handle nan
        out[f"dx{L}"] = (cx - m.cx.values) / bh
        out[f"dy{L}"] = (by - m.by.values) / bh
        out[f"dh{L}"] = np.log(bh / m.bh.values)
    first = ann.groupby(["video_id", "track_id"]).frame_id.transform("min").values
    out["age"] = np.minimum(ann.frame_id.values - first, 300)
    out["n_boxes"] = ann.groupby(["video_id", "frame_id"]).frame_id.transform("size").values
    return out


def full_proba(clf, X, n_cls):
    p = np.zeros((len(X), n_cls), dtype=np.float32)
    p[:, clf.classes_] = clf.predict_proba(X)
    return p


def fit_motion(ann, feats, split_of, info):
    # trained on jaad train videos only, the adapters are not used here
    tr = (ann.video_id.map(split_of).values == "train") & (ann.frame_id.values % 3 == 0)
    models = {}
    for n in PB:
        y = to_ids(n, ann[n], info)
        if n != "occlusion":
            y[ann.label.values != "pedestrian"] = -1
        ok = tr & (y >= 0)
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=0)
        clf.fit(feats.values[ok], y[ok])
        models[n] = clf
        print(f"motion model {n}: {ok.sum()} train rows", flush=True)
    return models


def motion_lookup(frames, ann, feats, models, info):
    # motion probs for every ped row in a cache
    pos = pd.Series(np.arange(len(ann)), index=pd.MultiIndex.from_frame(ann[["video_id", "frame_id", "track_id"]]))
    pos = pos[~pos.index.duplicated()]
    keys = [(f["video"], f["frame"], t) for f in frames for t in f["tracks"]]
    idx = pos.reindex(keys).values
    X = np.full((len(keys), feats.shape[1]), np.nan)
    have = ~np.isnan(idx)
    X[have] = feats.values[idx[have].astype(int)]
    print(f"motion features found for {have.mean():.3f} of the cache boxes", flush=True)
    out = {}
    for n in PB:
        P = full_proba(models[n], X, len(info[n]["id2label"]))
        for k, p in zip(keys, P):
            out.setdefault(k, {})[n] = p
    return out


def load_probe(probe_dirs, name):
    # outputs of the bigger models keyed like the cache rows: (video, frame, track) or (video, frame, "scene")
    # every file *_{name}_ped.npz / *_{name}_scene.npz in the given folders is merged
    out = {}
    for pdir in probe_dirs or []:
        for kind in ["ped", "scene"]:
            for f in sorted(Path(pdir).glob(f"*_{name}_{kind}.npz")):
                d = np.load(f, allow_pickle=True)
                vids = [str(v).zfill(4) for v in d["video_id"]]
                frs = d["frame_id"].astype(int)
                trs = [str(t) for t in d["track_id"]] if kind == "ped" else ["scene"] * len(vids)
                cols = [k for k in d.files if k.startswith("p_")]
                arrs = {k: d[k] for k in cols}
                for i in range(len(vids)):
                    out.setdefault((vids[i], int(frs[i]), trs[i]), {}).update({k[2:]: arrs[k][i] for k in cols})
                print("loaded", f.name, cols, flush=True)
    return out


def probe_sets(probe, n):
    names = set()
    for v in probe.values():
        names |= {k[len(n) + 1:] for k in v if k.startswith(n + "_")}
    return sorted(names)


def collect(frames, agent, mot, probe, psets):
    # runs the agent and keeps, for every answer, the current probs and the memory versions of it
    data = {n: {} for n in ALL}
    mem = {}
    seen = {"video": None}

    def add(d, k, v):
        d.setdefault(k, []).append(v)

    def smooth(key, name, p):
        # memory for one stream of probs: two moving averages and the running mean
        s = mem.get((key, name))
        if s is None:
            s = {"e5": p, "e8": p, "sum": p, "cnt": 1}
        else:
            s = {"e5": 0.5 * s["e5"] + 0.5 * p, "e8": 0.8 * s["e8"] + 0.2 * p, "sum": s["sum"] + p, "cnt": s["cnt"] + 1}
        mem[(key, name)] = s
        return s

    def hook(f, done, *rest):
        if f["video"] != seen["video"]:
            mem.clear()
            seen["video"] = f["video"]
        for n in ALL:
            out = done[n][0]
            items = f["tracks"] if n in PB else ["scene"]
            for i, t in enumerate(items):
                d = data[n]
                p = out[i].astype(np.float64)
                add(d, "new", float(((t, n), "cur") not in mem))
                s = smooth((t, n), "cur", p)
                add(d, "cur", p)
                add(d, "e5", s["e5"])
                add(d, "e8", s["e8"])
                add(d, "cum", s["sum"] / s["cnt"])
                add(d, "y", int(f["y"][n][i]))
                add(d, "vid", f["video"])
                if n in PB:
                    add(d, "mot", mot[(f["video"], f["frame"], t)][n])
                pr = probe.get((f["video"], f["frame"], t), {})
                for fs in psets.get(n, []):
                    q = pr.get(f"{n}_{fs}")
                    q = np.full(len(p), 1.0 / len(p)) if q is None else q.astype(np.float64)
                    s = smooth((t, n), fs, q)
                    add(d, f"pr {fs}", q)
                    add(d, f"pr {fs} e5", s["e5"])
                    add(d, f"pr {fs} cum", s["sum"] / s["cnt"])

    res = agent.run(frames, on_frame=hook)
    out = {n: {k: np.array(v) for k, v in d.items()} for n, d in data.items()}
    return out, res


def lp(a):
    return np.log(np.clip(a, 1e-6, 1.0))


def blocks(d, n, use):
    # inputs of a mix: adapter now, memory, motion (ped) or running mean (scene), and the big model outputs in use
    parts = [lp(d["cur"]), lp(d["e5"]), lp(d["e8"])]
    parts.append(lp(d["mot"]) if n in PB else lp(d["cum"]))
    for fs in use:
        parts += [lp(d[f"pr {fs}"]), lp(d[f"pr {fs} e5"])]
        if n not in PB:
            parts.append(lp(d[f"pr {fs} cum"]))
    parts.append(d["new"][:, None])
    return np.hstack(parts)


def make_mix(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))


def cv_proba(X, y, g, c, n_cls):
    # out of fold probs on val, folds are whole videos
    P = np.zeros((len(y), n_cls))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = make_mix(c).fit(X[tr], y[tr])
        P[np.ix_(te, m.classes_)] = m.predict_proba(X[te])
    return P


def options(n, psets):
    # the simple ones just take the argmax of one stream
    simple = {"adapter": "cur", "memory 0.5": "e5", "memory 0.8": "e8", "running mean": "cum"}
    if n in PB:
        simple["motion only"] = "mot"
    for fs in psets.get(n, []):
        simple[f"probe {fs}"] = f"pr {fs}"
        simple[f"probe {fs} memory"] = f"pr {fs} e5"
        if n not in PB:
            simple[f"probe {fs} running mean"] = f"pr {fs} cum"
    return simple


def fit_choice(dv, n, psets, n_cls):
    # every option is judged on val only, mixes by folds over val videos
    ok = dv["y"] >= 0
    yv = dv["y"][ok]
    val_acc, fitted = {}, {}
    for name, k in options(n, psets).items():
        val_acc[name] = float((dv[k][ok].argmax(1) == yv).mean())
    if len(np.unique(yv)) < 2:
        return max(val_acc, key=val_acc.get), val_acc, fitted
    gv = dv["vid"][ok]
    big = psets.get(n, [])
    expert = [fs for fs in big if fs.startswith("ft")]
    mixes = {"mix": []}
    if big:
        mixes["mix + probe"] = big
    if expert and expert != big:
        mixes["mix + expert"] = expert
    oof = {}
    for name, use in mixes.items():
        Xv = blocks(dv, n, use)[ok]
        best = None
        for c in [0.03, 0.1, 0.3, 1.0, 3.0]:
            P = cv_proba(Xv, yv, gv, c, n_cls)
            a = float((P.argmax(1) == yv).mean())
            if best is None or a > best[0]:
                best = (a, c, P)
        val_acc[name], c, oof[name] = best
        fitted[name] = {"kind": "mix", "use": use, "model": make_mix(c).fit(Xv, yv)}
    if expert:
        # the agent part: keep the cheap mix when it is sure, ask the expert mix only when it is not
        strong = "mix + expert" if "mix + expert" in mixes else "mix + probe"
        conf = oof["mix"].max(1)
        best = None
        for t in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
            pred = np.where(conf >= t, oof["mix"].argmax(1), oof[strong].argmax(1))
            a = float((pred == yv).mean())
            # ties go to the lower threshold, fewer expert calls
            if best is None or a > best[0] + 1e-9:
                best = (a, t)
        val_acc["ask expert when unsure"] = best[0]
        fitted["ask expert when unsure"] = {"kind": "ask", "cheap": fitted["mix"], "strong": fitted[strong], "t": best[1]}
    chosen = max(val_acc, key=val_acc.get)
    return chosen, val_acc, fitted


def run_mix(f, d, n):
    return f["model"].predict_proba(blocks(d, n, f["use"]))


def predict(name, d, n, psets, fitted):
    # returns predictions and how many rows needed a big model
    if name in fitted:
        f = fitted[name]
        if f["kind"] == "mix":
            return f["model"].classes_[run_mix(f, d, n).argmax(1)], (len(d["y"]) if f["use"] else 0)
        P = run_mix(f["cheap"], d, n)
        ask = P.max(1) < f["t"]
        pred = f["cheap"]["model"].classes_[P.argmax(1)]
        if ask.any():
            sub = {k: v[ask] for k, v in d.items()}
            pred[ask] = f["strong"]["model"].classes_[run_mix(f["strong"], sub, n).argmax(1)]
        return pred, int(ask.sum())
    k = options(n, psets)[name]
    return d[k].argmax(1), (len(d["y"]) if k.startswith("pr ") else 0)


def score_set(d, n, psets, chosen, fitted):
    ok = d["y"] >= 0
    pred, calls = predict(chosen, d, n, psets, fitted)
    if ok.sum() == 0:
        return np.nan, np.nan, calls
    y = d["y"][ok]
    base = float((d["cur"][ok].argmax(1) == y).mean())
    return base, float((pred[ok] == y).mean()), calls


def f1_recall(d, n, psets, name, fitted):
    # macro f1 and macro recall (mean of per class recall), for the adapter alone and the chosen option
    ok = d["y"] >= 0
    if ok.sum() == 0:
        return [np.nan] * 4
    y = d["y"][ok]
    pb = d["cur"][ok].argmax(1)
    pc = predict(name, d, n, psets, fitted)[0][ok]
    out = []
    for p in [pb, pc]:
        out.append(f1_score(y, p, average="macro", zero_division=0))
    for p in [pb, pc]:
        out.append(recall_score(y, p, average="macro", zero_division=0))
    return out


# one rule for all questions instead of eight separate picks, the val set is only 28 videos
PROTOCOLS = ["pick per question", "always mix + expert", "always ask expert when unsure"]


def protocol_pick(proto, chosen, fitted):
    if proto == "pick per question":
        return chosen
    strong = "mix + expert" if "mix + expert" in fitted else ("mix + probe" if "ask expert when unsure" in fitted else None)
    if strong is None:
        # no expert for this question (density, time of day), keep the plain adapter
        return "adapter"
    if proto == "always mix + expert":
        return strong
    return "ask expert when unsure"


def sub(d, idx):
    return {k: v[idx] for k, v in d.items()}


def nested_val(dv, n, psets, n_cls):
    # nested folds over val videos: rules are fitted on 4 folds and scored on the 5th, test is never touched
    ok = dv["y"] >= 0
    if len(np.unique(dv["y"][ok])) < 2:
        return {p: np.nan for p in PROTOCOLS}
    hits = {p: [] for p in PROTOCOLS}
    for tr, te in GroupKFold(5).split(dv["y"], dv["y"], dv["vid"]):
        d_in, d_out = sub(dv, tr), sub(dv, te)
        chosen, _, fitted = fit_choice(d_in, n, psets, n_cls)
        m = d_out["y"] >= 0
        for p in PROTOCOLS:
            pred, _ = predict(protocol_pick(p, chosen, fitted), d_out, n, psets, fitted)
            hits[p] += list(pred[m] == d_out["y"][m])
    return {p: float(np.mean(h)) for p, h in hits.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "Generated_Data" / "cache_ft"))
    ap.add_argument("--results", default=str(ROOT / "Generated_Data" / "results_ft"))
    ap.add_argument("--probe", nargs="*", default=None)
    ap.add_argument("--out", default=str(ROOT / "Generated_Data" / "results_boost"))
    ap.add_argument("--extra-cache", default=None)
    ap.add_argument("--extra-ann", default=None)
    ap.add_argument("--extra-name", default="pie")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = adapter_info()
    temps = load_temps(Path(args.results) / "temps.json")
    router, _ = load_router(Path(args.results) / "router.pt")

    ann = load_ann(ROOT / "Generated_Data" / "jaad_annotations_extracted_data_step1.csv")
    feats = motion_feats(ann, video_sizes(sorted(ann.video_id.unique()), ROOT / "JAAD" / "JAAD_clips"))
    models = fit_motion(ann, feats, load_splits(), info)
    joblib.dump({"models": models, "lags": LAGS, "cols": list(feats.columns)}, out_dir / "motion_models.joblib")

    sets = {"val": load_frames("val", Path(args.cache)), "test": load_frames("test", Path(args.cache))}
    mot = motion_lookup(sets["val"] + sets["test"], ann, feats, models, info)
    probes = {s: load_probe(args.probe, s) for s in sets}
    if args.extra_cache:
        e_ann = load_ann(args.extra_ann)
        # pie videos are all 1920 x 1080
        e_feats = motion_feats(e_ann, video_sizes(sorted(e_ann.video_id.unique()), None, fixed=(1920.0, 1080.0)))
        sets[args.extra_name] = load_frames("test", Path(args.extra_cache))
        mot.update(motion_lookup(sets[args.extra_name], e_ann, e_feats, models, info))
        probes[args.extra_name] = load_probe(args.probe, args.extra_name)
    # a model output is only used if it exists for every set, so no set gets blank inputs
    psets = {n: sorted(set.intersection(*[set(probe_sets(probes[s], n)) for s in sets])) for n in ALL}
    print("probe feature sets:", psets, flush=True)
    cls_ms = float(np.mean([f["ms_cls"] for f in sets["val"]]))

    systems = {
        "all adapters": lambda: Agent(AllPolicy(), temps),
        "agent": lambda: Agent(RouterPolicy(router, 0.3), temps, tau=0.6, esc_k=0, alpha=0.5, cls_ms=cls_ms),
    }
    summary, keep = {}, {}
    for name, make in systems.items():
        data, runs = {}, {}
        for s, frames in sets.items():
            data[s], runs[s] = collect(frames, make(), mot, probes[s], psets)
        rows, proto_rows = [], []
        keep[name] = {}
        for n in ALL:
            n_cls = len(info[n]["id2label"])
            chosen, val_acc, fitted = fit_choice(data["val"][n], n, psets, n_cls)
            nest = nested_val(data["val"][n], n, psets, n_cls)
            keep[name][n] = {"chosen": chosen, "fitted": fitted}
            row = {"attr": n, "chosen": chosen, "val_base": val_acc["adapter"], "val_chosen": val_acc[chosen]}
            for s in sets:
                if s == "val":
                    continue
                row[f"{s}_base"], row[f"{s}_chosen"], calls = score_set(data[s][n], n, psets, chosen, fitted)
                # big model calls per frame, so the extra cost can be counted
                row[f"{s}_big_calls"] = calls / len(sets[s])
                vals = f1_recall(data[s][n], n, psets, chosen, fitted)
                for k, v in zip(["base_f1", "chosen_f1", "base_recall", "chosen_recall"], vals):
                    row[f"{s}_{k}"] = v
            for o, a in val_acc.items():
                row[f"val {o}"] = a
            rows.append(row)
            for p in PROTOCOLS:
                pick = protocol_pick(p, chosen, fitted)
                pr = {"attr": n, "protocol": p, "option": pick, "val_nested": nest[p]}
                if np.isnan(nest[p]):
                    pr["val_nested"] = val_acc["adapter"]
                for s in sets:
                    if s != "val":
                        _, pr[f"{s}_acc"], calls = score_set(data[s][n], n, psets, pick, fitted)
                        pr[f"{s}_big_calls"] = calls / len(sets[s])
                proto_rows.append(pr)
        pdf = pd.DataFrame(proto_rows)
        pdf.to_csv(out_dir / f"protocols_{name.replace(' ', '_')}.csv", index=False)
        # the rule with the best nested val score is the final one, decided before looking at test
        score = pdf.groupby("protocol").val_nested.mean()
        final = score.idxmax()
        print(f"\n== {name}: nested val score per rule")
        print(score.to_string(float_format=lambda x: f"{x:.4f}"))
        print(f"final rule (best nested val): {final}")
        fin = pdf[pdf.protocol == final]
        fcols = ["attr", "option", "val_nested"] + [c for c in fin.columns if c.endswith("_acc") or c.endswith("_big_calls")]
        print(fin[fcols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        for s in sets:
            if s != "val":
                print(f"final rule mean on {s}: {np.nanmean(fin[f'{s}_acc']):.4f}, big model calls per frame {fin[f'{s}_big_calls'].sum():.2f}")
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"boost_{name.replace(' ', '_')}.csv", index=False)
        summary[name] = {"ms_per_frame": runs["test"]["ms_per_frame"], "adapters": runs["test"]["adapters_per_frame"],
                         "chosen": dict(zip(df.attr, df.chosen)), "final_rule": final,
                         "final_options": dict(zip(fin.attr, fin.option)),
                         "nested_val": {p: float(v) for p, v in score.items()}}
        for s in sets:
            if s != "val":
                summary[name][f"{s}_final"] = float(np.nanmean(fin[f"{s}_acc"]))
                summary[name][f"{s}_final_big_calls"] = float(fin[f"{s}_big_calls"].sum())
        cols = ["attr", "chosen", "val_base", "val_chosen"]
        for s in sets:
            if s != "val":
                cols += [f"{s}_base", f"{s}_chosen", f"{s}_big_calls"]
                summary[name][f"{s}_base"] = float(np.nanmean(df[f"{s}_base"]))
                summary[name][f"{s}_chosen"] = float(np.nanmean(df[f"{s}_chosen"]))
                summary[name][f"{s}_big_calls_per_frame"] = float(df[f"{s}_big_calls"].sum())
        print(f"\n== {name} ({runs['test']['ms_per_frame']:.1f} ms, {runs['test']['adapters_per_frame']:.1f} adapters on jaad test)")
        print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        for s in sets:
            if s != "val":
                labelled = df[f"{s}_base"].notna().sum()
                print(f"mean over {labelled} labelled attributes on {s}: {np.nanmean(df[f'{s}_base']):.4f} -> {np.nanmean(df[f'{s}_chosen']):.4f}")
                print(f"   macro f1: {np.nanmean(df[f'{s}_base_f1']):.4f} -> {np.nanmean(df[f'{s}_chosen_f1']):.4f}, "
                      f"macro recall: {np.nanmean(df[f'{s}_base_recall']):.4f} -> {np.nanmean(df[f'{s}_chosen_recall']):.4f}")
        print(f"mean of 8 on val: {df.val_base.mean():.4f} -> {df.val_chosen.mean():.4f}", flush=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    joblib.dump(keep, out_dir / "fitted.joblib")
    print("saved to", out_dir)
