import numpy as np
import pandas as pd

from apr.config import ROOT, load_adapters

PB = ["action", "look", "cross", "occlusion"]
SC = ["ped_density", "weather", "time_of_day", "road_presence"]
ALL = PB + SC

CACHE_DIR = ROOT / "Generated_Data" / "cache"


def adapter_info():
    info = {}
    for g in ["pedestrian_behavior", "scene_context"]:
        for k, v in load_adapters(g).items():
            info[k] = v
    return info


def to_ids(name, col, info):
    # text label to class id, -1 when label is missing
    l2i = info[name]["label2id"]
    out = []
    for v in col:
        if isinstance(v, str) and v in l2i:
            out.append(l2i[v])
        else:
            out.append(-1)
    return np.array(out)


def load_frames(split, cache_dir=CACHE_DIR):
    info = adapter_info()

    sm = pd.read_csv(cache_dir / f"jaad_{split}_scene_meta.csv", dtype={"video_id": str})
    pm = pd.read_csv(cache_dir / f"jaad_{split}_ped_meta.csv", dtype={"video_id": str, "track_id": str})
    sm["video_id"] = sm["video_id"].str.zfill(4)
    pm["video_id"] = pm["video_id"].str.zfill(4)

    # load everything once, npz is slow if you index it again and again
    sa = dict(np.load(cache_dir / f"jaad_{split}_scene.npz"))
    pa = dict(np.load(cache_dir / f"jaad_{split}_ped.npz"))

    scene_y = {n: to_ids(n, sm[n], info) for n in SC}
    ped_y = {n: to_ids(n, pm[n], info) for n in PB}
    no_label = pm.label.values != "pedestrian"
    for n in ["action", "look", "cross"]:
        ped_y[n][no_label] = -1

    # which ped rows belong to which frame
    rows_of = {}
    for i, key in enumerate(zip(pm.video_id, pm.frame_id)):
        rows_of.setdefault(key, []).append(i)

    frames = []
    for i in range(len(sm)):
        key = (sm.video_id[i], int(sm.frame_id[i]))
        idx = rows_of.get(key, [])
        f = {
            "video": key[0],
            "frame": key[1],
            "cls": sa["cls"][i].astype(np.float32),
            "tracks": list(pm.track_id.values[idx]),
            "is_ped": pm.label.values[idx] == "pedestrian",
            "probs": {}, "y": {}, "ms": {},
            # older caches did not time the base pass
            "ms_cls": float(sa["ms_cls"][i]) if "ms_cls" in sa else None,
        }
        for n in SC:
            f["probs"][n] = sa["p_" + n][i:i + 1]
            f["y"][n] = scene_y[n][i:i + 1]
            f["ms"][n] = float(sa["ms_" + n][i])
        for n in PB:
            f["probs"][n] = pa["p_" + n][idx]
            f["y"][n] = ped_y[n][idx]
            f["ms"][n] = float(pa["ms_" + n][idx].mean()) if idx else 0.0
        frames.append(f)

    frames.sort(key=lambda f: (f["video"], f["frame"]))
    return frames


def stack(frames, name):
    # all probs and labels of one adapter in one array
    p = np.concatenate([f["probs"][name] for f in frames])
    y = np.concatenate([f["y"][name] for f in frames])
    return p, y
