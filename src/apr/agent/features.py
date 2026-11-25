import numpy as np

from apr.data.cache import ALL, PB

# 90 frames is 3 s at 30 fps, older than that counts as "very old"
MAX_AGE = 90


def items_of(f, n):
    # behaviour adapters run once per ped, scene ones once per frame
    return f["tracks"] if n in PB else ["scene"]


def state_feats(f, state):
    # what the router knows before running anything (no peeking at this frame)
    # per adapter: lowest stored conf, share of new peds, age of oldest answer
    mem, last = state["mem"], state["last"]
    feats = []
    for n in ALL:
        items = items_of(f, n)
        old = [t for t in items if (t, n) in mem]
        confs = [mem[(t, n)].max() for t in old]
        ages = [f["frame"] - last[(t, n)] for t in old]
        feats.append(min(confs) if confs else 0.0)
        feats.append((len(items) - len(old)) / max(len(items), 1))
        feats.append(min(max(ages), MAX_AGE) / MAX_AGE if ages else 0.0)
    feats.append(min(len(f["tracks"]), 20) / 20)
    feats.append(1.0 if state["first"] else 0.0)
    return np.array(feats, dtype=np.float32)
