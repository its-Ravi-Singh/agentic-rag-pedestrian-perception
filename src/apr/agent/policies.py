import numpy as np
import torch

from apr.agent.features import items_of
from apr.data.cache import ALL, adapter_info

# every policy returns mask (run or not) and a score per adapter
# scores are only used to pick extra adapters when we escalate


class AllPolicy:
    def decide(self, f, state, probs, feats):
        return {n: True for n in ALL}, {n: 1.0 for n in ALL}


class RandomK:
    def __init__(self, k, seed=0):
        self.k = int(round(k))
        self.rng = np.random.default_rng(seed)

    def decide(self, f, state, probs, feats):
        picked = set(self.rng.choice(ALL, size=self.k, replace=False))
        scores = {n: float(self.rng.random()) for n in ALL}
        return {n: n in picked for n in ALL}, scores


class RulePolicy:
    # the hand written scheduler from legacy/ablation_studies.py (lines 197-219)
    # only kept as a baseline to compare against

    def __init__(self):
        info = adapter_info()
        self.names = {n: info[n]["id2label"] for n in ALL}
        self.density = None

    def label(self, n, state, probs, f, now):
        if now:
            return self.names[n][int(probs[n][0].argmax())]
        key = ("scene", n)
        if key in state["mem"]:
            return self.names[n][int(state["mem"][key].argmax())]
        return None

    def decide(self, f, state, probs, feats):
        if state["first"]:
            self.density = None
        run = set()
        if state["first"]:
            run |= {"weather", "time_of_day"}
        if f["frame"] % 30 == 0:
            run.add("ped_density")
            self.density = self.label("ped_density", state, probs, f, True)

        weather = self.label("weather", state, probs, f, "weather" in run)
        tod = self.label("time_of_day", state, probs, f, "time_of_day" in run)
        bad = tod == "night" or weather in ["rainy", "snowy"]

        if bad or self.density == "low_pedestrian_density":
            run |= {"action", "look", "cross", "occlusion"}
        elif self.density == "medium_pedestrian_density":
            run |= {"action", "look", "cross", "road_presence"}
        elif self.density == "high_pedestrian_density":
            run.add("road_presence")

        return {n: n in run for n in ALL}, {n: float(n in run) for n in ALL}


class OraclePolicy:
    # cheats by looking at the full model output, gives the best possible mask
    # run an adapter only if reusing the old prediction would give a diffrent answer

    def decide(self, f, state, probs, feats):
        mask = {}
        for n in ALL:
            need = False
            for i, t in enumerate(items_of(f, n)):
                key = (t, n)
                if key in state["mem"] and state["mem"][key].argmax() != probs[n][i].argmax():
                    need = True
            mask[n] = need
        return mask, {n: float(mask[n]) for n in ALL}


class RouterPolicy:
    needs_cls = True

    def __init__(self, model, thr=0.5):
        self.model = model.eval()
        self.thr = thr

    def decide(self, f, state, probs, feats):
        x = torch.from_numpy(np.concatenate([f["cls"], feats]))[None]
        with torch.no_grad():
            p = torch.sigmoid(self.model(x))[0].numpy()
        scores = {n: float(p[i]) for i, n in enumerate(ALL)}
        return {n: scores[n] > self.thr for n in ALL}, scores
