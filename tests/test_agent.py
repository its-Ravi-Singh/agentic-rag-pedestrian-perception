import numpy as np

from apr.agent.controller import Agent
from apr.agent.features import state_feats
from apr.agent.policies import AllPolicy, OraclePolicy
from apr.data.cache import ALL, PB

# small fake frames, every adapter costs 1 ms per item and has 2 classes


class NonePolicy:
    # never asks for anything, so only forced runs happen
    def decide(self, f, state, probs, feats):
        return {n: False for n in ALL}, {n: 0.0 for n in ALL}


def make_frame(frame, tracks, look=(0.9, 0.1), video="0001"):
    f = {"video": video, "frame": frame, "cls": np.zeros(4, dtype=np.float32),
         "tracks": tracks, "probs": {}, "y": {}, "ms": {}}
    for n in ALL:
        k = len(tracks) if n in PB else 1
        p = look if n == "look" else (0.9, 0.1)
        f["probs"][n] = np.tile(np.array(p, dtype=np.float32), (k, 1))
        f["y"][n] = np.zeros(k, dtype=int)
        f["ms"][n] = 1.0
    return f


def test_all_policy_cost():
    # 2 peds: 4 behaviour adapters x 2 + 4 scene adapters x 1 = 12
    res = Agent(AllPolicy()).run([make_frame(0, ["a", "b"]), make_frame(5, ["a", "b"])])
    assert res["ms_per_frame"] == 12
    assert res["adapters_per_frame"] == 8


def test_new_ped_is_forced():
    frames = [make_frame(0, ["a"]), make_frame(5, ["a"]), make_frame(10, ["a", "b"])]
    res = Agent(NonePolicy()).run(frames, keep_log=True)
    ms = [e["ms"] for e in res["log"]]
    # first frame runs everything, second nothing, third only the new ped's 4 adapters
    assert ms == [8, 0, 4]


def test_new_video_resets_memory():
    frames = [make_frame(0, ["a"]), make_frame(0, ["a"], video="0002")]
    res = Agent(NonePolicy()).run(frames, keep_log=True)
    assert [e["ms"] for e in res["log"]] == [8, 8]


def test_gate_reruns_stale_item():
    # look was unsure on frame 0 and got reused on frame 5, the gate should rerun it
    frames = [make_frame(0, ["a"], look=(0.55, 0.45)), make_frame(5, ["a"], look=(0.2, 0.8))]
    res = Agent(NonePolicy(), tau=0.8, esc_k=0).run(frames, keep_log=True)
    e = res["log"][1]
    assert e["escalated"]
    assert e["ms"] == 1
    assert res["preds"]["look"].tolist() == [0, 1]


def test_gate_no_cost_when_already_fresh():
    # everything ran this frame, nothing to rerun and esc_k=0, so no extra cost
    frames = [make_frame(0, ["a"], look=(0.55, 0.45))]
    res = Agent(AllPolicy(), tau=0.8, esc_k=0).run(frames, keep_log=True)
    assert not res["log"][0]["escalated"]
    assert res["log"][0]["ms"] == 8


def test_prior_mixes_last_frame():
    # frame 5 look is unsure (0.6), mixing half of frame 0 (0.9 for class 0) flips it back
    frames = [make_frame(0, ["a"]), make_frame(5, ["a"], look=(0.4, 0.6))]
    res = Agent(AllPolicy(), tau=0.8, esc_k=0, alpha=0.5).run(frames)
    assert res["preds"]["look"].tolist() == [0, 0]
    res = Agent(AllPolicy(), tau=0.8, esc_k=0, alpha=0.0).run(frames)
    assert res["preds"]["look"].tolist() == [0, 1]


def test_extra_adapters_follow_scores():
    class Picky(NonePolicy):
        def decide(self, f, state, probs, feats):
            scores = {n: 0.0 for n in ALL}
            scores["occlusion"] = 1.0
            return {n: False for n in ALL}, scores

    frames = [make_frame(0, ["a"], look=(0.6, 0.4)), make_frame(5, ["a"], look=(0.6, 0.4))]
    res = Agent(Picky(), tau=0.8, esc_k=1).run(frames, keep_log=True)
    e = res["log"][1]
    assert "occlusion" in e["final"]
    assert "weather" not in e["final"]
    assert e["ms"] == 2  # rerun look for the ped, then occlusion as the extra one


def test_feats_see_age():
    state = {"mem": {}, "last": {}, "first": True}
    f = make_frame(0, ["a"])
    assert state_feats(f, state).shape == (len(ALL) * 3 + 2,)
    for n in ALL:
        t = "a" if n in PB else "scene"
        state["mem"][(t, n)] = np.array([0.9, 0.1])
        state["last"][(t, n)] = 0
    x = state_feats(make_frame(45, ["a"]), state)
    assert np.isclose(x[2], 0.5)  # 45 frames old out of 90


def test_oracle_labels_under_other_policy():
    # dagger collection: follow one policy, take labels from another
    frames = [make_frame(0, ["a"]), make_frame(5, ["a"], look=(0.1, 0.9))]
    res = Agent(NonePolicy()).run(frames, collect=True, expert=OraclePolicy())
    look = ALL.index("look")
    assert res["Y"][1, look] == 1.0
    assert res["Y"][1].sum() == 1.0
