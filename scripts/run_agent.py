import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from apr.agent.controller import Agent
from apr.agent.explain import explain
from apr.agent.policies import AllPolicy, OraclePolicy, RandomK, RouterPolicy, RulePolicy
from apr.agent.router import load_router
from apr.config import ROOT
from apr.data.cache import ALL, SC, adapter_info, load_frames
from apr.eval.metrics import score
from apr.perception.calibration import load_temps

# compares all methods on the test split, every agent setting is picked on val


def pick_config(frames, model, temps, cls_ms, ref, tol, tol_mean):
    # cheapest setting where look and cross stay within tol of running all adapters
    # and the mean over all 8 stays within tol_mean
    rows = []
    for thr in [0.3, 0.5, 0.7]:
        for tau in [None, 0.6, 0.7, 0.8, 0.9]:
            ks = [0] if tau is None else [0, 1, 2]
            alphas = [0.0] if tau is None else [0.0, 0.3, 0.5]
            for k in ks:
                for a in alphas:
                    agent = Agent(RouterPolicy(model, thr), temps, tau=tau, esc_k=k, alpha=a, cls_ms=cls_ms)
                    r = score(agent.run(frames))
                    r.update({"thr": thr, "tau": tau, "esc_k": k, "alpha": a})
                    rows.append(r)

    ok = [r for r in rows if r["look_acc"] >= ref["look_acc"] - tol
          and r["cross_acc"] >= ref["cross_acc"] - tol
          and r["mean_acc"] >= ref["mean_acc"] - tol_mean]
    if ok:
        best = min(ok, key=lambda r: r["ms"])
    else:
        print("nothing met the accuracy target on val, taking the most accurate one")
        best = max(rows, key=lambda r: r["look_acc"] + r["cross_acc"])
    return best, pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "Generated_Data" / "cache"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--tol", type=float, default=0.005)
    ap.add_argument("--tol-mean", type=float, default=0.01)
    args = ap.parse_args()

    cache = Path(args.cache)
    out_dir = ROOT / "Generated_Data" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    temps = load_temps(out_dir / "temps.json")
    model, _ = load_router(ROOT / "Generated_Data" / "models" / "router.pt")

    val = load_frames("val", cache)
    test = load_frames(args.split, cache)
    # base vit pass for the router input, the cache times it
    # old caches dont have it so then guess it costs the same as one scene adapter
    if val[0]["ms_cls"] is not None:
        cls_ms = float(np.mean([f["ms_cls"] for f in val]))
    else:
        cls_ms = float(np.mean([f["ms"][n] for f in val for n in SC]))
    print(f"router input pass {cls_ms:.1f} ms per frame")

    ref_val = score(Agent(AllPolicy(), temps).run(val))
    best, sweep = pick_config(val, model, temps, cls_ms, ref_val, args.tol, args.tol_mean)
    sweep.to_csv(out_dir / "agent_val_sweep.csv", index=False)
    thr, tau, k, a = best["thr"], best["tau"], best["esc_k"], best["alpha"]
    print(f"picked on val: thr={thr} tau={tau} esc_k={k} alpha={a}")

    def router(tau=None, k=0, a=0.0):
        return Agent(RouterPolicy(model, thr), temps, tau=tau, esc_k=k, alpha=a, cls_ms=cls_ms)

    router_res = router().run(test)
    rk = router_res["adapters_per_frame"]
    methods = {
        "all adapters": Agent(AllPolicy(), temps),
        "rule based": Agent(RulePolicy(), temps),
        f"random k={round(rk)}": Agent(RandomK(rk), temps),
        "router": router(),
        "oracle": Agent(OraclePolicy(), temps),
    }
    # escalation ablation, same tau, turning the steps on one by one
    if tau is not None:
        methods["router + gate (rerun only)"] = router(tau)
        methods["router + gate + prior"] = router(tau, 0, a)
        methods["router + gate + extra"] = router(tau, k, 0.0)
        methods["agent (all steps)"] = router(tau, k, a)

    rows, logs = [], []
    last = list(methods)[-1]
    for name, agent in methods.items():
        res = agent.run(test, keep_log=name == last)
        r = score(res)
        r["method"] = name
        rows.append(r)
        if res["log"]:
            logs = res["log"]

    df = pd.DataFrame(rows)
    cols = ["method", "adapters", "ms", "esc_rate", "mean_acc", "look_f1", "cross_f1", "occlusion_f1", "action_f1"]
    print("\nresults on", args.split)
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    info = adapter_info()
    names = {n: info[n]["id2label"] for n in ALL}
    df.to_csv(out_dir / f"agent_{args.split}.csv", index=False)
    with open(out_dir / f"decision_log_{args.split}.jsonl", "w") as f:
        for e in logs:
            e["text"] = explain(e, names)
            f.write(json.dumps(e) + "\n")
    print("saved", out_dir / f"agent_{args.split}.csv", "and the decision log")
    # print one escalated frame to see if the text makes sense
    for e in logs:
        if e["escalated"]:
            print("example:", e["text"])
            break
