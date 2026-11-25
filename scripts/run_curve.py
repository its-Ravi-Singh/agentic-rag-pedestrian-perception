import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from apr.agent.controller import Agent
from apr.agent.policies import AllPolicy, OraclePolicy, RandomK, RouterPolicy, RulePolicy
from apr.agent.router import load_router
from apr.config import ROOT
from apr.data.cache import SC, load_frames
from apr.eval.metrics import score
from apr.perception.calibration import load_temps

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "Generated_Data" / "cache"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--router", default=str(ROOT / "Generated_Data" / "models" / "router.pt"))
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    out_dir = ROOT / "Generated_Data" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    temps = load_temps(out_dir / "temps.json")
    model, _ = load_router(Path(args.router))
    frames = load_frames(args.split, Path(args.cache))
    if frames[0]["ms_cls"] is not None:
        cls_ms = float(np.mean([f["ms_cls"] for f in frames]))
    else:
        cls_ms = float(np.mean([f["ms"][n] for f in frames for n in SC]))

    rows = []

    # every method at many budgets so we compare at same cost
    def add(name, kind, agent):
        r = score(agent.run(frames))
        r["method"] = name
        r["kind"] = kind
        rows.append(r)
        print(f"{name:28s} ms {r['ms']:7.1f}  acc {r['mean_acc']:.3f}  look {r['look_f1']:.3f}  cross {r['cross_f1']:.3f}")

    add("all adapters", "all", Agent(AllPolicy(), temps))
    add("rule based", "rule", Agent(RulePolicy(), temps))
    add("oracle", "oracle", Agent(OraclePolicy(), temps))

    for k in range(1, 8):
        accs = []
        for s in range(args.seeds):
            accs.append(score(Agent(RandomK(k, seed=s), temps).run(frames)))
        r = {key: float(np.mean([a[key] for a in accs])) for key in accs[0]}
        r["method"] = f"random k={k}"
        r["kind"] = "random"
        rows.append(r)
        print(f"{r['method']:28s} ms {r['ms']:7.1f}  acc {r['mean_acc']:.3f}  look {r['look_f1']:.3f}  cross {r['cross_f1']:.3f}")

    for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        add(f"router thr={thr}", "router", Agent(RouterPolicy(model, thr), temps, cls_ms=cls_ms))
        add(f"agent thr={thr}", "agent",
            Agent(RouterPolicy(model, thr), temps, tau=args.tau, esc_k=0, alpha=args.alpha, cls_ms=cls_ms))

    df = pd.DataFrame(rows).sort_values("ms")
    df.to_csv(out_dir / f"curve_{args.split}.csv", index=False)
    print("\nsorted by time")
    cols = ["method", "adapters", "ms", "esc_rate", "mean_acc", "look_f1", "cross_f1", "occlusion_f1"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("saved", out_dir / f"curve_{args.split}.csv")
