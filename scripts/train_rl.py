import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from apr.agent.controller import Agent
from apr.agent.policies import RouterPolicy
from apr.agent.rl import train_rl
from apr.agent.router import load_router, save_router
from apr.config import ROOT
from apr.data.cache import SC, load_frames
from apr.eval.metrics import score
from apr.perception.calibration import load_temps

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "Generated_Data" / "cache"))
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--eval-split", default="test")
    ap.add_argument("--start", default=str(ROOT / "Generated_Data" / "models" / "router.pt"))
    ap.add_argument("--lams", default="0.1,0.3,1,3")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()

    cache = Path(args.cache)
    out_dir = ROOT / "Generated_Data" / "results"
    model_dir = ROOT / "Generated_Data" / "models"
    temps = load_temps(out_dir / "temps.json")
    train = load_frames(args.train_split, cache)
    test = load_frames(args.eval_split, cache)
    if test[0]["ms_cls"] is not None:
        cls_ms = float(np.mean([f["ms_cls"] for f in test]))
    else:
        cls_ms = float(np.mean([f["ms"][n] for f in test for n in SC]))

    rows = []
    for lam in [float(x) for x in args.lams.split(",")]:
        model, _ = load_router(Path(args.start))
        model, hist = train_rl(model, train, temps, lam, epochs=args.epochs)
        save_router(model, model_dir / f"rl_lam{lam}.pt")
        for name, agent in [(f"rl lam={lam}", Agent(RouterPolicy(model), temps, cls_ms=cls_ms)),
                            (f"rl agent lam={lam}", Agent(RouterPolicy(model), temps, tau=args.tau, esc_k=0,
                                                         alpha=args.alpha, cls_ms=cls_ms))]:
            r = score(agent.run(test))
            r["method"] = name
            r["kind"] = "rl" if name.startswith("rl lam") else "rl_agent"
            r["lam"] = lam
            rows.append(r)
            print(f"{name:22s} ms {r['ms']:7.1f}  acc {r['mean_acc']:.3f}  look {r['look_f1']:.3f}  cross {r['cross_f1']:.3f}")

    df = pd.DataFrame(rows).sort_values("ms")
    df.to_csv(out_dir / f"curve_rl_{args.eval_split}.csv", index=False)
    cols = ["method", "adapters", "ms", "esc_rate", "mean_acc", "look_f1", "cross_f1", "occlusion_f1"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("saved", out_dir / f"curve_rl_{args.eval_split}.csv")
