import argparse
from pathlib import Path

import numpy as np

from apr.agent.controller import Agent
from apr.agent.policies import OraclePolicy, RouterPolicy
from apr.agent.router import mask_accuracy, save_router, train_router
from apr.config import ROOT
from apr.data.cache import ALL, load_frames
from apr.perception.calibration import load_temps

# targets come from the oracle (smallest set that keeps the full answer)
# after round 0 the router drives and oracle only gives labels (dagger)
# otherwise the router never sees the states its own mistakes lead to


def rollouts(frames, temps, model=None):
    policy = OraclePolicy() if model is None else RouterPolicy(model)
    res = Agent(policy, temps).run(frames, collect=True, expert=OraclePolicy())
    return res["X"], res["Y"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "Generated_Data" / "cache"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "Generated_Data" / "models" / "router.pt"))
    args = ap.parse_args()

    cache = Path(args.cache)
    temps = load_temps(ROOT / "Generated_Data" / "results" / "temps.json")
    train, val = load_frames("train", cache), load_frames("val", cache)

    X, Y = rollouts(train, temps)
    Xv, Yv = rollouts(val, temps)
    print("train frames", len(X), "val frames", len(Xv))
    print("how often oracle needs each adapter (train):")
    for i, n in enumerate(ALL):
        print(f"   {n:15s} {Y[:, i].mean():.2f}")

    model, hist = train_router(X, Y, Xv, Yv, epochs=args.epochs)
    print(f"round 0: best val bce {min(hist):.4f} at epoch {int(np.argmin(hist)) + 1}")

    for r in range(1, args.rounds + 1):
        Xr, Yr = rollouts(train, temps, model)
        Xvr, Yvr = rollouts(val, temps, model)
        # how well the current router matches the oracle on its own states
        exact, ham = mask_accuracy(model, Xvr, Yvr)
        print(f"round {r}: router on its own val states, exact {exact:.3f}, per bit error {ham:.3f}")

        X, Y = np.concatenate([X, Xr]), np.concatenate([Y, Yr])
        Xv, Yv = np.concatenate([Xv, Xvr]), np.concatenate([Yv, Yvr])
        model, hist = train_router(X, Y, Xv, Yv, epochs=args.epochs)
        print(f"round {r}: {len(X)} train rows, best val bce {min(hist):.4f}")

    exact, ham = mask_accuracy(model, Xv, Yv)
    print(f"final val mask exact match {exact:.3f}, per bit error {ham:.3f}")

    save_router(model, Path(args.out))
    print("saved", args.out)
