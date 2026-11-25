import argparse
from pathlib import Path

from apr.config import ROOT
from apr.data.cache import ALL, load_frames, stack
from apr.perception.calibration import ece, fit_temp, save_temps, scale

# one temperature per adapter on val, adapters are way overconfident

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "Generated_Data" / "cache"))
    ap.add_argument("--out", default=str(ROOT / "Generated_Data" / "results" / "temps.json"))
    args = ap.parse_args()

    frames = load_frames("val", Path(args.cache))
    temps = {}
    print(f"{'adapter':15s} {'T':>5s} {'ece before':>11s} {'ece after':>10s}")
    for n in ALL:
        p, y = stack(frames, n)
        if (y >= 0).sum() == 0:
            continue
        t = fit_temp(p, y)
        temps[n] = t
        print(f"{n:15s} {t:5.2f} {ece(p, y):11.3f} {ece(scale(p, t), y):10.3f}")

    save_temps(temps, args.out)
    print("saved", args.out)
