import argparse
import os
from glob import glob
from pathlib import Path

import pandas as pd
import yaml

from apr.config import ROOT, load_yaml

# for every attribute keep the finetuned run with the best val acc (test is not looked at)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="adapters_ft.yaml")
    ap.add_argument("--min-rows", type=int, default=1000)
    args = ap.parse_args()

    res_dir = ROOT / "Generated_Data" / "results"
    all_dfs = []
    for p in sorted(glob(str(res_dir / "finetune_results*.csv"))):
        df = pd.read_csv(p)
        # first run did not save these columns
        if "model_dir" not in df.columns:
            df["model_dir"] = [str(ROOT / "Generated_Data" / "models" / "finetuned" / a) for a in df.attribute]
            df["data_dir"] = str(ROOT / "Generated_Data" / "crops")
        df["file"] = Path(p).name
        all_dfs.append(df)
    df = pd.concat(all_dfs, ignore_index=True)
    # skip tiny check runs
    df = df[df.train_rows > args.min_rows]

    old = load_yaml("adapters.yaml")
    cfg = {"base_model": old["base_model"], "yolo": old["yolo"],
           "pedestrian_behavior": {}, "scene_context": {}, "crops": {}}
    for group in ["pedestrian_behavior", "scene_context"]:
        for attr in old[group]:
            d = df[df.attribute == attr]
            if len(d) == 0:
                cfg[group][attr] = old[group][attr]
                print(attr, "no finetuned run, keeping old adapter")
                continue
            best = d.sort_values("new_best_val_acc", ascending=False).iloc[0]
            cfg[group][attr] = os.path.relpath(best.model_dir, ROOT)
            cfg["crops"][attr] = os.path.relpath(best.data_dir, ROOT)
            print(f"{attr:14s} picked {best.file} val {best.new_best_val_acc:.3f} test {best.new_test_acc:.3f} "
                  f"(other runs val: {list(d.new_best_val_acc.round(3))})")

    with open(ROOT / "configs" / args.out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print("saved", ROOT / "configs" / args.out)
