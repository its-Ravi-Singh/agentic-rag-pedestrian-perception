import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from apr.config import ROOT, load_adapters


def eval_group(cache_dir, split, kind, group):
    # string concat paths
    meta_path = str(cache_dir) + "/jaad_" + split + "_" + kind + "_meta.csv"
    meta_df = pd.read_csv(meta_path)
    
    arr_path = str(cache_dir) + "/jaad_" + split + "_" + kind + ".npz"
    arr = np.load(arr_path)

    all_rows = []
    adapters_dict = load_adapters(group)
    
    for adp_name in adapters_dict:
        info = adapters_dict[adp_name]
        
        # some dont have labels so filter them
        valid_mask = meta_df[adp_name].notnull()
        if adp_name in ["action", "look", "cross"]:
            valid_mask = valid_mask & (meta_df["label"] == "pedestrian")
        y_gt = meta_df[adp_name][valid_mask].values

        pred_idx = arr["p_" + adp_name].argmax(axis=1)
        pred_idx = pred_idx[valid_mask]
        
        # map back to strings
        y_pred = []
        for p in pred_idx:
            val = info["id2label"][p]
            y_pred.append(val)
        y_pred = np.array(y_pred)

        # find unique classes to avoid sklearn zero div errors
        # doing it with lists instead of sets logic
        u_true = list(set(y_gt))
        u_pred = list(set(y_pred))
        combined = list(set(u_true + u_pred))
        
        my_classes = []
        for c in info["id2label"].values():
            if c in combined:
                my_classes.append(c)
                
        rec_scores = recall_score(y_gt, y_pred, labels=my_classes, average=None, zero_division=0)

        # build the recall string manually
        r_str = ""
        for i in range(len(my_classes)):
            c_name = my_classes[i]
            r_val = rec_scores[i]
            r_str += str(c_name) + "=" + str(round(r_val, 2))
            
            # add comma if not last
            if i != len(my_classes) - 1:
                r_str += ", "

        acc = accuracy_score(y_gt, y_pred)
        macro = f1_score(y_gt, y_pred, labels=my_classes, average="macro", zero_division=0)
        ms = arr["ms_" + adp_name].mean()
        
        row_data = {
            "attribute": adp_name,
            "n": int(valid_mask.sum()),
            "accuracy": acc,
            "macro_f1": macro,
            "per_class_recall": r_str,
            "ms_per_img": ms,
        }
        all_rows.append(row_data)
        
    return all_rows


def main(split_val, cache_folder):
    rows_p = eval_group(cache_folder, split_val, "ped", "pedestrian_behavior")
    rows_s = eval_group(cache_folder, split_val, "scene", "scene_context")
    
    # just loop and append to combine
    all_res = []
    for r in rows_p:
        all_res.append(r)
    for r in rows_s:
        all_res.append(r)
        
    out_df = pd.DataFrame(all_res)

    # round directly instead of lambda formatting
    out_df["accuracy"] = out_df["accuracy"].round(3)
    out_df["macro_f1"] = out_df["macro_f1"].round(3)
    out_df["ms_per_img"] = out_df["ms_per_img"].round(3)

    pd.set_option("display.width", 200)
    print(out_df.to_string(index=False))

    out_folder = ROOT / "Generated_Data" / "results"
    out_folder.mkdir(parents=True, exist_ok=True)
    
    save_path = str(out_folder) + "/baseline_" + split_val + ".csv"
    out_df.to_csv(save_path, index=False)
    print("saved", save_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    
    # string concat for path so it parses right
    p.add_argument("--cache", default=str(ROOT) + "/Generated_Data/cache")
    args = p.parse_args()
    
    c_dir = Path(args.cache)
    main(args.split, c_dir)
