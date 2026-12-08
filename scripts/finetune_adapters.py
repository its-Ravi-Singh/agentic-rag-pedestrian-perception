import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import transforms
from transformers import AutoImageProcessor, ViTForImageClassification, get_cosine_schedule_with_warmup

from apr.config import ROOT, load_adapters, load_yaml
from apr.perception.backbone import AdapterBank
from apr.utils import get_device

p_behave = ["action", "look", "cross", "occlusion"]
s_context = ["ped_density", "weather", "time_of_day", "road_presence"]


class CropSet(torch.utils.data.Dataset):
    def __init__(self, data_dir, paths, labels, tf):
        self.data_dir = data_dir
        self.paths = paths
        self.labels = labels
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.data_dir / self.paths[i]).convert("RGB")
        return self.tf(img), self.labels[i]


def get_rows(data_dir, split_name, attr, label2id, max_rows):
    if attr in p_behave:
        df = pd.read_csv(data_dir / (split_name + "_peds.csv"), dtype={"video_id": str, "track_id": str})
        key = "track_id"
    else:
        df = pd.read_csv(data_dir / (split_name + "_frames.csv"), dtype={"video_id": str})
        key = None
    # drop rows with no label for this attribute
    df = df[df[attr].isin(list(label2id.keys()))].reset_index(drop=True)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(max_rows, random_state=0).reset_index(drop=True)
    y = np.array([label2id[v] for v in df[attr]])
    if key is None:
        keys = list(df.video_id)
    else:
        keys = list(zip(df.video_id, df.track_id))
    return df, y, keys


def make_tf(train, attr, mean, std):
    if not train:
        return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(mean, std)])
    steps = [transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1)), transforms.RandomHorizontalFlip()]
    # colour is the signal for weather and time of day so only jitter the ped crops
    if attr in p_behave:
        steps.append(transforms.ColorJitter(0.2, 0.2, 0.1))
    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


def build_model(base_name, n_cls, rank):
    vit = ViTForImageClassification.from_pretrained(base_name, num_labels=n_cls, ignore_mismatched_sizes=True)
    # lora on all linear layers of the vit, not only q k v like before
    conf = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.1,
                      target_modules=["query", "key", "value", "dense"], modules_to_save=["classifier"])
    return get_peft_model(vit, conf)


def predict(model, loader, device, old_bank=None, attr=None):
    probs = []
    if model is not None:
        model.eval()
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            if old_bank is not None:
                p, _ = old_bank.predict(attr, x)
            else:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    p = model(pixel_values=x).logits.float().softmax(dim=-1)
            probs.append(p.cpu().numpy())
    return np.concatenate(probs)


def smooth(P, keys, frames, mode):
    # memory over time, only uses past frames of the same ped (or same video for scene)
    if mode == "none":
        return P
    order = np.lexsort((frames, [str(k) for k in keys]))
    out = P.copy()
    mem = {}
    cnt = {}
    for i in order:
        k = keys[i]
        if k not in mem:
            m = P[i]
            c = 0
        elif mode == "ema":
            m = 0.5 * mem[k] + 0.5 * P[i]
            c = 0
        else:
            c = cnt[k]
            m = (mem[k] * c + P[i]) / (c + 1)
        mem[k] = m
        cnt[k] = c + 1
        out[i] = m
    return out


def acc(P, y):
    return float((P.argmax(1) == y).mean())


def best_memory(Pv, yv, kv, fv, Pt, kt, ft):
    # pick the memory mode on val, then apply it to test
    best_mode = "none"
    best = acc(Pv, yv)
    for mode in ["ema", "running mean"]:
        a = acc(smooth(Pv, kv, fv, mode), yv)
        if a > best:
            best_mode = mode
            best = a
    return best_mode, smooth(Pt, kt, ft, best_mode)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--attrs", default=",".join(p_behave + s_context))
    ap.add_argument("--data", default=str(ROOT / "Generated_Data" / "crops"))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--scene-epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "Generated_Data" / "models" / "finetuned"))
    # tag keeps results of different runs apart
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-old", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "Generated_Data" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    base_name = load_yaml("adapters.yaml")["base_model"]
    old_info = load_adapters("pedestrian_behavior")
    old_info.update(load_adapters("scene_context"))
    # old adapters only for comparison on the same test crops
    old_bank = None
    if not args.no_old:
        old_bank = AdapterBank(device=device)
    proc = AutoImageProcessor.from_pretrained(base_name)
    mean = proc.image_mean
    std = proc.image_std
    print("device", device, flush=True)

    all_rows = []
    for attr in args.attrs.split(","):
        t0 = time.time()
        label2id = old_info[attr]["label2id"]
        n_cls = len(label2id)
        tr_df, ytr, _ = get_rows(data_dir, "train", attr, label2id, args.max_rows)
        va_df, yva, kva = get_rows(data_dir, "val", attr, label2id, args.max_rows)
        te_df, yte, kte = get_rows(data_dir, "test", attr, label2id, args.max_rows)
        print(attr, "train", len(tr_df), "val", len(va_df), "test", len(te_df), flush=True)

        tr_set = CropSet(data_dir, list(tr_df.path), ytr, make_tf(True, attr, mean, std))
        va_set = CropSet(data_dir, list(va_df.path), yva, make_tf(False, attr, mean, std))
        te_set = CropSet(data_dir, list(te_df.path), yte, make_tf(False, attr, mean, std))
        tr_load = torch.utils.data.DataLoader(tr_set, batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True)
        va_load = torch.utils.data.DataLoader(va_set, batch_size=128, num_workers=args.workers)
        te_load = torch.utils.data.DataLoader(te_set, batch_size=128, num_workers=args.workers)

        # rare classes get more weight, sqrt so it does not go crazy
        counts = np.bincount(ytr, minlength=n_cls).astype(np.float32)
        w = np.ones(n_cls, dtype=np.float32)
        for c in range(n_cls):
            if counts[c] > 0:
                w[c] = np.sqrt(counts.sum() / (n_cls * counts[c]))
        w = np.clip(w, 0.5, 5.0)
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w).to(device), label_smoothing=0.1)

        model = build_model(base_name, n_cls, args.rank).to(device)
        epochs = args.epochs if attr in p_behave else args.scene_epochs
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
        steps = epochs * len(tr_load)
        sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        best_val = -1.0
        best_state = None
        for ep in range(epochs):
            model.train()
            tot = 0.0
            for x, y in tr_load:
                x = x.to(device)
                y = y.to(device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    loss = loss_fn(model(pixel_values=x).logits.float(), y)
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.item()
            va_acc = acc(predict(model, va_load, device), yva)
            print(f"   {attr} epoch {ep + 1}: loss {tot / max(len(tr_load), 1):.3f} val acc {va_acc:.3f}", flush=True)
            # keep the epoch that is best on val
            if va_acc > best_val:
                best_val = va_acc
                best_state = {}
                for k, v in model.state_dict().items():
                    if "lora_" in k or "classifier" in k:
                        best_state[k] = v.detach().cpu().clone()

        model.load_state_dict(best_state, strict=False)
        model.save_pretrained(out_dir / attr)
        with open(out_dir / attr / "mappings.json", "w") as f:
            json.dump({"label2id": label2id, "id2label": {str(i): l for l, i in label2id.items()}}, f, indent=2)
        with open(out_dir / attr / "train_info.json", "w") as f:
            json.dump({"data": str(data_dir), "lr": args.lr, "epochs": epochs, "rank": args.rank, "best_val": best_val}, f, indent=2)

        new_va = predict(model, va_load, device)
        new_te = predict(model, te_load, device)
        if old_bank is not None:
            old_va = predict(None, va_load, device, old_bank, attr)
            old_te = predict(None, te_load, device, old_bank, attr)
        else:
            # no old adapter run, just reuse new so the code below still works
            old_va = new_va
            old_te = new_te
        np.savez_compressed(res_dir / ("ft_probs_" + attr + args.tag + ".npz"), val=new_va, test=new_te, old_val=old_va, old_test=old_te)

        fva = va_df.frame_id.values
        fte = te_df.frame_id.values
        new_mode, new_mem = best_memory(new_va, yva, kva, fva, new_te, kte, fte)
        old_mode, old_mem = best_memory(old_va, yva, kva, fva, old_te, kte, fte)
        row = {
            "attribute": attr, "train_rows": len(tr_df), "test_rows": len(te_df),
            "old_test_acc": round(acc(old_te, yte), 3), "old_with_memory": round(acc(old_mem, yte), 3),
            "new_best_val_acc": round(best_val, 3), "new_test_acc": round(acc(new_te, yte), 3),
            "new_memory_mode": new_mode, "new_with_memory": round(acc(new_mem, yte), 3),
            "new_macro_f1": round(float(f1_score(yte, new_mem.argmax(1), average="macro")), 3),
            "minutes": round((time.time() - t0) / 60, 1),
            "model_dir": str(out_dir / attr), "data_dir": str(data_dir), "lr": args.lr, "epochs": epochs,
        }
        if old_bank is None:
            row["old_test_acc"] = np.nan
            row["old_with_memory"] = np.nan
        # density label is just the box count, so the count tool is the fair upper bound
        if attr == "ped_density":
            cnt = te_df.num_peds.values
            rule = []
            for c in cnt:
                if c > 7:
                    rule.append(label2id["high_pedestrian_density"])
                elif c >= 4:
                    rule.append(label2id["medium_pedestrian_density"])
                else:
                    rule.append(label2id["low_pedestrian_density"])
            row["count_tool_acc"] = round(float((np.array(rule) == yte).mean()), 3)
        all_rows.append(row)
        print(row, flush=True)
        pd.DataFrame(all_rows).to_csv(res_dir / ("finetune_results" + args.tag + ".csv"), index=False)

        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(all_rows)
    df["old_error_%"] = (100 * (1 - df.old_test_acc)).round(1)
    df["new_error_%"] = (100 * (1 - df.new_with_memory)).round(1)
    print(df.to_string(index=False))
    print("saved", res_dir / ("finetune_results" + args.tag + ".csv"))
