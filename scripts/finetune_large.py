import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from torchvision import transforms
from transformers import AutoModel, CLIPVisionModel, get_cosine_schedule_with_warmup

from apr.config import ROOT
from apr.data.cache import adapter_info, to_ids

# a bigger backbone (dinov2 large or clip large) fine tuned with lora, one question per run
# this is the expert the agent can ask when its own adapter is not sure
# trained on train videos, epoch picked on val, val and test outputs saved for the boost script
# --apply runs a saved model on another dataset's crops (pie), nothing is trained there

BACKBONES = {
    "dino": ("facebook/dinov2-large", ["query", "key", "value", "dense", "fc1", "fc2"],
             ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])),
    "clip": ("openai/clip-vit-large-patch14", ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
             ([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758])),
}
PED = {"action": "crops", "look": "crops", "cross": "crops_ctx", "occlusion": "crops_ctx"}


class Imgs(torch.utils.data.Dataset):
    def __init__(self, root, paths, labels, tf):
        self.root, self.paths, self.labels, self.tf = root, paths, labels, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.root / self.paths[i]).convert("RGB")), self.labels[i]


class Net(torch.nn.Module):
    def __init__(self, kind, n_cls, rank):
        super().__init__()
        name, targets, _ = BACKBONES[kind]
        base = AutoModel.from_pretrained(name) if kind == "dino" else CLIPVisionModel.from_pretrained(name)
        dim = base.config.hidden_size
        conf = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.1, target_modules=targets)
        self.body = get_peft_model(base, conf)
        self.kind = kind
        # dinov2: cls token + mean of patches, clip: its pooled cls token
        self.head = torch.nn.Linear(2 * dim if kind == "dino" else dim, n_cls)

    def forward(self, x):
        out = self.body(pixel_values=x)
        if self.kind == "dino":
            h = out.last_hidden_state
            f = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
        else:
            f = out.pooler_output
        return self.head(f)

    def small_state(self):
        # only the lora weights and the head are trained, the rest comes from the hub
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if "lora_" in k or k.startswith("head.")}


def make_tf(train, attr, mean, std):
    if not train:
        return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(mean, std)])
    steps = [transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1)), transforms.RandomHorizontalFlip()]
    # colour matters for weather and time of day so only jitter the ped crops
    if attr in PED:
        steps.append(transforms.ColorJitter(0.2, 0.2, 0.1))
    steps += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(steps)


def rows_for(gd, split, attr, info):
    # every row is kept so the outputs line up with the crop csv, unlabelled ones get -1
    if attr in PED:
        df = pd.read_csv(gd / PED[attr] / f"{split}_peds.csv", dtype={"video_id": str, "track_id": str})
        root = gd / PED[attr]
    else:
        df = pd.read_csv(gd / "crops" / f"{split}_frames.csv", dtype={"video_id": str})
        root = gd / "crops"
    y = to_ids(attr, df[attr], info)
    if attr in ["action", "look", "cross"]:
        y[df.label.values != "pedestrian"] = -1
    return df, root, y


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out.append(model(x.to(dev, non_blocking=True)).float().softmax(1).cpu().numpy())
    return np.concatenate(out)


def save_probs(path, df, attr, fs, P):
    keys = {"video_id": df.video_id.values, "frame_id": df.frame_id.values}
    if attr in PED:
        keys["track_id"] = df.track_id.values
    np.savez(path, **keys, **{f"p_{attr}_{fs}": P.astype(np.float32)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--attr", required=True)
    ap.add_argument("--backbone", default="dino")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "Generated_Data" / "results_large"))
    # apply mode: folder with test_peds.csv / test_frames.csv of another dataset, and its context crops
    ap.add_argument("--apply-data", default=None)
    ap.add_argument("--apply-ctx", default=None)
    ap.add_argument("--apply-name", default="pie")
    args = ap.parse_args()

    dev = "cuda"
    attr, kind = args.attr, args.backbone
    fs = "ft" + kind
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = adapter_info()
    n_cls = len(info[attr]["id2label"])
    mean, std = BACKBONES[kind][2]
    test_tf = make_tf(False, attr, mean, std)
    print(torch.cuda.get_device_name(0), attr, kind, flush=True)

    if args.apply_data:
        model = Net(kind, n_cls, args.rank).to(dev)
        model.load_state_dict(torch.load(out_dir / f"{fs}_{attr}.pt"), strict=False)
        data = Path(args.apply_data)
        if attr in PED:
            df = pd.read_csv(data / "test_peds.csv", dtype={"video_id": str, "track_id": str})
            root = Path(args.apply_ctx) if PED[attr] == "crops_ctx" else data
        else:
            df = pd.read_csv(data / "test_frames.csv", dtype={"video_id": str})
            root = data
        dl = torch.utils.data.DataLoader(Imgs(root, list(df.path), np.zeros(len(df), dtype=int), test_tf),
                                         batch_size=128, num_workers=args.workers)
        save_probs(out_dir / f"{fs}_{attr}_{args.apply_name}_{'ped' if attr in PED else 'scene'}.npz", df, attr, fs,
                   predict(model, dl, dev))
        print("saved", args.apply_name, attr, flush=True)
        raise SystemExit

    gd = ROOT / "Generated_Data"
    sets = {s: rows_for(gd, s, attr, info) for s in ["train", "val", "test"]}
    tr_df, tr_root, ytr = sets["train"]
    ok = ytr >= 0
    print(attr, "train rows", int(ok.sum()), "val", int((sets["val"][2] >= 0).sum()), "test", int((sets["test"][2] >= 0).sum()), flush=True)
    tr_load = torch.utils.data.DataLoader(
        Imgs(tr_root, list(tr_df.path[ok]), ytr[ok], make_tf(True, attr, mean, std)),
        batch_size=args.bs, shuffle=True, num_workers=args.workers, drop_last=True, pin_memory=True)
    ev_load = {s: torch.utils.data.DataLoader(Imgs(r, list(d.path), y, test_tf), batch_size=128, num_workers=args.workers)
               for s, (d, r, y) in sets.items() if s != "train"}

    # rare classes get more weight, sqrt so it does not blow up
    counts = np.bincount(ytr[ok], minlength=n_cls).astype(np.float32)
    w = np.clip(np.sqrt(counts.sum() / (n_cls * np.maximum(counts, 1))), 0.5, 5.0)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, device=dev), label_smoothing=0.1)

    model = Net(kind, n_cls, args.rank).to(dev)
    epochs = args.epochs or (3 if attr in PED else 6)
    lora = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head.")]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = epochs * len(tr_load)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    scaler = torch.amp.GradScaler("cuda")

    yva = sets["val"][2]
    best, best_state, t0 = -1.0, None, time.time()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y in tr_load:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = loss_fn(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        pv = predict(model, ev_load["val"], dev)
        va = float((pv[yva >= 0].argmax(1) == yva[yva >= 0]).mean())
        print(f"  epoch {ep + 1}: loss {tot / len(tr_load):.3f} val {va:.3f} ({(time.time() - t0) / 60:.0f} min)", flush=True)
        # keep the epoch that is best on val
        if va > best:
            best, best_state = va, model.small_state()

    model.load_state_dict(best_state, strict=False)
    torch.save(best_state, out_dir / f"{fs}_{attr}.pt")
    res = {"attr": attr, "backbone": kind, "epochs": epochs, "lr": args.lr, "val_acc": best}
    kind_name = "ped" if attr in PED else "scene"
    for s in ["val", "test"]:
        d, _, y = sets[s]
        t1 = time.time()
        P = predict(model, ev_load[s], dev)
        if s == "test":
            # throughput on this gpu, batch 128, so the cost of asking the expert can be counted
            res["ms_per_image"] = 1000 * (time.time() - t1) / len(d)
            res["test_acc"] = float((P[y >= 0].argmax(1) == y[y >= 0]).mean())
        save_probs(out_dir / f"{fs}_{attr}_{s}_{kind_name}.npz", d, attr, fs, P)
    with open(out_dir / f"{fs}_{attr}.json", "w") as f:
        json.dump(res, f, indent=2)
    print(res, flush=True)
