import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoModel, CLIPVisionModelWithProjection

from apr.config import ROOT
from apr.data.cache import adapter_info, to_ids

# checks if a bigger frozen model can be a second opinion for our adapters
# features from clip and dinov2 on the same saved crops, then one linear layer per question
# linear layer trained on train videos, weight decay picked on val, test only for the table

MODELS = {
    "clip": "openai/clip-vit-large-patch14",
    "dino": "facebook/dinov2-large",
}
MEAN_STD = {
    "clip": ([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758]),
    "dino": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
}
PED = {"action": "crops", "look": "crops", "cross": "crops_ctx", "occlusion": "crops_ctx"}
SCENE = ["weather", "time_of_day", "road_presence"]
# crops are squashed to 224 x 224, the top third is about head and shoulders
# look gets one more feature set with this zoomed head view added
HEAD_TOP = 0.33


def kinds_of(n, fs):
    # which image views a feature set uses, "clip+dino@head" = both models on the crop and on the head
    return [PED.get(n, "frames")] + (["head"] if fs.endswith("@head") else [])


def models_of(fs):
    return fs.split("@")[0].split("+")


class Imgs(Dataset):
    def __init__(self, root, paths, tf, top=None):
        self.root, self.paths, self.tf, self.top = root, paths, tf, top

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.root / self.paths[i]).convert("RGB")
        if self.top:
            img = img.crop((0, 0, img.width, max(1, int(img.height * self.top))))
        return self.tf(img)


def load_model(name, dev):
    if name == "clip":
        m = CLIPVisionModelWithProjection.from_pretrained(MODELS[name], torch_dtype=torch.float16)
    else:
        m = AutoModel.from_pretrained(MODELS[name], torch_dtype=torch.float16)
    return m.to(dev).eval()


@torch.no_grad()
def embed(model, name, root, paths, dev, workers, top=None):
    mean, std = MEAN_STD[name]
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(mean, std)])
    dl = DataLoader(Imgs(root, paths, tf, top), batch_size=256, num_workers=workers, pin_memory=True)
    out = []
    for x in dl:
        x = x.to(dev, non_blocking=True).half()
        if name == "clip":
            f = model(pixel_values=x).image_embeds
        else:
            h = model(pixel_values=x).last_hidden_state
            # cls token and the mean of the patches, like the dinov2 paper does for linear probes
            f = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
        out.append(f.float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def train_probe(Xtr, ytr, Xva, yva, n_cls, dev):
    # plain logistic regression on the gpu, weight decay picked on val
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-4

    def t(a):
        return torch.tensor((a - mu) / sd, dtype=torch.float32, device=dev)

    Xt, Xv = t(Xtr), t(Xva)
    yt = torch.tensor(ytr, device=dev)
    best = None
    for wd in [1e-4, 1e-3, 1e-2, 1e-1]:
        torch.manual_seed(0)
        lin = torch.nn.Linear(Xt.shape[1], n_cls).to(dev)
        opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=wd)
        for ep in range(30):
            perm = torch.randperm(len(Xt), device=dev)
            for i in range(0, len(Xt), 1024):
                b = perm[i:i + 1024]
                loss = torch.nn.functional.cross_entropy(lin(Xt[b]), yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            acc = float((lin(Xv).argmax(1).cpu().numpy() == yva).mean())
        if best is None or acc > best[0]:
            best = (acc, wd, lin)
    acc, wd, lin = best

    def prob(X):
        return torch.softmax(lin(t(X)), 1).detach().cpu().numpy()

    keep = {"state": {k: v.cpu() for k, v in lin.state_dict().items()}, "mu": mu, "sd": sd, "n_cls": n_cls}
    return acc, wd, prob, keep


def apply_probe(keep, X, dev):
    lin = torch.nn.Linear(X.shape[1], keep["n_cls"]).to(dev)
    lin.load_state_dict(keep["state"])
    x = torch.tensor((X - keep["mu"]) / keep["sd"], dtype=torch.float32, device=dev)
    with torch.no_grad():
        return torch.softmax(lin(x), 1).cpu().numpy()


def run_apply(args, names, dev):
    # same features and saved linear layers on a new dataset (for example pie), nothing is trained here
    data, ctx_dir = Path(args.apply_data), Path(args.apply_ctx)
    frames = pd.read_csv(data / "test_frames.csv", dtype={"video_id": str})
    peds = pd.read_csv(data / "test_peds.csv", dtype={"video_id": str, "track_id": str})
    weights = torch.load(Path(args.out) / "probe_weights.pt", weights_only=False)
    F = {}
    for name in names:
        model = load_model(name, dev)
        for kind, root, paths, top in [("frames", data, frames.path, None), ("crops", data, peds.path, None),
                                       ("crops_ctx", ctx_dir, peds.path, None), ("head", data, peds.path, HEAD_TOP)]:
            t0 = time.time()
            F[(name, kind)] = embed(model, name, root, list(paths), dev, args.workers, top).astype(np.float32)
            print(f"{args.apply_name} {name} {kind}: {len(paths)} images in {time.time() - t0:.0f} s", flush=True)
        del model
        torch.cuda.empty_cache()
    ped_out = {"video_id": peds.video_id.values, "frame_id": peds.frame_id.values, "track_id": peds.track_id.values}
    sc_out = {"video_id": frames.video_id.values, "frame_id": frames.frame_id.values}
    for (n, fs), keep in weights.items():
        X = np.concatenate([F[(m, k)] for m in models_of(fs) for k in kinds_of(n, fs)], 1)
        (ped_out if n in PED else sc_out)[f"p_{n}_{fs}"] = apply_probe(keep, X, dev).astype(np.float32)
    np.savez(Path(args.out) / f"probe_{args.apply_name}_ped.npz", **ped_out)
    np.savez(Path(args.out) / f"probe_{args.apply_name}_scene.npz", **sc_out)
    print("saved probe outputs for", args.apply_name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="clip,dino")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--feats", default=str(ROOT / "Generated_Data" / "probe_feats"))
    ap.add_argument("--out", default=str(ROOT / "Generated_Data" / "results_probe"))
    # apply mode: run the saved probes on another dataset's crops
    ap.add_argument("--apply-data", default=None)
    ap.add_argument("--apply-ctx", default=None)
    ap.add_argument("--apply-name", default="pie")
    args = ap.parse_args()

    dev = "cuda"
    feat_dir, out_dir = Path(args.feats), Path(args.out)
    feat_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = adapter_info()
    if args.apply_data:
        run_apply(args, args.models.split(","), dev)
        raise SystemExit
    gd = ROOT / "Generated_Data"
    splits = ["train", "val", "test"]
    frames = {s: pd.read_csv(gd / "crops" / f"{s}_frames.csv", dtype={"video_id": str}) for s in splits}
    peds = {s: pd.read_csv(gd / "crops" / f"{s}_peds.csv", dtype={"video_id": str, "track_id": str}) for s in splits}
    ctx = {s: pd.read_csv(gd / "crops_ctx" / f"{s}_peds.csv", dtype={"video_id": str, "track_id": str}) for s in splits}
    for s in splits:
        assert (peds[s].track_id.values == ctx[s].track_id.values).all(), "crop folders do not line up"

    # features first, saved so the probes can be redone without the gpu part
    names = args.models.split(",")
    for name in names:
        model = None
        for s in splits:
            jobs = {"frames": (gd / "crops", frames[s].path, None), "crops": (gd / "crops", peds[s].path, None),
                    "crops_ctx": (gd / "crops_ctx", ctx[s].path, None), "head": (gd / "crops", peds[s].path, HEAD_TOP)}
            for kind, (root, paths, top) in jobs.items():
                f = feat_dir / f"{name}_{s}_{kind}.npy"
                if f.exists():
                    continue
                if model is None:
                    model = load_model(name, dev)
                t0 = time.time()
                np.save(f, embed(model, name, root, list(paths), dev, args.workers, top))
                print(f"{name} {s} {kind}: {len(paths)} images in {time.time() - t0:.0f} s", flush=True)
        del model
        torch.cuda.empty_cache()

    # then one linear layer per question and feature set
    sets = names + (["+".join(names)] if len(names) > 1 else [])
    rows, saved, weights = [], {s: {} for s in ["val", "test"]}, {}

    def feats(fs, s, n):
        return np.concatenate([np.load(feat_dir / f"{m}_{s}_{k}.npy").astype(np.float32)
                               for m in models_of(fs) for k in kinds_of(n, fs)], 1)

    for n in list(PED) + SCENE:
        table = peds if n in PED else frames
        y = {s: to_ids(n, table[s][n], info) for s in splits}
        if n in ["action", "look", "cross"]:
            for s in splits:
                y[s][table[s].label.values != "pedestrian"] = -1
        n_cls = len(info[n]["id2label"])
        n_sets = sets + ([sets[-1] + "@head"] if n == "look" else [])
        for fs in n_sets:
            X = {s: feats(fs, s, n) for s in splits}
            tr, va, te = (y[s] >= 0 for s in splits)
            acc_v, wd, prob, keep = train_probe(X["train"][tr], y["train"][tr], X["val"][va], y["val"][va], n_cls, dev)
            weights[(n, fs)] = keep
            pv, pt = prob(X["val"]), prob(X["test"])
            acc_t = float((pt[te].argmax(1) == y["test"][te]).mean())
            rows.append({"attr": n, "features": fs, "wd": wd, "val_acc": acc_v, "test_acc": acc_t})
            print(f"{n:14s} {fs:10s} wd={wd:g} val {acc_v:.3f} test {acc_t:.3f}", flush=True)
            saved["val"][f"p_{n}_{fs}"] = pv.astype(np.float32)
            saved["test"][f"p_{n}_{fs}"] = pt.astype(np.float32)

    # probs with their keys so the boost script can join them to the cache rows
    for s in ["val", "test"]:
        ped_keys = {"video_id": peds[s].video_id.values, "frame_id": peds[s].frame_id.values,
                    "track_id": peds[s].track_id.values}
        sc_keys = {"video_id": frames[s].video_id.values, "frame_id": frames[s].frame_id.values}
        np.savez(out_dir / f"probe_{s}_ped.npz", **ped_keys,
                 **{k: v for k, v in saved[s].items() if any(k.startswith(f"p_{n}_") for n in PED)})
        np.savez(out_dir / f"probe_{s}_scene.npz", **sc_keys,
                 **{k: v for k, v in saved[s].items() if any(k.startswith(f"p_{n}_") for n in SCENE)})
    pd.DataFrame(rows).to_csv(out_dir / "probe_results.csv", index=False)
    torch.save(weights, out_dir / "probe_weights.pt")
    print("saved", out_dir)
