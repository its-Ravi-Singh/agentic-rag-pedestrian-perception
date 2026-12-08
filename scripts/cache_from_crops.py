import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from apr.config import ROOT, load_yaml
from apr.perception.backbone import AdapterBank

# same output as cache_features.py but reads the saved crops,
# so the finetuned adapters see the same kind of images they were trained on

p_behave = ["action", "look", "cross", "occlusion"]
s_context = ["ped_density", "weather", "time_of_day", "road_presence"]


def sync_gpu(dev):
    if "cuda" in str(dev):
        torch.cuda.synchronize()
    if "mps" in str(dev):
        torch.mps.synchronize()


def load_imgs(data_dir, paths, tf, device):
    imgs = []
    for p in paths:
        imgs.append(tf(Image.open(data_dir / p).convert("RGB")))
    return torch.stack(imgs).to(device)


def run_one(bank, name, x):
    sync_gpu(bank.device)
    start_t = time.time()
    p, _ = bank.predict(name, x)
    sync_gpu(bank.device)
    return p.cpu().numpy(), ((time.time() - start_t) * 1000) / len(x)


def run_cls(bank, x):
    # plain vit pass with no adapter, the router reads this
    sync_gpu(bank.device)
    start_t = time.time()
    with torch.no_grad():
        with bank.model.disable_adapter():
            feats = bank.model(pixel_values=x).logits
    sync_gpu(bank.device)
    return feats.cpu().numpy().astype(np.float16), ((time.time() - start_t) * 1000) / len(x)


def density_tool(n, label2id):
    # density label is just the box count, so count instead of running an adapter
    p = np.zeros((1, len(label2id)), dtype=np.float32)
    if n > 7:
        p[0, label2id["high_pedestrian_density"]] = 1.0
    elif n >= 4:
        p[0, label2id["medium_pedestrian_density"]] = 1.0
    else:
        p[0, label2id["low_pedestrian_density"]] = 1.0
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="adapters_ft.yaml")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--density-tool", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None)
    # train crops are every 3rd frame, 6 keeps the router train set close to the old cache (stride 5)
    ap.add_argument("--train-stride", type=int, default=1)
    ap.add_argument("--data", default=str(ROOT / "Generated_Data" / "crops"))
    ap.add_argument("--out", default=str(ROOT / "Generated_Data" / "cache_ft"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bank = AdapterBank(config=args.config)
    cfg = load_yaml(args.config)
    base_dir = Path(args.data).resolve()
    crop_dirs = {}
    for n in p_behave:
        crop_dirs[n] = (ROOT / cfg.get("crops", {}).get(n, args.data)).resolve()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(bank.processor.image_mean, bank.processor.image_std)])
    dens_l2i = bank.all_adapters["ped_density"]["label2id"]

    # warm up the gpu so the first times are not huge
    dummy = torch.zeros((2, 3, 224, 224)).to(bank.device)
    run_cls(bank, dummy)
    for n in p_behave + s_context:
        run_one(bank, n, dummy)

    for split_name in args.splits.split(","):
        peds = pd.read_csv(base_dir / (split_name + "_peds.csv"), dtype={"video_id": str, "track_id": str})
        frames = pd.read_csv(base_dir / (split_name + "_frames.csv"), dtype={"video_id": str})
        if split_name == "train":
            frames = frames[frames.frame_id % args.train_stride == 0]
        if args.max_frames is not None:
            frames = frames.head(args.max_frames)

        # crops for each adapter can come from a different folder (bigger pad)
        ped_paths = {}
        for n in p_behave:
            other = pd.read_csv(crop_dirs[n] / (split_name + "_peds.csv"), dtype={"video_id": str, "track_id": str})
            same = (other.video_id.values == peds.video_id.values).all() and (other.track_id.values == peds.track_id.values).all()
            if not same:
                raise SystemExit("crop folders do not line up for " + n)
            ped_paths[n] = list(other.path)

        rows_of = {}
        for i, key in enumerate(zip(peds.video_id, peds.frame_id)):
            rows_of.setdefault(key, []).append(i)

        ped_m = []
        scene_m = []
        p_arrays = {"cls": []}
        s_arrays = {"cls": [], "ms_cls": []}
        for n in p_behave:
            p_arrays["p_" + n] = []
            p_arrays["ms_" + n] = []
        for n in s_context:
            s_arrays["p_" + n] = []
            s_arrays["ms_" + n] = []

        count = 0
        for _, fr in frames.iterrows():
            # scene adapters on the whole frame
            x = load_imgs(base_dir, [fr.path], tf, bank.device)
            cls_out, ms_cls = run_cls(bank, x)
            scene_m.append({"video_id": fr.video_id, "frame_id": fr.frame_id, "split": split_name,
                            "num_peds": fr.num_peds, "ped_density": fr.ped_density, "weather": fr.weather,
                            "time_of_day": fr.time_of_day, "road_presence": fr.road_presence})
            s_arrays["cls"].append(cls_out)
            s_arrays["ms_cls"].append([ms_cls])
            for n in s_context:
                if n == "ped_density" and args.density_tool:
                    start_t = time.time()
                    p = density_tool(fr.num_peds, dens_l2i)
                    ms = (time.time() - start_t) * 1000
                else:
                    p, ms = run_one(bank, n, x)
                s_arrays["p_" + n].append(p)
                s_arrays["ms_" + n].append([ms])

            # behaviour adapters on all peds of this frame at once
            idx = rows_of.get((fr.video_id, fr.frame_id), [])
            if len(idx) > 0:
                xb = load_imgs(base_dir, list(peds.path.values[idx]), tf, bank.device)
                p_cls, _ = run_cls(bank, xb)
                p_arrays["cls"].append(p_cls)
                for n in p_behave:
                    if crop_dirs[n] == base_dir:
                        xn = xb
                    else:
                        xn = load_imgs(crop_dirs[n], [ped_paths[n][i] for i in idx], tf, bank.device)
                    p, ms = run_one(bank, n, xn)
                    p_arrays["p_" + n].append(p)
                    p_arrays["ms_" + n].append([ms] * len(idx))
                for i in idx:
                    r = peds.iloc[i]
                    row = {"video_id": r.video_id, "frame_id": r.frame_id, "split": split_name,
                           "track_id": r.track_id, "label": r.label, "num_peds": len(idx)}
                    for n in p_behave:
                        row[n] = r[n]
                    ped_m.append(row)

            count += 1
            if count % 1000 == 0:
                print("done", count, "/", len(frames), split_name, flush=True)

        pd.DataFrame(ped_m).to_csv(out_dir / ("jaad_" + split_name + "_ped_meta.csv"), index=False)
        np_dict = {}
        for k in p_arrays:
            np_dict[k] = np.concatenate(p_arrays[k])
        np.savez_compressed(out_dir / ("jaad_" + split_name + "_ped.npz"), **np_dict)
        pd.DataFrame(scene_m).to_csv(out_dir / ("jaad_" + split_name + "_scene_meta.csv"), index=False)
        np_dict = {}
        for k in s_arrays:
            np_dict[k] = np.concatenate(s_arrays[k])
        np.savez_compressed(out_dir / ("jaad_" + split_name + "_scene.npz"), **np_dict)
        print("saved", split_name, len(ped_m), "peds", len(scene_m), "frames", flush=True)
