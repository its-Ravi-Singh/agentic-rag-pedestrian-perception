import argparse
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

from apr.agent.router import load_router
from apr.config import ROOT, load_yaml
from apr.data.cache import ALL, PB, adapter_info
from apr.perception.backbone import AdapterBank
from apr.perception.calibration import load_temps

sys.path.insert(0, str(Path(__file__).parent))
import demo_video as dv  # noqa: E402
from cache_from_crops import density_tool, run_cls, run_one  # noqa: E402

# waits for uploaded videos and runs everything on them:
# yolo boxes -> simple tracker -> adapters every 5th frame -> agent -> video of what it did

YOLO_LABELS = {0: "pedestrian", 1: "pedestrian", 2: "people"}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def near(a, b):
    # centre distance compared to box height, 1 = same spot
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    h = max(a[3] - a[1], b[3] - b[1], 1.0)
    d = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5 / h
    return max(0.0, 1.0 - d)


class Tracker:
    # keeps the same id for a person across frames by box overlap,
    # then by how close the centres are if yolo missed a few frames
    def __init__(self, thr=0.15, max_miss=45):
        self.thr = thr
        self.max_miss = max_miss
        self.tracks = {}
        self.next = 1

    def match(self, boxes, score, thr, assign, used):
        pairs = sorted([(score(b, t[0]), i, tid) for i, b in enumerate(boxes) for tid, t in self.tracks.items()], reverse=True)
        for v, i, tid in pairs:
            if v < thr:
                break
            if i in assign or tid in used:
                continue
            assign[i] = tid
            used.add(tid)

    def update(self, boxes, fi):
        assign, used = {}, set()
        self.match(boxes, iou, self.thr, assign, used)
        self.match(boxes, near, 0.5, assign, used)
        for i, b in enumerate(boxes):
            if i not in assign:
                assign[i] = f"p{self.next}"
                self.next += 1
            self.tracks[assign[i]] = (b, fi)
        self.tracks = {k: v for k, v in self.tracks.items() if fi - v[1] <= self.max_miss}
        return [assign[i] for i in range(len(boxes))]


def crop(frame, box, pad):
    # same padding and resize as extract_crops.py
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    nx1, ny1 = int(max(0, x1 - pad * bw)), int(max(0, y1 - pad * bh))
    nx2, ny2 = int(min(w, x2 + pad * bw)), int(min(h, y2 + pad * bh))
    if nx2 <= nx1 or ny2 <= ny1:
        nx1, ny1, nx2, ny2 = 0, 0, 2, 2
    return cv2.resize(frame[ny1:ny2, nx1:nx2], (224, 224), interpolation=cv2.INTER_AREA)


def to_tensor(imgs, tf, device):
    return torch.stack([tf(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))) for im in imgs]).to(device)


def process(jid, in_path, out_dir, m, args):
    log = open(out_dir / f"{jid}.log", "a")

    def say(t):
        log.write(t + "\n")
        log.flush()
        print(jid, t, flush=True)

    cap = cv2.VideoCapture(str(in_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n_all = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frames = int(min(n_all if n_all > 0 else 10 ** 9, args.max_seconds * fps))
    say(f"got the video: {n_all} frames at {fps:.0f} fps, using the first {max_frames}")

    tracker = Tracker()
    rows, frames = [], []
    fi = 0
    t0 = time.time()
    while fi < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        res = m["yolo"].predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False, device=m["yolo_dev"])[0]
        boxes, labels = [], []
        for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)):
            boxes.append([float(x) for x in b])
            labels.append(YOLO_LABELS.get(int(c), "people"))
        ids = tracker.update(boxes, fi)
        for b, l, t in zip(boxes, labels, ids):
            rows.append({"frame_id": fi, "track_id": t, "label": l,
                         "bbox_xtl": b[0], "bbox_ytl": b[1], "bbox_xbr": b[2], "bbox_ybr": b[3]})

        # every 5th frame the agent gets a decision, like in our test set
        if fi % 5 == 0:
            frames.append(features(frame, fi, boxes, labels, ids, jid, m))
        if fi % 30 == 0:
            say(f"working: frame {fi} of {max_frames}, {len(frames)} decisions so far")
        fi += 1
    cap.release()
    say(f"detection and adapters done in {time.time() - t0:.0f} s")

    cls_ms = float(np.mean([f["ms_cls"] for f in frames])) if frames else 0.0
    recs = dv.run_agent_on(frames, m["router"], m["temps"], m["settings"], cls_ms)
    say("agent done, drawing the video")
    ann = pd.DataFrame(rows, columns=["frame_id", "track_id", "label", "bbox_xtl", "bbox_ytl", "bbox_xbr", "bbox_ybr"])
    summary = dv.render_clip(Path(in_path).stem, recs, ann, m["names"], m["settings"], out_dir / f"{jid}_out.mp4",
                             max_frames=fi, video_path=in_path, live=True, hw=m["hw"])
    summary["people_seen"] = int(ann.track_id.nunique()) if len(ann) else 0
    summary["hw"] = m["hw"]
    with open(out_dir / f"{jid}.json", "w") as f:
        json.dump(summary, f)
    say(f"done in {time.time() - t0:.0f} s")
    (out_dir / f"{jid}.done").touch()


def features(frame, fi, boxes, labels, ids, name, m):
    # same as one row of the cache: [CLS], every adapter's answer and its time
    bank, tf = m["bank"], m["tf"]
    small = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
    x = to_tensor([small], tf, bank.device)
    cls_out, ms_cls = run_cls(bank, x)
    f = {"video": name, "frame": fi, "cls": cls_out[0].astype(np.float32), "tracks": list(ids),
         "is_ped": np.array([l == "pedestrian" for l in labels], dtype=bool),
         "probs": {}, "y": {}, "ms": {}, "ms_cls": ms_cls}
    for n in ["weather", "time_of_day", "road_presence"]:
        f["probs"][n], f["ms"][n] = run_one(bank, n, x)
    start_t = time.time()
    f["probs"]["ped_density"] = density_tool(len(boxes), m["dens_l2i"])
    f["ms"]["ped_density"] = (time.time() - start_t) * 1000
    for n in PB:
        if boxes:
            xb = to_tensor([crop(frame, b, m["pads"][n]) for b in boxes], tf, bank.device)
            f["probs"][n], f["ms"][n] = run_one(bank, n, xb)
        else:
            f["probs"][n] = np.zeros((0, len(m["names"][n])), dtype=np.float32)
            f["ms"][n] = 0.0
    for n in ALL:
        f["y"][n] = np.full(len(f["probs"][n]), -1)
    return f


def load_models(config="adapters_ft.yaml", results=str(ROOT / "Generated_Data" / "results_ft")):
    # yolo, adapters, router and temps, loaded once
    bank = AdapterBank(config=config)
    cfg = load_yaml(config)
    info = adapter_info()
    res_dir = Path(results)
    model, _ = load_router(res_dir / "router.pt")
    if torch.cuda.is_available():
        dev, hw = 0, torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        dev, hw = "mps", "this laptop (Apple GPU)"
    else:
        dev, hw = "cpu", "CPU"
    m = {
        "bank": bank, "yolo": YOLO(str(ROOT / "Best_Model_Configs" / "yolo_best_model.pt")),
        "yolo_dev": dev, "router": model, "temps": load_temps(res_dir / "temps.json"),
        "settings": (0.3, 0.6, 0, 0.5), "names": {n: info[n]["id2label"] for n in ALL},
        "dens_l2i": info["ped_density"]["label2id"],
        "pads": {n: 0.3 if "ctx" in cfg.get("crops", {}).get(n, "") else 0.05 for n in PB},
        "tf": transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                                  transforms.Normalize(bank.processor.image_mean, bank.processor.image_std)]),
        "hw": hw,
    }
    # warm up so the first video does not get slow times
    dummy = torch.zeros((2, 3, 224, 224)).to(bank.device)
    run_cls(bank, dummy)
    for n in ALL:
        if n != "ped_density":
            run_one(bank, n, dummy)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "Generated_Data" / "live"))
    ap.add_argument("--config", default="adapters_ft.yaml")
    ap.add_argument("--results", default=str(ROOT / "Generated_Data" / "results_ft"))
    ap.add_argument("--max-seconds", type=float, default=15)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--hours", type=float, default=9)
    ap.add_argument("--once", default=None)
    args = ap.parse_args()

    inbox, outbox = Path(args.dir) / "inbox", Path(args.dir) / "outbox"
    inbox.mkdir(parents=True, exist_ok=True)
    outbox.mkdir(parents=True, exist_ok=True)

    # load everything once, then wait for videos
    m = load_models(args.config, args.results)
    print("worker ready on", socket.gethostname(), m["hw"], "pads", m["pads"], flush=True)

    if args.once:
        process(Path(args.once).stem, Path(args.once), outbox, m, args)
        sys.exit(0)

    alive = outbox / f"worker_{socket.gethostname()}.alive"
    end = time.time() + args.hours * 3600
    while time.time() < end:
        alive.write_text(f"{time.time():.0f} {m['hw']}")
        for ready in sorted(inbox.glob("*.ready")):
            jid = ready.stem
            claim = inbox / f"{jid}.claimed"
            try:
                # rename is the lock, so two workers never take the same video
                os.rename(ready, claim)
            except OSError:
                continue
            try:
                process(jid, inbox / f"{jid}.mp4", outbox, m, args)
            except Exception:
                (outbox / f"{jid}.error").write_text(traceback.format_exc())
                print(traceback.format_exc(), flush=True)
        time.sleep(2)
    alive.unlink(missing_ok=True)
