import argparse
import os
import shutil
import urllib.request
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import cv2
import pandas as pd

from apr.config import ROOT

# makes the same crops and csv files as extract_crops.py, but for the pie dataset
# one video at a time: download it to the node's own disk, cut the crops, delete it
# so the 1 GB videos never go into the home folder
# pie has action, look, cross, occlusion per ped and num_lanes per ped, no weather or time of day

URL = "https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/{s}/{v}.mp4"
OCC = {"none": "no_occlusion", "part": "partial_occlusion", "full": "full_occlusion"}
CROSS = {"crossing": "crossing", "not-crossing": "not_crossing"}
LOOK = {"looking": "looking", "not-looking": "not_looking"}
ACT = {"walking": "walking", "standing": "standing"}


def pad_box(b, w, h, padding):
    # same as extract_crops.py
    x1, y1, x2, y2 = b
    bw, bh = x2 - x1, y2 - y1
    return (int(max(0, x1 - padding * bw)), int(max(0, y1 - padding * bh)),
            int(min(w, x2 + padding * bw)), int(min(h, y2 + padding * bh)))


def lanes_to_road(n):
    # same rule as the jaad step 1 script: 3 or more lanes is wide
    try:
        return "wide_road" if int(float(n)) >= 3 else "narrow_road"
    except (TypeError, ValueError):
        return ""


def read_xml(annt, attrs):
    road = {p.get("id"): lanes_to_road(p.get("num_lanes")) for p in ET.parse(attrs).getroot().iter("pedestrian")}
    rows = []
    for tr in ET.parse(annt).getroot().iter("track"):
        if tr.get("label") != "pedestrian":
            continue
        for b in tr.iter("box"):
            if b.get("outside") == "1":
                continue
            a = {x.get("name"): x.text for x in b.iter("attribute")}
            rows.append({"frame_id": int(b.get("frame")), "track_id": a.get("id"), "label": "pedestrian",
                         "bbox_xtl": float(b.get("xtl")), "bbox_ytl": float(b.get("ytl")),
                         "bbox_xbr": float(b.get("xbr")), "bbox_ybr": float(b.get("ybr")),
                         "occlusion": OCC.get(a.get("occlusion"), ""), "action": ACT.get(a.get("action"), ""),
                         "look": LOOK.get(a.get("look"), ""), "cross": CROSS.get(a.get("cross"), ""),
                         "road_presence": road.get(a.get("id"), "")})
    return pd.DataFrame(rows)


def frame_road(rows):
    r = rows.road_presence[rows.road_presence != ""]
    if len(r) == 0:
        return ""
    return "wide_road" if (r == "wide_road").mean() >= 0.5 else "narrow_road"


def do_video(job):
    s, v, ann, out, ctx, tmp, stride = job
    cv2.setNumThreads(1)
    vid = f"{s}_{v.replace('video_', '')}"
    mp4 = tmp / f"{vid}.mp4"
    # compute nodes have no curl, so plain python download with a few retries
    for _ in range(3):
        try:
            with urllib.request.urlopen(URL.format(s=s, v=v), timeout=60) as r, open(mp4, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 22)
            break
        except OSError as e:
            print(vid, "download failed, trying again:", e, flush=True)
    keep = ann[ann.frame_id % stride == 0]
    by_frame = {f: g for f, g in keep.groupby("frame_id")}
    for d in [out, ctx]:
        (d / "test" / vid).mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(mp4))
    ped_rows, frame_rows = [], []
    f_num = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if f_num in by_frame:
            rows = by_frame[f_num]
            h, w = frame.shape[:2]
            f_path = f"test/{vid}/f_{f_num}.jpg"
            cv2.imwrite(str(out / f_path), cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            frame_rows.append({"video_id": vid, "frame_id": f_num, "path": f_path, "num_peds": len(rows),
                               "ped_density": "", "weather": "", "time_of_day": "", "road_presence": frame_road(rows)})
            for _, r in rows.iterrows():
                b = (r.bbox_xtl, r.bbox_ytl, r.bbox_xbr, r.bbox_ybr)
                x1, y1, x2, y2 = pad_box(b, w, h, 0.05)
                c1, d1, c2, d2 = pad_box(b, w, h, 0.3)
                if x2 <= x1 or y2 <= y1:
                    continue
                p_path = f"test/{vid}/p_{f_num}_{r.track_id}.jpg"
                cv2.imwrite(str(out / p_path), cv2.resize(frame[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                cv2.imwrite(str(ctx / p_path), cv2.resize(frame[d1:d2, c1:c2], (224, 224), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                ped_rows.append({"video_id": vid, "frame_id": f_num, "track_id": r.track_id, "label": "pedestrian",
                                 "path": p_path, "occlusion": r.occlusion, "action": r.action, "look": r.look,
                                 "cross": r.cross})
        f_num += 1
    cap.release()
    mp4.unlink(missing_ok=True)
    print(f"{vid}: {f_num} frames read, {len(frame_rows)} frames and {len(ped_rows)} crops kept", flush=True)
    return ped_rows, frame_rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="set03")
    ap.add_argument("--max-videos", type=int, default=None)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pie", default=str(ROOT / "Generated_Data" / "pie"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", required=True)
    ap.add_argument("--tmp", default=os.environ.get("SLURMTMPDIR", "/tmp"))
    args = ap.parse_args()

    pie, out, ctx, tmp = Path(args.pie), Path(args.out), Path(args.ctx), Path(args.tmp)
    jobs, all_ann = [], []
    for s in args.sets.split(","):
        vids = sorted(p.name.replace("_annt.xml", "") for p in (pie / "annotations" / s).glob("video_*_annt.xml"))
        if args.max_videos:
            vids = vids[:args.max_videos]
        for v in vids:
            ann = read_xml(pie / "annotations" / s / f"{v}_annt.xml", pie / "annotations_attributes" / s / f"{v}_attributes.xml")
            ann.insert(0, "video_id", f"{s}_{v.replace('video_', '')}")
            all_ann.append(ann)
            jobs.append((s, v, ann, out, ctx, tmp, args.stride))

    # every frame of every box, the motion features need the past frames too
    ann = pd.concat(all_ann, ignore_index=True)
    for c in ["weather", "time_of_day", "pedestrian_density"]:
        ann[c] = ""
    ann.to_csv(pie / "pie_annotations.csv", index=False)
    print("annotations:", len(ann), "boxes in", len(jobs), "videos", flush=True)

    ped_all, frame_all = [], []
    with Pool(args.workers) as pool:
        for ped_rows, frame_rows in pool.imap(do_video, jobs):
            ped_all += ped_rows
            frame_all += frame_rows
    peds = pd.DataFrame(ped_all)
    for d in [out, ctx]:
        peds.to_csv(d / "test_peds.csv", index=False)
        pd.DataFrame(frame_all).to_csv(d / "test_frames.csv", index=False)
    print("saved", len(peds), "crops", len(frame_all), "frames", flush=True)
