import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import pandas as pd

from apr.config import ROOT
from apr.data.jaad import load_annotations

p_behave = ["action", "look", "cross"]


def pad_box(b, w, h, padding=0.05):
    # same 5 percent padding as cache_features
    x1, y1, x2, y2 = b
    b_width = x2 - x1
    b_height = y2 - y1
    nx1 = int(max(0, x1 - padding * b_width))
    ny1 = int(max(0, y1 - padding * b_height))
    nx2 = int(min(w, x2 + padding * b_width))
    ny2 = int(min(h, y2 + padding * b_height))
    return nx1, ny1, nx2, ny2


def frame_road(rows):
    # only real pedestrians have lanes, ped and people boxes are all defaulted to narrow
    real = rows[rows.label == "pedestrian"]
    if len(real) == 0:
        return ""
    wide = (real.road_presence == "wide_road").mean()
    if wide >= 0.5:
        return "wide_road"
    return "narrow_road"


def do_video(job):
    v_id, v_df, split_name, out_dir, pad, peds_only = job
    cv2.setNumThreads(1)
    f_dict = {}
    for f_id, f_data in v_df.groupby("frame_id"):
        f_dict[f_id] = f_data

    vid_dir = out_dir / split_name / v_id
    vid_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(ROOT / "JAAD" / "JAAD_clips" / ("video_" + v_id + ".mp4")))

    ped_rows = []
    frame_rows = []
    f_num = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if f_num in f_dict:
            rows = f_dict[f_num]
            h, w = frame.shape[:2]

            # whole frame for scene adapters
            f_path = split_name + "/" + v_id + "/f_" + str(f_num) + ".jpg"
            if not peds_only:
                small = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(out_dir / f_path), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
            first = rows.iloc[0]
            frame_rows.append({
                "video_id": v_id, "frame_id": f_num, "path": f_path, "num_peds": len(rows),
                "ped_density": first["pedestrian_density"], "weather": first["weather"],
                "time_of_day": first["time_of_day"], "road_presence": frame_road(rows),
            })

            # one crop per box for behaviour adapters
            for _, r in rows.iterrows():
                x1, y1, x2, y2 = pad_box((r.bbox_xtl, r.bbox_ytl, r.bbox_xbr, r.bbox_ybr), w, h, pad)
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = cv2.resize(frame[y1:y2, x1:x2], (224, 224), interpolation=cv2.INTER_AREA)
                p_path = split_name + "/" + v_id + "/p_" + str(f_num) + "_" + str(r.track_id) + ".jpg"
                cv2.imwrite(str(out_dir / p_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                row = {"video_id": v_id, "frame_id": f_num, "track_id": r.track_id, "label": r.label,
                       "path": p_path, "occlusion": r.occlusion}
                # behaviour labels only exist for real pedestrians, the rest are defaults
                for n in p_behave:
                    if r.label == "pedestrian":
                        row[n] = r[n]
                    else:
                        row[n] = ""
                ped_rows.append(row)
        f_num += 1
    cap.release()
    return ped_rows, frame_rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--train-stride", type=int, default=3)
    ap.add_argument("--eval-stride", type=int, default=5)
    ap.add_argument("--max-videos", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    # bigger pad shows the road around the ped, might help cross
    ap.add_argument("--pad", type=float, default=0.05)
    ap.add_argument("--peds-only", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "Generated_Data" / "crops"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_annotations()

    for split_name in args.splits.split(","):
        # more frames for training, same frames as the cache for val and test
        stride = args.train_stride if split_name == "train" else args.eval_stride
        s_df = df[(df.split == split_name) & (df.frame_id % stride == 0)]
        all_vids = sorted(s_df.video_id.unique())
        if args.max_videos is not None:
            all_vids = all_vids[:args.max_videos]

        jobs = []
        for v_id in all_vids:
            jobs.append((v_id, s_df[s_df.video_id == v_id], split_name, out_dir, args.pad, args.peds_only))

        ped_all = []
        frame_all = []
        with Pool(args.workers) as pool:
            count = 0
            for ped_rows, frame_rows in pool.imap(do_video, jobs):
                ped_all += ped_rows
                frame_all += frame_rows
                count += 1
                if count % 20 == 0:
                    print("done", count, "/", len(jobs), split_name, flush=True)

        pd.DataFrame(ped_all).to_csv(out_dir / (split_name + "_peds.csv"), index=False)
        pd.DataFrame(frame_all).to_csv(out_dir / (split_name + "_frames.csv"), index=False)
        print("saved", split_name, len(ped_all), "crops", len(frame_all), "frames", flush=True)
