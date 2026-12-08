import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from apr.agent.controller import GATED, Agent
from apr.agent.policies import AllPolicy, RouterPolicy
from apr.agent.router import load_router
from apr.config import ROOT
from apr.data.cache import ALL, PB, SC, adapter_info, load_frames
from apr.data.jaad import load_annotations
from apr.eval.metrics import score
from apr.perception.calibration import load_temps

# runs the agent on a few test videos and draws what it did on top of the video
# boxes come from the jaad annotations, same as in all our results

W, H = 1920, 1080
VW, VH = 1440, 810
S = VW / 1920

UB = (0, 91, 187)
UB_DARK = (0, 47, 86)
ORANGE = (229, 106, 84)
YELLOW = (255, 199, 44)
LIGHT = (228, 232, 237)
MUTED = (90, 98, 108)
INK = (28, 31, 35)
WHITE = (255, 255, 255)
GOOD = (30, 140, 80)
BAD = (200, 50, 50)

SHORT = {"action": "Action", "look": "Look", "cross": "Cross", "occlusion": "Occlusion",
         "ped_density": "Density", "weather": "Weather", "time_of_day": "Time of day", "road_presence": "Road"}
NICE = {"not_looking": "not looking", "not_crossing": "not crossing", "no_occlusion": "visible",
        "partial_occlusion": "partly hidden", "full_occlusion": "hidden", "low_pedestrian_density": "low",
        "medium_pedestrian_density": "medium", "high_pedestrian_density": "high", "narrow_road": "narrow",
        "wide_road": "wide"}

fonts = {}


def font(size, bold=False):
    if (size, bold) not in fonts:
        path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
        fonts[(size, bold)] = ImageFont.truetype(path, size)
    return fonts[(size, bold)]


def nice(label):
    return NICE.get(label, label)


def pick_settings(val, model, temps, cls_ms):
    # same search as run_agent.py so the demo uses the settings from our results
    spec = importlib.util.spec_from_file_location("run_agent", ROOT / "scripts" / "run_agent.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    ref = score(Agent(AllPolicy(), temps).run(val))
    best, _ = ra.pick_config(val, model, temps, cls_ms, ref, 0.005, 0.01)
    return best["thr"], best["tau"], int(best["esc_k"]), best["alpha"]


def agent_states(videos, cache, res_dir, settings):
    temps = load_temps(res_dir / "temps.json")
    model, _ = load_router(res_dir / "router.pt")
    val = load_frames("val", cache)
    cls_ms = float(np.mean([f["ms_cls"] for f in val]))
    if settings is None:
        settings = pick_settings(val, model, temps, cls_ms)
    thr, tau, k, a = settings
    print(f"agent settings: thr={thr} tau={tau} esc_k={k} alpha={a}", flush=True)

    test = [f for f in load_frames("test", cache) if f["video"] in videos]
    recs = run_agent_on(test, model, temps, settings, cls_ms)
    states = {v: [r for r in recs if r["video"] == v] for v in videos}
    return states, settings


def run_agent_on(frames, model, temps, settings, cls_ms):
    # runs the agent and keeps everything it did on each frame
    thr, tau, k, a = settings
    recs = []

    def keep(f, done, first, fired, esc, reason, actions, total):
        # what all 8 adapters would cost on this frame, for the time bar
        ms_all = sum(f["ms"][n] * (len(f["tracks"]) if n in PB else 1) for n in ALL)
        recs.append({
            "video": f["video"], "frame": int(f["frame"]), "tracks": list(f["tracks"]), "is_ped": [bool(x) for x in f["is_ped"]],
            "first": first, "fired": fired, "esc": bool(esc), "reason": reason, "actions": actions,
            "ms": float(total), "ms_all": float(ms_all),
            "out": {n: np.round(done[n][0], 4).tolist() for n in ALL},
            "fresh": {n: [bool(x) for x in done[n][1]] for n in ALL},
            "y": {n: [int(x) for x in f["y"][n]] for n in ALL},
        })

    Agent(RouterPolicy(model, thr), temps, tau=tau, esc_k=k, alpha=a, cls_ms=cls_ms).run(frames, on_frame=keep)
    return recs


def check_log(states, res_dir):
    # the demo should make the same choices as the test run in our results
    path = res_dir / "decision_log_test.jsonl"
    if not path.exists():
        return
    log = {}
    for line in open(path):
        e = json.loads(line)
        log[(e["video"], e["frame"])] = e
    same, tot = 0, 0
    for v, recs in states.items():
        for r in recs:
            e = log.get((v, r["frame"]))
            if e is not None:
                tot += 1
                same += int(e["final"] == r["fired"])
    print(f"same adapters as the logged test run on {same}/{tot} frames", flush=True)


def human(action):
    # "prior cross x1" -> something a person can read
    kind, n, cnt = action.split()
    cnt = cnt.replace("x", "")
    who = "1 person" if cnt == "1" else cnt + " people"
    if kind == "prior":
        return f"blend {SHORT[n]} with last answer ({who})"
    if kind == "rerun":
        return f"run {SHORT[n]} again ({who})"
    return f"also run {SHORT[n]} ({who})"


def mark(pred, y):
    if y < 0:
        return ""
    return " ✓" if pred == y else " ✗"


def timeline(recs):
    # which adapters ran on each decision frame, drawn once per clip
    img = Image.new("RGB", (VW, H - VH), WHITE)
    d = ImageDraw.Draw(img)
    d.text((16, 10), "Which adapters the agent ran on each decision frame", font=font(20, True), fill=UB_DARK)
    d.text((VW - 16, 12), "blue = ran   orange = added by the confidence check   gray = old answer reused",
           font=font(16), fill=MUTED, anchor="ra")
    x0, x1, y0, rh = 150, VW - 16, 46, 27
    cw = (x1 - x0) / max(len(recs), 1)
    for j, n in enumerate(ALL):
        d.text((16, y0 + j * rh + 3), SHORT[n], font=font(16), fill=INK)
        for i, r in enumerate(recs):
            col = UB if n in r["first"] else (ORANGE if n in r["fired"] else LIGHT)
            xa = x0 + i * cw
            d.rectangle([xa + 1, y0 + j * rh + 2, xa + max(cw - 1, 2), y0 + j * rh + rh - 3], fill=col)
    return img, (x0, cw, y0, rh)


def card(lines, blue=True):
    img = Image.new("RGB", (W, H), UB if blue else WHITE)
    d = ImageDraw.Draw(img)
    fg = WHITE if blue else INK
    y = 260
    for text, size, bold in lines:
        d.text((140, y), text, font=font(size, bold), fill=fg)
        y += int(size * 1.55)
    return img


def draw_tag(d, box, lines, crossing):
    x1, y1, x2, y2 = box
    tw = max(d.textlength(t, font=font(s, b)) for t, s, b, _ in lines) + 20
    th = sum(int(s * 1.35) for _, s, _, _ in lines) + 12
    tx = min(max(x1, 4), VW - tw - 4)
    ty = y1 - th - 6
    if ty < 4:
        ty = y2 + 6
    bg = (190, 45, 45, 225) if crossing else (0, 47, 86, 220)
    d.rounded_rectangle([tx, ty, tx + tw, ty + th], radius=8, fill=bg)
    y = ty + 6
    for t, s, b, col in lines:
        d.text((tx + 10, y), t, font=font(s, b), fill=col)
        y += int(s * 1.35)


def render_clip(v, recs, ann, names, settings, out_path, max_frames=None, video_path=None, live=False, hw="GPU"):
    # live = uploaded video, boxes from yolo and no ground truth
    thr, tau, k, a = settings
    if video_path is None:
        video_path = ROOT / "JAAD" / "JAAD_clips" / f"video_{v}.mp4"
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    # any video size is stretched to the 16:9 video area
    sx = VW / (cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    sy = VH / (cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if live:
        what = f"Demo on your video: {v}"
        boxes = f"Boxes come from our YOLO detector, times measured on CCR ({hw})."
        tag = f"{v} · YOLO boxes · frame "
    else:
        what = f"Demo on JAAD test video {v} (never used in training)"
        boxes = "Boxes come from the dataset annotations (no detector yet)."
        tag = f"JAAD test video {v} · never used in training · frame "
    rows_of = {fi: g for fi, g in ann.groupby("frame_id")}
    strip, (x0, cw, y0, rh) = timeline(recs)
    gate = tau if tau is not None else 0.0

    intro = card([("Agentic RAG for Pedestrian Perception", 64, True),
                  (what, 38, False),
                  ("", 20, False),
                  ("Every 5th frame the agent decides which of the 8 adapters to run.", 30, False),
                  ("Answers it skips are reused from earlier frames.", 30, False),
                  ("Look and Cross are checked: if it is unsure, it checks again.", 30, False),
                  ("Yellow box = pedestrian. The tag shows the agent's answers, ✓ = matches ground truth.", 30, False),
                  (boxes, 26, False)])
    intro_bgr = cv2.cvtColor(np.array(intro), cv2.COLOR_RGB2BGR)
    for _ in range(int(fps * 4)):
        writer.write(intro_bgr)

    # running totals for the side panel and the summary card
    right = {n: 0 for n in ALL}
    seen = {n: 0 for n in ALL}
    sum_ms, sum_all, n_dec, n_esc, n_fired = 0.0, 0.0, 0, 0, 0
    fi, ri = 0, -1
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames is not None and fi >= max_frames):
            break
        while ri + 1 < len(recs) and recs[ri + 1]["frame"] <= fi:
            ri += 1
            r = recs[ri]
            n_dec += 1
            n_esc += int(r["esc"])
            n_fired += len(r["fired"])
            sum_ms += r["ms"]
            sum_all += r["ms_all"]
            for n in ALL:
                for i, y in enumerate(r["y"][n]):
                    if y < 0:
                        continue
                    seen[n] += 1
                    right[n] += int(int(np.argmax(r["out"][n][i])) == y)

        img = Image.new("RGB", (W, H), (244, 246, 249))
        img.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((VW, VH)), (0, 0))
        d = ImageDraw.Draw(img, "RGBA")
        rec = recs[ri] if ri >= 0 else None

        # boxes and tags on the video
        if fi in rows_of:
            for _, row in rows_of[fi].iterrows():
                box = [int(row.bbox_xtl * sx), int(row.bbox_ytl * sy), int(row.bbox_xbr * sx), int(row.bbox_ybr * sy)]
                if row.label != "pedestrian":
                    d.rectangle(box, outline=(235, 235, 235, 200), width=2)
                    continue
                d.rectangle(box, outline=YELLOW, width=4)
                if rec is None or row.track_id not in rec["tracks"]:
                    continue
                i = rec["tracks"].index(row.track_id)
                p = {n: int(np.argmax(rec["out"][n][i])) for n in PB}
                c = {n: float(np.max(rec["out"][n][i])) for n in GATED}
                cross_txt = nice(names["cross"][p["cross"]])
                crossing = cross_txt == "crossing"
                lines = [(cross_txt.upper() + mark(p["cross"], rec["y"]["cross"][i]), 22, True, WHITE),
                         (nice(names["look"][p["look"]]) + mark(p["look"], rec["y"]["look"][i]) + "   "
                          + nice(names["action"][p["action"]]) + mark(p["action"], rec["y"]["action"][i]), 18, False, WHITE),
                         (f"sure: cross {c['cross']:.0%}, look {c['look']:.0%}", 16, False, (200, 215, 235))]
                draw_tag(d, box, lines, crossing)

        d.rounded_rectangle([12, 12, 760, 50], radius=8, fill=(0, 0, 0, 150))
        d.text((24, 20), tag + str(fi), font=font(18), fill=WHITE)

        # side panel
        px = VW + 22
        d.text((px, 22), "THE AGENT", font=font(28, True), fill=UB_DARK)
        if rec is not None:
            d.text((W - 22, 28), f"decision at frame {rec['frame']}", font=font(17), fill=MUTED, anchor="ra")
        d.text((px, 60), "decides every 5th frame, reuses what it skips", font=font(16), fill=MUTED)
        d.text((px, 96), "What it ran", font=font(20, True), fill=INK)
        y = 126
        for n in ALL:
            if rec is None:
                col, tcol, status = LIGHT, MUTED, "waiting"
            else:
                if n in rec["first"]:
                    col, tcol = UB, WHITE
                elif n in rec["fired"]:
                    col, tcol = ORANGE, WHITE
                else:
                    col, tcol = LIGHT, INK
                if n in SC:
                    pred = int(np.argmax(rec["out"][n][0]))
                    status = nice(names[n][pred]) + mark(pred, rec["y"][n][0])
                    if n == "ped_density":
                        status += "  (count)"
                elif not rec["tracks"]:
                    status = "no people"
                else:
                    ran = sum(rec["fresh"][n])
                    status = f"ran for {ran} of {len(rec['tracks'])}" if ran else "reused"
            d.rounded_rectangle([px, y, W - 22, y + 38], radius=8, fill=col)
            d.text((px + 12, y + 8), SHORT[n], font=font(18, True), fill=tcol)
            d.text((W - 34, y + 9), status, font=font(17), fill=tcol, anchor="ra")
            y += 44

        y += 10
        d.text((px, y), "Confidence check (Look, Cross)", font=font(20, True), fill=INK)
        y += 32
        if rec is not None and rec["tracks"] and any(rec["is_ped"]):
            for n in GATED:
                confs = [max(rec["out"][n][i]) for i in range(len(rec["tracks"])) if rec["is_ped"][i]]
                m = min(confs)
                # the stored conf is after the check, so use the actions to see if it was unsure before
                unsure = any(x.split()[1] == n for x in rec["actions"])
                if unsure:
                    txt = f"{SHORT[n]}: was unsure (below {gate:.2f}), now {m:.2f}"
                else:
                    txt = f"{SHORT[n]}: lowest {m:.2f}  ok"
                d.text((px, y), txt, font=font(17), fill=ORANGE if unsure else INK)
                y += 26
            acts = [human(x) for x in rec["actions"]] or ["no extra step needed"]
            for t in acts[:3]:
                d.text((px, y), "→ " + t, font=font(17, True), fill=ORANGE if rec["actions"] else MUTED)
                y += 26
        else:
            d.text((px, y), "no pedestrian to check", font=font(17), fill=MUTED)
            y += 26

        y += 14
        d.text((px, y), "Time for this frame", font=font(20, True), fill=INK)
        y += 34
        if rec is not None:
            top = max(rec["ms_all"], rec["ms"], 1.0)
            bw = W - 22 - px - 150
            for lab, val, col in [("agent", rec["ms"], UB), ("all 8", rec["ms_all"], (150, 157, 165))]:
                d.text((px, y + 2), lab, font=font(16), fill=INK)
                d.rounded_rectangle([px + 60, y, px + 60 + max(int(bw * val / top), 4), y + 22], radius=5, fill=col)
                d.text((px + 70 + int(bw * val / top), y + 2), f"{val:.0f} ms", font=font(16, True), fill=INK)
                y += 30
            if sum_all > 0:
                d.text((px, y + 2), f"clip so far: {sum_ms / n_dec:.0f} ms vs {sum_all / n_dec:.0f} ms"
                       f" ({100 * (1 - sum_ms / sum_all):.0f}% less)", font=font(16), fill=MUTED)
            y += 34

        d.text((px, y), "Correct so far (vs ground truth)" if not live else "No ground truth for this video", font=font(20, True), fill=INK)
        y += 32
        for n in ["cross", "look", "action", "weather", "road_presence"]:
            if seen[n]:
                d.text((px, y), f"{SHORT[n]}", font=font(17), fill=INK)
                d.text((W - 34, y), f"{right[n]}/{seen[n]}  ({right[n] / seen[n]:.0%})", font=font(17, True),
                       fill=GOOD if right[n] / seen[n] >= 0.8 else BAD, anchor="ra")
                y += 25

        # timeline under the video with a playhead
        img.paste(strip, (0, VH))
        if ri >= 0:
            x = int(x0 + ri * cw + cw / 2)
            d.line([x, VH + y0 - 4, x, H - 8], fill=UB_DARK, width=3)
            d.polygon([(x - 7, VH + y0 - 12), (x + 7, VH + y0 - 12), (x, VH + y0 - 3)], fill=UB_DARK)

        writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        fi += 1

    lines = [(f"Video {v}: what the agent did", 56, True), ("", 16, False)]
    if n_dec:
        lines += [(f"{n_dec} decisions, {n_fired / n_dec:.1f} of 8 adapters run per decision on average", 32, False),
                  (f"time: {sum_ms / n_dec:.0f} ms per decision vs {sum_all / n_dec:.0f} ms for all 8"
                   f" ({100 * (1 - sum_ms / max(sum_all, 1e-6)):.0f}% less)", 32, False),
                  (f"it was unsure and checked again on {n_esc} of {n_dec} decisions", 32, False),
                  ("", 16, False)]
        if any(seen.values()):
            lines.append(("Correct vs ground truth:", 32, True))
        for n in ALL:
            if seen[n]:
                lines.append((f"   {SHORT[n]}: {right[n]}/{seen[n]} ({right[n] / seen[n]:.0%})", 30, False))
    outro = cv2.cvtColor(np.array(card(lines, blue=False)), cv2.COLOR_RGB2BGR)
    for _ in range(int(fps * 6)):
        writer.write(outro)
    writer.release()
    cap.release()
    return {"video": v, "decisions": n_dec, "adapters": n_fired / max(n_dec, 1), "ms": sum_ms / max(n_dec, 1),
            "ms_all": sum_all / max(n_dec, 1), "escalations": n_esc,
            "correct": {n: [right[n], seen[n]] for n in ALL if seen[n]}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="0339,0093,0299")
    ap.add_argument("--cache", default=str(ROOT / "Generated_Data" / "cache_ft"))
    ap.add_argument("--results", default=str(ROOT / "Generated_Data" / "results_ft"))
    ap.add_argument("--out", default=str(ROOT / "Generated_Data" / "demo"))
    # leave these empty to pick them on val like run_agent.py does
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--esc-k", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = Path(args.results)
    videos = args.videos.split(",")
    settings = None if args.thr is None else (args.thr, args.tau, args.esc_k, args.alpha)

    states, settings = agent_states(videos, Path(args.cache), res_dir, settings)
    check_log(states, res_dir)
    info = adapter_info()
    names = {n: info[n]["id2label"] for n in ALL}
    ann = load_annotations()
    ann["track_id"] = ann["track_id"].astype(str)

    summary = []
    for v in videos:
        with open(out_dir / f"states_{v}.json", "w") as f:
            json.dump(states[v], f)
        if not states[v]:
            print("no cached frames for video", v)
            continue
        s = render_clip(v, states[v], ann[ann.video_id == v], names, settings, out_dir / f"demo_{v}.mp4", args.max_frames)
        summary.append(s)
        print(s, flush=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump({"settings": list(settings), "clips": summary}, f, indent=2)
    print("saved videos in", out_dir)
