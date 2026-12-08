import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import gradio as gr

from apr.config import ROOT

# simple page for demo day: upload a video, it goes to the worker on ccr, the result comes back
# on ccr the laptop only copies files, the laptop option is a backup that runs the model here

# set CCR_HOST to your own login, e.g. export CCR_HOST=ubit@vortex.ccr.buffalo.edu
HOST = os.environ.get("CCR_HOST", "ubit@vortex.ccr.buffalo.edu")
RDIR = "agentic-rag-pedestrian-perception/Generated_Data/live"
LOCAL = ROOT / "Generated_Data" / "live_local"
CCR_MODE = "CCR (recommended)"
LAPTOP_MODE = "This laptop (backup)"
laptop = {}
NAMES = {"action": "Action", "look": "Look", "cross": "Cross", "occlusion": "Occlusion", "ped_density": "Density",
         "weather": "Weather", "time_of_day": "Time of day", "road_presence": "Road"}


def ssh(cmd, timeout=60):
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", HOST, cmd],
                       capture_output=True, text=True, timeout=timeout)
    return r.stdout


def workers():
    # a worker writes a heartbeat file every 2 s while it waits
    out = ssh(f"cat {RDIR}/outbox/worker_*.alive 2>/dev/null")
    now = time.time()
    alive = []
    for line in out.splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2 and now - float(parts[0]) < 30:
            alive.append(parts[1])
    return alive


def worker_text():
    try:
        alive = workers()
    except Exception as e:
        return f"Cannot reach CCR from this laptop ({type(e).__name__}). Check Wi-Fi or the UB VPN."
    if not alive:
        return "No worker running on CCR. Start one: `sbatch --account=<group> scripts/run_live_ccr.sh`"
    return "Worker ready on CCR: " + ", ".join(alive)


def summary_md(c, live):
    if not c:
        return ""
    lines = [f"**{c['decisions']} decisions**, {c['adapters']:.1f} of 8 adapters run per decision",
             f"**{c['ms']:.0f} ms** per decision for the agent vs {c['ms_all']:.0f} ms for all 8 adapters"
             f" ({100 * (1 - c['ms'] / max(c['ms_all'], 1e-6)):.0f}% less)" + (f", measured on {c['hw']}" if live else ""),
             f"unsure and checked again on {c['escalations']} of {c['decisions']} decisions"]
    if live:
        lines.append(f"people found by YOLO: {c.get('people_seen', 0)}")
    if c.get("correct"):
        lines.append("correct vs ground truth: " + ", ".join(f"{NAMES[n]} {a}/{b}" for n, (a, b) in c["correct"].items()))
    return "\n\n".join(lines)


def to_web(src, dst):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vf", "scale=1280:-2",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(dst)], check=True)


def run_laptop(jid, small, secs):
    # backup when ccr is not reachable: same worker code, model loaded here once
    if "m" not in laptop:
        yield "Loading the model on this laptop (only the first time, about a minute)...", None, ""
        sys.path.insert(0, str(Path(__file__).parent))
        import live_worker as lw
        laptop["lw"] = lw
        laptop["m"] = lw.load_models("adapters_ft.yaml", str(ROOT / "Generated_Data" / "results_ccr_ft"))
    lw, m = laptop["lw"], laptop["m"]
    args = SimpleNamespace(max_seconds=secs, imgsz=640, conf=0.3)
    err = []

    def work():
        try:
            lw.process(jid, small, LOCAL, m, args)
        except Exception:
            err.append(traceback.format_exc())

    t0 = time.time()
    th = threading.Thread(target=work)
    th.start()
    log = LOCAL / f"{jid}.log"
    while th.is_alive():
        time.sleep(2)
        last = log.read_text().strip().splitlines()[-1] if log.exists() and log.read_text().strip() else "starting"
        yield f"Running on {m['hw']}, {time.time() - t0:.0f} s: {last}", None, ""
    if err:
        yield f"Something went wrong on the laptop:\n```\n{err[0][-600:]}\n```", None, ""
        return
    web = LOCAL / f"{jid}_web.mp4"
    to_web(LOCAL / f"{jid}_out.mp4", web)
    with open(LOCAL / f"{jid}.json") as f:
        c = json.load(f)
    yield f"Done on this laptop in {time.time() - t0:.0f} s.", str(web), summary_md(c, True)


def run_live(path, secs, where):
    if not path:
        yield "Pick a video first.", None, ""
        return
    LOCAL.mkdir(parents=True, exist_ok=True)
    jid = time.strftime("%H%M%S") + "_" + (re.sub(r"[^A-Za-z0-9]+", "", Path(path).stem)[:20] or "video")
    small = LOCAL / f"{jid}.mp4"
    yield "Making a small copy of the video...", None, ""
    # small h264 copy so the upload is quick and the worker can always read it
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-t", str(secs), "-vf", "scale=1280:-2",
                    "-r", "30", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                    str(small)], check=True)
    if where == LAPTOP_MODE:
        yield from run_laptop(jid, small, secs)
        return

    try:
        alive = workers()
    except Exception:
        yield "Cannot reach CCR from this laptop. Check Wi-Fi or the UB VPN, or pick \"This laptop (backup)\".", None, ""
        return
    if not alive:
        yield "No worker running on CCR. Start it with `sbatch --account=<group> scripts/run_live_ccr.sh`, or pick \"This laptop (backup)\".", None, ""
        return
    yield "Sending it to CCR...", None, ""
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(small), f"{HOST}:{RDIR}/inbox/{jid}.mp4"], check=True)
    ssh(f"touch {RDIR}/inbox/{jid}.ready")

    t0 = time.time()
    while True:
        time.sleep(3)
        out = ssh(f"tail -n 1 {RDIR}/outbox/{jid}.log 2>/dev/null; ls {RDIR}/outbox/ 2>/dev/null | grep '^{jid}\\.'")
        lines = out.strip().splitlines()
        if f"{jid}.error" in lines:
            err = ssh(f"tail -n 6 {RDIR}/outbox/{jid}.error")
            yield f"Something went wrong on CCR:\n```\n{err}\n```", None, ""
            return
        if f"{jid}.done" in lines:
            break
        msg = lines[0] if lines and not lines[0].startswith(jid) else "waiting for the worker to pick it up"
        yield f"Running on CCR ({alive[0]}), {time.time() - t0:.0f} s: {msg}", None, ""
        if time.time() - t0 > 900:
            yield "Took more than 15 minutes, something is stuck on CCR.", None, ""
            return

    yield "Bringing the result back...", None, ""
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{HOST}:{RDIR}/outbox/{jid}_out.mp4", f"{HOST}:{RDIR}/outbox/{jid}.json",
                    str(LOCAL)], check=True)
    web = LOCAL / f"{jid}_web.mp4"
    to_web(LOCAL / f"{jid}_out.mp4", web)
    with open(LOCAL / f"{jid}.json") as f:
        c = json.load(f)
    yield f"Done in {time.time() - t0:.0f} s.", str(web), summary_md(c, True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default=str(ROOT / "Generated_Data" / "demo_clips"))
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    clips = Path(args.clips)
    summ = {}
    if (clips / "summary.json").exists():
        with open(clips / "summary.json") as f:
            summ = {c["video"]: c for c in json.load(f)["clips"]}
    choices = sorted(p.stem.replace("demo_", "") for p in clips.glob("demo_*.mp4"))

    def show_clip(v):
        p = clips / f"demo_{v}.mp4"
        return (str(p) if p.exists() else None), summary_md(summ.get(v), False)

    intro = ("# Agentic RAG for Pedestrian Perception\n"
             "Upload a dashcam video. It goes to our worker on UB's CCR cluster: YOLO finds the people, "
             "our fine-tuned adapters answer 8 questions about them and the scene, and the agent decides on every 5th frame "
             "which adapters to run. The laptop only sends and shows files.")
    with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue"), title="Agentic RAG live demo") as app:
        gr.Markdown(intro)
        with gr.Row():
            status = gr.Markdown(worker_text())
            gr.Button("Check CCR", size="sm").click(worker_text, outputs=status)
        with gr.Tab("Your video"):
            with gr.Row():
                with gr.Column(scale=1):
                    vin = gr.Video(label="Upload a video", sources=["upload"])
                    secs = gr.Slider(5, 20, value=12, step=1, label="Seconds to use")
                    where = gr.Radio([CCR_MODE, LAPTOP_MODE], value=CCR_MODE, label="Run on")
                    go = gr.Button("Run on CCR", variant="primary")
                    info = gr.Markdown("")
                with gr.Column(scale=2):
                    vout = gr.Video(label="What the agent did", autoplay=True)
                    smd = gr.Markdown("")
            go.click(run_live, inputs=[vin, secs, where], outputs=[info, vout, smd])
        with gr.Tab("Test videos (with ground truth)"):
            with gr.Row():
                with gr.Column(scale=1):
                    pick = gr.Dropdown(choices=choices, value=choices[0] if choices else None, label="JAAD test video")
                    tmd = gr.Markdown(summary_md(summ.get(choices[0]), False) if choices else "")
                with gr.Column(scale=2):
                    tv = gr.Video(value=str(clips / f"demo_{choices[0]}.mp4") if choices else None, label="Never used in training", autoplay=True)
            pick.change(show_clip, inputs=pick, outputs=[tv, tmd])
    app.queue().launch(server_port=args.port, inbrowser=True)
