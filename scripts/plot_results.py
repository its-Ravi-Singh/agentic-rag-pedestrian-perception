import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from apr.config import ROOT

ATTRS = ["action", "look", "cross", "occlusion", "ped_density", "weather", "time_of_day", "road_presence"]
NAMES = {"action": "Action", "look": "Look", "cross": "Cross", "occlusion": "Occlusion",
         "ped_density": "Ped density", "weather": "Weather", "time_of_day": "Time of day",
         "road_presence": "Road presence"}

# paper tables 3 and 4, accuracy of the adapter type our pipeline uses
PAPER = {"action": 0.949, "look": 0.917, "cross": 0.920, "occlusion": 0.834,
         "ped_density": 0.905, "weather": 0.991, "time_of_day": 0.918, "road_presence": 0.933}

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
GRAY = "#a3a29c"
BLUE = "#2a78d6"
ORANGE = "#eb6834"


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def paper_vs_ours(curve, agent_name, out):
    allrow = curve[curve.method == "all adapters"].iloc[0]
    agent = curve[curve.method == agent_name].iloc[0]
    fig, ax = plt.subplots(figsize=(10, 4.2), facecolor=SURFACE)
    style(ax)
    w = 0.26
    xs = range(len(ATTRS))
    bars = [("Paper (random frame split)", [PAPER[a] for a in ATTRS], GRAY),
            ("Ours: all 8 adapters (held-out test videos)", [allrow[a + "_acc"] for a in ATTRS], BLUE),
            ("Ours: agent (router + gate + prior)", [agent[a + "_acc"] for a in ATTRS], ORANGE)]
    for j, (label, vals, col) in enumerate(bars):
        ax.bar([x + (j - 1) * w for x in xs], vals, w - 0.03, color=col, label=label)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([NAMES[a] if a != "time_of_day" else "Time of day*" for a in ATTRS], color=INK)
    fig.text(0.01, 0.01, "* JAAD test videos are all daytime, so time of day is trivially 1.0 here", fontsize=8, color=INK2)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy", color=INK2)
    ax.set_title("Accuracy per attribute: paper vs what I measured on JAAD test videos", color=INK, loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="lower left", ncol=3, bbox_to_anchor=(0, -0.25))
    fig.tight_layout()
    fig.savefig(out, dpi=180, facecolor=SURFACE)
    plt.close(fig)


def mean_curve(curve, out):
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=SURFACE)
    style(ax)
    rnd = curve[curve.kind == "random"].sort_values("ms")
    rt = curve[curve.kind == "router"].sort_values("ms")
    ag = curve[curve.kind == "agent"].sort_values("ms")
    ax.plot(rnd.ms, rnd.mean_acc, color=GRAY, lw=2, marker="o", ms=5, label="Random k adapters (k = 1..7)")
    ax.plot(rt.ms, rt.mean_acc, color=BLUE, lw=2, marker="s", ms=5, label="Learned router")
    ax.plot(ag.ms, ag.mean_acc, color=ORANGE, lw=2, marker="D", ms=5, label="Agent (router + gate + prior)")
    for name, mk in [("all adapters", "*"), ("rule based", "X"), ("oracle", "P")]:
        r = curve[curve.method == name].iloc[0]
        ax.scatter([r.ms], [r.mean_acc], s=110, marker=mk, color=INK, zorder=5)
        ax.annotate(name, (r.ms, r.mean_acc), xytext=(6, -12), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xlabel("Time per frame (ms, lower is better)", color=INK2)
    ax.set_ylabel("Mean accuracy over 8 attributes", color=INK2)
    ax.set_title("Accuracy vs time on JAAD test videos", color=INK, loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=180, facecolor=SURFACE)
    plt.close(fig)


def attr_curves(curve, out):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), facecolor=SURFACE, sharex=True)
    rnd = curve[curve.kind == "random"].sort_values("ms")
    ag = curve[curve.kind == "agent"].sort_values("ms")
    for ax, a in zip(axes.flat, ATTRS):
        style(ax)
        ax.plot(rnd.ms, rnd[a + "_acc"], color=GRAY, lw=2, marker="o", ms=3, label="Random k")
        ax.plot(ag.ms, ag[a + "_acc"], color=ORANGE, lw=2, marker="D", ms=3, label="Agent")
        for name, mk in [("all adapters", "*"), ("rule based", "X")]:
            r = curve[curve.method == name].iloc[0]
            ax.scatter([r.ms], [r[a + "_acc"]], s=70, marker=mk, color=INK, zorder=5, label=name.capitalize())
        ax.axhline(PAPER[a], color=BLUE, lw=1.5, ls="--", label="Paper accuracy")
        ax.set_title(NAMES[a], color=INK, loc="left", fontsize=11)
    for ax in axes[1]:
        ax.set_xlabel("ms per frame", color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy", color=INK2)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=5)
    fig.suptitle("Accuracy vs time for each attribute (dashed = paper)", color=INK, x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(out, dpi=180, facecolor=SURFACE)
    plt.close(fig)


def table(curve, agent_name, out):
    allrow = curve[curve.method == "all adapters"].iloc[0]
    rule = curve[curve.method == "rule based"].iloc[0]
    agent = curve[curve.method == agent_name].iloc[0]
    rows = []
    for a in ATTRS:
        rows.append({"attribute": NAMES[a], "paper": PAPER[a], "ours_all_adapters": round(allrow[a + "_acc"], 3),
                     "rule_based": round(rule[a + "_acc"], 3), "agent": round(agent[a + "_acc"], 3),
                     "all_adapters_f1": round(allrow[a + "_f1"], 3), "agent_f1": round(agent[a + "_f1"], 3)})
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve", default=str(ROOT / "Generated_Data" / "results" / "curve_test.csv"))
    ap.add_argument("--agent", default="agent thr=0.3")
    ap.add_argument("--out", default=str(ROOT / "Generated_Data" / "figures"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    curve = pd.read_csv(args.curve)
    paper_vs_ours(curve, args.agent, out / "fig1_paper_vs_ours.png")
    mean_curve(curve, out / "fig2_accuracy_vs_time.png")
    attr_curves(curve, out / "fig3_per_attribute_curves.png")
    print(table(curve, args.agent, out / "table_per_attribute.csv").to_string(index=False))
    print("saved figures in", out)
