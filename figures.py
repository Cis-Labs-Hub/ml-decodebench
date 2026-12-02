"""ML-DecodeBench figure.

  fig7_decode_presence_penalty   change in chrF++ against no penalty, by presence penalty, one line per language

Input: results/report/summary.json (written by analyze.py). Deterministic.
Usage: python figures.py [--summary results/report/summary.json] [--out figures]
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "quantbench"))
from langs import CODES, INFO  # noqa: E402

SUMMARY = HERE / "results/report/summary.json"
OUT = HERE / "figures"
SOURCE = "ML-DecodeBench, Cis Labs 2026"
INK, PAPER, STONE, MUTED = "#0B0B0C", "#FAF9F6", "#D9D4C7", "#6F6A60"
DEEP, ACCENT, OCHRE = "#173885", "#3D63DD", "#B8741A"
DOSES = [("pp0.5", 0.5), ("pp1.0", 1.0), ("pp1.5", 1.5), ("pp2.0", 2.0)]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 10.5,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": STONE, "axes.linewidth": 0.8, "axes.unicode_minus": True,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "svg.fonttype": "path", "svg.hashsalt": "serving-report",
})


def sg(v):
    return f"{v:+.1f}".replace("-", "\u2212")


def frame(fig, title, subtitle):
    h = fig.get_figheight()
    subtitle = "\n".join(textwrap.fill(p, width=int(fig.get_figwidth() * 11.6)) for p in subtitle.split("\n"))
    y = 0.16
    fig.text(0.03, 1 - y / h, title, ha="left", va="top", fontsize=14.5, fontweight="bold", linespacing=1.25)
    y += 0.255 * (title.count("\n") + 1) + 0.10
    fig.text(0.03, 1 - y / h, subtitle, ha="left", va="top", fontsize=10, color=MUTED, linespacing=1.45)
    y += 0.205 * (subtitle.count("\n") + 1) + 0.12
    fig.text(0.03, 0.14 / h, SOURCE, ha="left", va="bottom", fontsize=8.5, color=MUTED)
    fig.subplots_adjust(top=1 - (y + 0.3) / h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, default=SUMMARY)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pc = json.loads(a.summary.read_text())["per_condition"]
    series = {l: [0.0] + [pc[c][l]["d_chrf"][0] for c, _ in DOSES] for l in CODES}
    xs = [0.0] + [x for _, x in DOSES]
    at15 = {l: pc["pp1.5"][l]["d_chrf"] for l in CODES}
    worst = min(CODES, key=lambda l: at15[l][0])
    best = max(CODES, key=lambda l: at15[l][0])

    fig, ax = plt.subplots(figsize=(10, 6.6))
    fig.subplots_adjust(left=0.08, right=0.8, bottom=0.13)
    for l in CODES:
        if l in ("en", worst):
            continue
        ax.plot(xs, series[l], color=STONE, lw=1.3, zorder=2, solid_capstyle="round")
    ax.plot(xs, series[worst], color=OCHRE, lw=2, zorder=3, marker="o", ms=4.5)
    ax.plot(xs, series["en"], color=ACCENT, lw=2.4, zorder=4, marker="o", ms=5)
    # English 95% interval at each dose (paired bootstrap over segments)
    for (c, x) in DOSES:
        _, lo, hi = pc[c]["en"]["d_chrf"]
        ax.plot([x, x], [lo, hi], color=ACCENT, lw=1.2, zorder=3, alpha=0.7)
    ax.axhline(0, color=INK, lw=0.9, zorder=1)
    ax.axvline(1.5, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.text(1.5, 0.75, "vendor default 1.5", ha="center", va="bottom", fontsize=9, color=MUTED)
    lab = lambda l, v: f"{INFO[l]['name']} {v:+.1f}".replace("-", "−")
    ax.text(2.06, series["en"][-1], lab("en", series["en"][-1]), va="center", fontsize=10, color=INK)
    ax.text(2.06, series[worst][-1], lab(worst, series[worst][-1]), va="center", fontsize=10, color=INK)
    ax.text(2.06, -1.0, "28 other\nlanguages", va="center", fontsize=9.5, color=MUTED, linespacing=1.3)
    ax.set_xlim(-0.05, 2.0)
    ax.set_ylim(-2.4, 1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0", "0.5", "1.0", "1.5", "2.0"])
    ax.set_xlabel("presence penalty")
    ax.set_ylabel("change in chrF++ against no penalty (points)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=STONE, lw=0.6, zorder=0)
    ax.tick_params(length=0)
    ax.set_clip_on(False)
    for t in ax.texts:
        t.set_clip_on(False)
    w, b = at15[worst], at15[best]
    frame(fig, "The recommended presence penalty is language-neutral to within about a point of chrF++",
          f"Qwen3.8-27B-FP8, translation of 100 WMT24++ paragraphs from English into 29 languages (English row: "
          f"German into English), two samples each, vLLM 0.34. At the vendor default of 1.5 the change ranges from "
          f"{sg(w[0])} ({INFO[worst]['name']}) to {sg(b[0])} ({INFO[best]['name']}); English "
          f"{sg(at15['en'][0])}, with its 95% interval shown. No language differs from English beyond the "
          f"intervals.".replace("-", "−").replace("WMT24++", "WMT24++"))
    fig.savefig(a.out / "fig7_decode_presence_penalty.png", dpi=300)
    fig.savefig(a.out / "fig7_decode_presence_penalty.svg", metadata={"Date": None})
    print(f"[figures] {a.out}/fig7_decode_presence_penalty.png, .svg; worst {worst} {w}, best {best} {b}")


if __name__ == "__main__":
    main()
