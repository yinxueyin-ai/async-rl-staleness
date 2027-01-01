"""Figures for the README, from results/ and lags/worker_check.json."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import LEVELS, ROOT, auc, ci, contrast, key, load

BLUE, ORANGE, INK, SUB, GRID = "#257de0", os.environ.get("C2", "#f47230"), "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB,
                     "ytick.color": SUB, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def save(fig, name):
    os.makedirs(f"{ROOT}/figures", exist_ok=True)
    fig.savefig(f"{ROOT}/figures/{name}.png", dpi=180, bbox_inches="tight", facecolor="white")


def worker():
    d = json.load(open(f"{ROOT}/lags/worker_check.json"))["192"]
    y_true, y_rep = [d[str(n)]["true"] for n in LEVELS], [d[str(n)]["reported"] for n in LEVELS]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(4)
    ax.bar(x - 0.19, y_true, 0.35, color=BLUE, label="Age of the oldest token")
    ax.bar(x + 0.19, y_rep, 0.35, color=ORANGE, label="Staleness slime records")
    for i in range(4):
        ax.text(i - 0.19, y_true[i] + 0.4, f"{y_true[i]:.1f}", ha="center", fontsize=10)
        ax.text(i + 0.19, y_rep[i] + 0.4, f"{y_rep[i]:.1f}", ha="center", fontsize=10)
    ax.set_xticks(x, [f"{n} tokens" for n in LEVELS])
    ax.set_ylabel("Weight updates")
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("With in-place updates, slime records almost no staleness", loc="left", fontsize=12)
    save(fig, "worker")


def drop(d):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.axhline(0, color=SUB, lw=1)
    for off, x, color in ((-0.1, 16, BLUE), (0.1, 8, ORANGE)):
        m, h, _, _ = contrast(d, key("async", corr="tis", x=x), key("async", corr="tis"))
        ax.errorbar(np.arange(4) + off, m, h, fmt="o", ms=8, color=color, lw=2, label=f"Discard groups older than {x} updates")
        for i in range(4):
            ax.text(i + 1.6 * off, m[i] + h[i] + 0.8, f"{m[i]:+.1f}", ha="right" if off < 0 else "left", fontsize=10)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-34, 5)
    ax.set_xticks(range(4), [f"{n} tokens" for n in LEVELS])
    ax.set_ylabel("Accuracy change (points)")
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title("Discarding stale samples, against keeping all of them (both with TIS)", loc="left", fontsize=12)
    save(fig, "drop")


def who(d):
    rows = [("No correction", "none"), ("PPO clip", "ppo"), ("TIS", "tis"), ("IcePop", "icepop")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.axvline(0, color=SUB, lw=1)
    for i, (name, c) in enumerate(rows):
        m, h, _, _ = contrast(d, key("coupled", corr=c), key("shuffled", corr=c))
        ax.errorbar(m[3], -i, xerr=h[3], fmt="o", ms=8, color=BLUE, lw=2)
        ax.text(m[3], -i + 0.2, f"{m[3]:+.1f} ± {h[3]:.1f}", ha="center", fontsize=10)
    ax.set_yticks([-i for i in range(4)], [r[0] for r in rows])
    ax.set_ylim(-3.5, 0.6)
    ax.set_xlabel("Accuracy on 32-token problems: long ones stale minus random ones stale (points)")
    ax.grid(axis="x", color=GRID)
    ax.set_title("Long problems do slightly worse when they are the stale ones", loc="left", fontsize=12)
    save(fig, "who")


if __name__ == "__main__":
    d = load()
    worker(), drop(d), who(d)
