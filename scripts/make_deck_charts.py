"""生成课堂展示用的深色版图表。

报告 PDF 用的是白底图（打印友好），PPT 是深色画布，白底图贴上去像"贴纸"。
这里用同一批结果数据重新画一套深色版，配色与 ``spec_lock.md`` 一致：

    python scripts/make_deck_charts.py
    → projects/<deck>/images/eval_bars.png
    → projects/<deck>/images/train_curve.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = next(ROOT.glob("projects/framepick_deck_*/images"), None)
if OUT is None:
    raise SystemExit("找不到 projects/framepick_deck_*/images")

BG = "#131C26"
FIELD = "#0A0F16"
GRID = "#1B2734"
TEXT = "#E9F0F7"
DIM = "#93A6B8"
CYAN = "#4CC2FF"
AMBER = "#FFB020"
PURPLE = "#7C5CFF"

plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "text.color": TEXT,
        "axes.labelcolor": DIM,
        "xtick.color": DIM,
        "ytick.color": DIM,
        "axes.edgecolor": GRID,
    }
)

SHORT = {
    "随机基线": "随机",
    "仅技术质量": "技术质量",
    "仅美学分": "美学分",
    "仅构图": "构图",
    "手工权重·绝对": "手工·绝对",
    "手工权重·组内标准化": "手工·组内",
    "学习权重·绝对": "学习·绝对",
    "本文方法（学习权重+组内标准化）": "本文方法",
}


def eval_bars() -> None:
    data = json.loads((ROOT / "outputs/final/eval.json").read_text(encoding="utf-8"))["test"]
    names = [SHORT.get(d["name"], d["name"]) for d in data]
    top1 = [d["top1"] for d in data]
    ndcg = [d["ndcg3"] for d in data]

    fig, ax = plt.subplots(figsize=(9.8, 2.9), dpi=300)
    x = range(len(names))
    w = 0.38
    b1 = ax.bar([i - w / 2 for i in x], top1, w, label="Top-1 命中率", color=CYAN)
    b2 = ax.bar([i + w / 2 for i in x], ndcg, w, label="NDCG@3", color=AMBER)

    for bars in (b1, b2):
        for r in bars:
            h = r.get_height()
            ax.text(
                r.get_x() + r.get_width() / 2,
                h + 0.018,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=TEXT,
            )

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("score", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=8.6, rotation=10)
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.14),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
    )
    fig.tight_layout()
    fig.savefig(OUT / "eval_bars.png")
    plt.close(fig)
    print("[ok] eval_bars.png")


def train_curve() -> None:
    log = json.loads((ROOT / "outputs/final/train_log.json").read_text(encoding="utf-8"))["rel"]
    ep = [r["epoch"] for r in log]
    loss = [r["loss"] for r in log]
    top1 = [r["val_top1"] for r in log]
    ndcg = [r["val_ndcg3"] for r in log]

    fig, ax = plt.subplots(figsize=(5.7, 2.85), dpi=300)
    ax.plot(ep, loss, color=CYAN, linewidth=2.4, label="train loss")
    ax.set_xlabel("epoch", fontsize=9)
    ax.set_ylabel("pairwise logistic loss", fontsize=9, color=CYAN)
    ax.tick_params(axis="y", colors=CYAN)
    ax.grid(color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)
    for side in ("top",):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["right"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)

    ax2 = ax.twinx()
    ax2.plot(ep, top1, color=AMBER, linewidth=2.0, label="val Top-1")
    ax2.plot(ep, ndcg, color=PURPLE, linewidth=1.8, linestyle="--", label="val NDCG@3")
    ax2.set_ylim(0, 1.02)
    ax2.set_ylabel("validation metric", fontsize=9, color=DIM)
    ax2.tick_params(axis="y", colors=DIM)
    for side in ("top", "left"):
        ax2.spines[side].set_visible(False)
    ax2.spines["right"].set_color(GRID)
    ax2.spines["bottom"].set_color(GRID)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        loc="center right",
        frameon=False,
        fontsize=8.6,
        labelcolor=TEXT,
    )
    ax.set_title("Bradley-Terry 训练过程（组内 z-score 特征）", fontsize=10, color=TEXT, pad=8)
    fig.tight_layout()
    fig.savefig(OUT / "train_curve.png")
    plt.close(fig)
    print("[ok] train_curve.png")


if __name__ == "__main__":
    eval_bars()
    train_curve()
