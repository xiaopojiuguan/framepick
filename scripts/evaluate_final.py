"""期末评测与消融：在 test 划分上比较各路打分器。

指标（与作业要求对齐）：
* Top-1 命中率 —— 选中的那张是否就是构造时的最优张
* NDCG@3     —— 排序质量（相关度 3/2/1/0）
* 成对准确率 —— 任意两张谁更好判对的比例
* 选中图美感分（均值）与 Oracle 上界
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_final import (  # noqa: E402
    DIMS, FEAT, WEIGHTS, eval_groups, group_matrix, load_group, load_split, zscore_rows,
)

OUT = ROOT / "outputs" / "final"
HAND4 = np.asarray([0.30, 0.26, 0.30, 0.14])  # 期中冷启动权重（只覆盖 4 个基础维度）
HAND4 = HAND4 / HAND4.sum()
HAND = np.concatenate([HAND4, np.zeros(len(DIMS) - 4)])


def scores_for(rec: dict, mode: str, w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    X = group_matrix(rec, DIMS)
    if mode == "random":
        return rng.random(len(X))
    if mode == "rel" or mode.endswith("_rel"):
        X = zscore_rows(X)
    if mode.startswith("only_"):
        d = mode.split("_")[1]
        return X[:, DIMS.index(d)]
    return X @ w


def evaluate(recs: list[dict], name: str, mode: str, w: np.ndarray, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    top1 = ndcg = 0.0
    ok = n = 0
    sel, orc = [], []
    for rec in recs:
        s = scores_for(rec, mode, w, rng)
        top1 += float(int(np.argmax(s)) == rec["best"])
        rel = np.asarray([sh["rel"] for sh in rec["shots"]], dtype=np.float64)
        order = np.argsort(-s)[:3]
        gain = ((2.0 ** rel[order] - 1.0) / np.log2(np.arange(2, len(order) + 2))).sum()
        ideal_i = np.argsort(-rel)[:3]
        ideal = ((2.0 ** rel[ideal_i] - 1.0) / np.log2(np.arange(2, len(ideal_i) + 2))).sum()
        ndcg += float(gain / ideal) if ideal > 0 else 0.0
        q = np.asarray([sh["q"] for sh in rec["shots"]], dtype=np.float64)
        for i in range(len(q)):
            for j in range(i + 1, len(q)):
                if abs(q[i] - q[j]) < 1e-9:
                    continue
                n += 1
                ok += float((s[i] > s[j]) == (q[i] > q[j]))
        aes = np.asarray([sh["features"]["aesthetic"] for sh in rec["shots"]])
        sel.append(float(aes[int(np.argmax(s))]))
        orc.append(float(aes[rec["best"]]))
    k = max(1, len(recs))
    return dict(
        name=name, n=len(recs),
        top1=top1 / k, ndcg3=ndcg / k,
        pairwise=(ok / n) if n else float("nan"),
        aes_selected=float(np.mean(sel)), aes_oracle=float(np.mean(orc)),
    )


def bar_chart(rows: list[dict], out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return
    rows = [r for r in rows if r["name"] != "随机基线"]
    short = {"手工权重·绝对": "手工·绝对", "手工权重·组内标准化": "手工·组内",
             "学习权重·绝对": "学习·绝对", "本文方法（学习权重+组内标准化）": "本文方法"}
    labels = [short.get(r["name"], r["name"]) for r in rows]
    top1 = [r["top1"] for r in rows]
    nd = [r["ndcg3"] for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.6, 3.9), dpi=150)
    ax.bar(x - 0.19, top1, 0.38, label="Top-1 命中率", color="#1f4e79")
    ax.bar(x + 0.19, nd, 0.38, label="NDCG@3", color="#e67e22")
    for i, (a, b) in enumerate(zip(top1, nd)):
        ax.text(i - 0.19, a + 0.012, f"{a:.2f}", ha="center", fontsize=7.5, color="#123")
        ax.text(i + 0.19, b + 0.012, f"{b:.2f}", ha="center", fontsize=7.5, color="#7a3b00")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.14))
    ax.set_title("测试集消融对比（18 组 / 144 张）", fontsize=10, pad=26)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"[fig ] {out}")


def main() -> None:
    split = load_split()
    te = [load_group(g) for g in split["test"] if (FEAT / f"{g}.json").exists()]
    va = [load_group(g) for g in split["val"] if (FEAT / f"{g}.json").exists()]
    if not te:
        raise SystemExit("没有特征缓存，先跑 scripts/build_features.py")

    learned = json.loads((WEIGHTS / "final_bt.json").read_text(encoding="utf-8"))
    w_learn = np.asarray(learned["w_raw"], dtype=np.float64)
    print("学习权重:", dict(zip(DIMS, np.round(w_learn, 3))))

    configs = [
        ("随机基线", "random", np.zeros(len(DIMS))),
        ("仅技术质量", "only_quality", np.zeros(len(DIMS))),
        ("仅美学分", "only_aesthetic", np.zeros(len(DIMS))),
        ("仅构图", "only_composition", np.zeros(len(DIMS))),
        ("手工权重·绝对", "abs", HAND),
        ("手工权重·组内标准化", "rel", HAND),
        ("学习权重·绝对", "abs", w_learn),
        ("本文方法（学习权重+组内标准化）", "rel", w_learn),
    ]
    rows = [evaluate(te, n, m, w) for n, m, w in configs]
    print(f"\n=== 测试集（{len(te)} 组）")
    print(f"{'方法':<32}{'Top-1':>8}{'NDCG@3':>9}{'成对':>8}{'美感分':>9}")
    for r in rows:
        print(f"{r['name']:<32}{r['top1']:>8.3f}{r['ndcg3']:>9.3f}{r['pairwise']:>8.3f}{r['aes_selected']:>9.3f}")
    print(f"{'Oracle 上界':<32}{'1.000':>8}{'1.000':>9}{'—':>8}{rows[0]['aes_oracle']:>9.3f}")

    # 分难度
    print("\n=== 按难度分层（本文方法）")
    by_tier = {}
    for tier in ("easy", "medium", "hard"):
        sub = [r for r in te if r["tier"] == tier]
        if not sub:
            continue
        r = evaluate(sub, tier, "rel", w_learn)
        by_tier[tier] = r
        print(f"  {tier:<7} {r['n']:>2} 组  Top-1 {r['top1']:.3f}  NDCG@3 {r['ndcg3']:.3f}  成对 {r['pairwise']:.3f}")

    # 更难的一档：全新母图、退化幅度只有 hard 档的 1/3 左右（不参与训练）
    vh_dir = ROOT / "data" / "final" / "features_vh"
    vh = []
    if vh_dir.exists():
        vh = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(vh_dir.glob("*.json"))]
        print(f"\n=== 更难评测集（{len(vh)} 组，全新母图，未参与训练）")
        print(f"{'方法':<32}{'Top-1':>8}{'NDCG@3':>9}{'成对':>8}")
        rows_vh = []
        for name, mode, w in [
            ("随机基线", "random", np.zeros(len(DIMS))),
            ("仅技术质量", "only_quality", np.zeros(len(DIMS))),
            ("手工权重·组内标准化", "rel", HAND),
            ("本文方法", "rel", w_learn),
        ]:
            r = evaluate(vh, name, mode, w)
            rows_vh.append(r)
            print(f"{r['name']:<32}{r['top1']:>8.3f}{r['ndcg3']:>9.3f}{r['pairwise']:>8.3f}")
    else:
        rows_vh = []

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval.json").write_text(
        json.dumps({"test": rows, "by_tier": by_tier, "veryhard": rows_vh, "n_val": len(va)},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    bar_chart(rows, ROOT / "docs" / "figures" / "eval_bars.png")
    print(f"\n[save] {OUT / 'eval.json'}")


if __name__ == "__main__":
    main()
