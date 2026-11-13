"""训练组内偏好排序模型（Bradley-Terry / pairwise logistic）。

核心思路（延续期中设计）：不学"一张图有多美"，而是学"同一组里 A 比 B 好多少"。
特征先在**组内做 z-score**（每条维度减本组均值、除本组标准差），再进线性打分器：

    P(i ≻ j) = σ( w · (z_i − z_j) )
    L = −Σ log P(i ≻ j) + λ‖w‖²

这样学出来的 w 是"相对偏好的方向"，与绝对美学尺度解耦——正是期中的核心论点。

输出：
  weights/final_bt.json         可被流水线直接加载的融合权重
  outputs/final/train_log.json  每轮 loss / 指标，可复现
  docs/figures/train_curve.png  训练曲线
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data" / "final"
FEAT = DATA / "features"
OUT = ROOT / "outputs" / "final"
WEIGHTS = ROOT / "weights"

DIMS = ("quality", "aesthetic", "composition", "subject", "rel_lum", "rel_sharp", "rel_color")
BASE_DIMS = ("quality", "aesthetic", "composition", "subject")


# ---------------------------------------------------------------- 数据


def load_split() -> dict[str, list[str]]:
    return json.loads((DATA / "split.json").read_text(encoding="utf-8"))


def load_group(gid: str) -> dict:
    return json.loads((FEAT / f"{gid}.json").read_text(encoding="utf-8"))


def group_matrix(rec: dict, dims=DIMS) -> np.ndarray:
    return np.asarray(
        [[float(s["features"].get(d, 0.0)) for d in dims] for s in rec["shots"]],
        dtype=np.float64,
    )


def zscore_rows(X: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    return (X - mu) / np.maximum(sd, eps)


def build_pairs(recs: list[dict], dims=DIMS, normalize: bool = True):
    """返回 (Xa, Xb, wgt)：每条样本是"a 优于 b"的特征差。"""
    A, B, W = [], [], []
    for rec in recs:
        X = group_matrix(rec, dims)
        if normalize:
            X = zscore_rows(X)
        q = np.asarray([s["q"] for s in rec["shots"]], dtype=np.float64)
        n = len(q)
        for i in range(n):
            for j in range(i + 1, n):
                if abs(q[i] - q[j]) < 1e-9:
                    continue
                a, b = (i, j) if q[i] > q[j] else (j, i)
                A.append(X[a])
                B.append(X[b])
                # 质量差越大，这一对越可信（轻微加权，避免完全由噪声对主导）
                W.append(math.sqrt(abs(q[a] - q[b]) / 20.0 + 0.5))
    return np.asarray(A), np.asarray(B), np.asarray(W)


# ---------------------------------------------------------------- 指标


def ndcg_at_k(scores: np.ndarray, rel: np.ndarray, k: int = 3) -> float:
    order = np.argsort(-scores)[:k]
    gains = (2.0 ** rel[order] - 1.0) / np.log2(np.arange(2, len(order) + 2))
    ideal = np.argsort(-rel)[:k]
    denom = ((2.0 ** rel[ideal] - 1.0) / np.log2(np.arange(2, len(ideal) + 2))).sum()
    return float(gains.sum() / denom) if denom > 0 else float("nan")


def eval_groups(recs: list[dict], w: np.ndarray, dims=DIMS, normalize: bool = True) -> dict:
    top1 = ndcg = 0.0
    pair_ok = pair_n = 0
    sel_aes, oracle_aes = [], []
    for rec in recs:
        X = group_matrix(rec, dims)
        if normalize:
            X = zscore_rows(X)
        s = X @ w
        top1 += float(int(np.argmax(s)) == rec["best"])
        rel = np.asarray([sh["rel"] for sh in rec["shots"]], dtype=np.float64)
        ndcg += ndcg_at_k(s, rel, 3)
        q = np.asarray([sh["q"] for sh in rec["shots"]], dtype=np.float64)
        for i in range(len(q)):
            for j in range(i + 1, len(q)):
                if abs(q[i] - q[j]) < 1e-9:
                    continue
                pair_n += 1
                pair_ok += float((s[i] > s[j]) == (q[i] > q[j]))
        aes = np.asarray([sh["features"]["aesthetic"] for sh in rec["shots"]])
        sel_aes.append(float(aes[int(np.argmax(s))]))
        oracle_aes.append(float(aes[rec["best"]]))
    n = max(1, len(recs))
    return dict(
        top1=top1 / n,
        ndcg3=ndcg / n,
        pairwise=(pair_ok / pair_n) if pair_n else float("nan"),
        aes_selected=float(np.mean(sel_aes)),
        aes_oracle=float(np.mean(oracle_aes)),
    )


# ---------------------------------------------------------------- 训练


def fit_bt(
    A: np.ndarray, B: np.ndarray, W: np.ndarray,
    lr: float = 0.06, epochs: int = 400, l2: float = 3e-3,
    val_recs: list[dict] | None = None, dims=DIMS, patience: int = 80,
) -> tuple[np.ndarray, list[dict]]:
    d = A.shape[1]
    w = np.zeros(d, dtype=np.float64)
    m = np.zeros(d)
    v = np.zeros(d)
    b1, b2, eps = 0.9, 0.999, 1e-8
    diff = A - B
    hist: list[dict] = []
    best_w, best_score, bad = w.copy(), -1.0, 0

    for ep in range(1, epochs + 1):
        z = diff @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = -(diff.T @ (W * (1.0 - p))) / W.sum() + 2.0 * l2 * w
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * (g * g)
        mh = m / (1 - b1 ** ep)
        vh = v / (1 - b2 ** ep)
        w -= lr * mh / (np.sqrt(vh) + eps)

        loss = float(
            -(W * np.log(np.clip(p, 1e-12, 1.0))).sum() / W.sum() + l2 * float(w @ w)
        )
        acc = float(((z > 0) == (W > 0)).mean())
        rec = dict(epoch=ep, loss=loss, pair_acc_train=acc)
        if val_recs is not None:
            mv = eval_groups(val_recs, w, dims)
            rec.update(val_top1=mv["top1"], val_ndcg3=mv["ndcg3"])
            score = mv["ndcg3"]
            if score > best_score + 1e-6:
                best_score, best_w, bad = score, w.copy(), 0
            else:
                bad += 1
        hist.append(rec)
        if val_recs is not None and bad >= patience:
            break

    return (best_w if val_recs is not None else w), hist


def to_fusion_weights(w: np.ndarray, dims=DIMS) -> dict:
    """把学到的 w 归一化成流水线用的 FusionWeights（权重和为 1，非负才是"证据"）。"""
    w = np.asarray(w, dtype=np.float64)
    w = np.maximum(w, 0.0)
    s = w.sum()
    if s <= 0:
        w = np.ones_like(w)
        s = w.sum()
    wn = w / s
    out = {}
    for d, v in zip(dims, wn):
        if d in BASE_DIMS:            # 只导出流水线 FusionWeights 认识的维度
            out[d] = float(round(v, 4))
    out["bias"] = 0.0
    return out


def plot_curve(hist: list[dict], out: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        print("[warn] 没有 matplotlib，跳过曲线")
        return
    ep = [h["epoch"] for h in hist]
    fig, ax1 = plt.subplots(figsize=(7.2, 3.6), dpi=150)
    ax1.plot(ep, [h["loss"] for h in hist], color="#1f4e79", lw=1.8, label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("pairwise logistic loss", color="#1f4e79")
    ax1.tick_params(axis="y", labelcolor="#1f4e79")
    ax1.grid(alpha=0.25)
    ax2 = ax1.twinx()
    if "val_top1" in hist[0]:
        ax2.plot(ep, [h["val_top1"] for h in hist], color="#c0392b", lw=1.6, label="val Top-1")
        ax2.plot(ep, [h["val_ndcg3"] for h in hist], color="#e67e22", lw=1.2, ls="--", label="val NDCG@3")
    ax2.set_ylabel("validation metric", color="#c0392b")
    ax2.tick_params(axis="y", labelcolor="#c0392b")
    ax2.set_ylim(0, 1.02)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8, frameon=False)
    ax1.set_title("Bradley-Terry 训练过程（组内 z-score 特征）", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"[fig ] {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=0.06)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--l2", type=float, default=3e-3)
    args = ap.parse_args()

    split = load_split()
    tr = [load_group(g) for g in split["train"] if (FEAT / f"{g}.json").exists()]
    va = [load_group(g) for g in split["val"] if (FEAT / f"{g}.json").exists()]
    te = [load_group(g) for g in split["test"] if (FEAT / f"{g}.json").exists()]
    print(f"[data] train {len(tr)} 组 / val {len(va)} 组 / test {len(te)} 组")

    t0 = time.time()
    A, B, W = build_pairs(tr)
    print(f"[data] 训练对 {len(A)} 条，特征维度 {A.shape[1]}")

    w_rel, hist = fit_bt(A, B, W, lr=args.lr, epochs=args.epochs, l2=args.l2, val_recs=va)
    print(f"[fit ] 收敛用时 {time.time() - t0:.1f}s，共 {len(hist)} 轮")

    # 对照：不做组内标准化（绝对特征）
    A2, B2, W2 = build_pairs(tr, normalize=False)
    w_abs, hist_abs = fit_bt(A2, B2, W2, lr=args.lr, epochs=args.epochs, l2=args.l2, val_recs=va)

    print("\n学到的权重（组内 z-score）:", {d: round(float(v), 3) for d, v in zip(DIMS, w_rel)})
    print("学到的权重（绝对特征）  :", {d: round(float(v), 3) for d, v in zip(DIMS, w_abs)})

    for name, recs in (("train", tr), ("val", va), ("test", te)):
        if not recs:
            continue
        a = eval_groups(recs, w_rel)
        b = eval_groups(recs, w_abs, normalize=False)
        print(
            f"[{name:5s}] rel: Top1 {a['top1']:.3f} NDCG@3 {a['ndcg3']:.3f} 成对 {a['pairwise']:.3f}"
            f" | abs: Top1 {b['top1']:.3f} NDCG@3 {b['ndcg3']:.3f}"
        )

    WEIGHTS.mkdir(parents=True, exist_ok=True)
    fw = to_fusion_weights(w_rel)
    (WEIGHTS / "final_bt.json").write_text(
        json.dumps(
            {
                "dims": list(DIMS),
                "w_raw": [float(v) for v in w_rel],
                "fusion_weights": fw,
                "train": dict(lr=args.lr, epochs=len(hist), l2=args.l2,
                              n_groups=len(tr), n_pairs=int(len(A))),
            },
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train_log.json").write_text(
        json.dumps({"rel": hist, "abs": hist_abs}, ensure_ascii=False), encoding="utf-8"
    )
    plot_curve(hist, ROOT / "docs" / "figures" / "train_curve.png")
    print(f"\n[save] {WEIGHTS / 'final_bt.json'}  fusion_weights={fw}")


if __name__ == "__main__":
    main()
