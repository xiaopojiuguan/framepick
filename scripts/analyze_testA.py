"""测试集 A 上的特征诊断：看哪些特征真的能预测"最完整的取景"。

背景（见 check_testA.py 的说明）：A 的候选都是同一张原图的不同裁剪，真值就是
原图本身，因此"正确答案"可由覆盖率还原。本脚本把每张候选的流水线特征和覆盖率
摆在一起，回答一个具体问题：

    我们训练的 7 维权重里，哪几维与"取景完整度"同向，哪几维在反向拉后腿？

会打印 Spearman 相关、以及几条"单特征就能达到多少命中率"的基线。

    python scripts/analyze_testA.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from framepick.batch import load_ranker, load_weights  # noqa: E402
from framepick.pipeline import FramePick  # noqa: E402

DIMS = ("quality", "aesthetic", "composition", "subject", "rel_lum", "rel_sharp", "rel_color")


def _read(path: Path) -> np.ndarray | None:
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE) if buf.size else None


_SIFT = cv2.SIFT_create(nfeatures=3000)
_BF = cv2.BFMatcher()


def coverage(cand: np.ndarray, gt: np.ndarray) -> float:
    kg, dg = _SIFT.detectAndCompute(gt, None)
    kc, dc = _SIFT.detectAndCompute(cand, None)
    if dc is None or dg is None or len(kc) < 8 or len(kg) < 8:
        return 0.0
    matches = _BF.knnMatch(dc, dg, k=2)
    good = [
        a for a, b in ((m[0], m[1]) for m in matches if len(m) == 2)
        if a.distance < 0.75 * b.distance
    ]
    if len(good) < 4:
        return 0.0
    src = np.float32([kc[a.queryIdx].pt for a in good]).reshape(-1, 1, 2)
    dst = np.float32([kg[a.trainIdx].pt for a in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None:
        return 0.0
    return float((cv2.warpPerspective(cand, H, (gt.shape[1], gt.shape[0])) > 0).mean())


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 1e-9 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=str(ROOT.parent / "测试集"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "final" / "testA_features.csv"))
    args = ap.parse_args()

    wp = ROOT / "weights" / "final_bt.json"
    fp = FramePick(weights=load_weights(wp), ranker=load_ranker(wp))

    rows = []
    testset = Path(args.testset)
    for gdir in sorted(p for p in testset.iterdir() if p.is_dir()):
        gt = _read(gdir / "GT.jpg")
        if gt is None:
            continue
        paths = sorted(gdir.glob("*.png"))
        res = fp.run_series(paths, series_name=gdir.name)
        by_name = {Path(r.file).name: r for r in res.ranking}
        for p in paths:
            r = by_name.get(p.name)
            if r is None:
                continue
            img = _read(p)
            cov = coverage(img, gt) if img is not None else 0.0
            rec = {"group": gdir.name, "file": p.name, "coverage": cov,
                   "pixels": float(img.shape[0] * img.shape[1]) if img is not None else 0.0,
                   "aspect": float(img.shape[1] / img.shape[0]) if img is not None else 0.0}
            for d in DIMS:
                rec[d] = float(r.features.get(d, 0.0))
            rec["utility"] = float(r.utility)
            rows.append(rec)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    # 组内相关：把每组内去均值，避免"组间差异"虚假贡献相关
    keys = list(DIMS) + ["pixels", "aspect", "utility"]
    arr = {k: [] for k in keys}
    label = []
    for g in sorted({r["group"] for r in rows}):
        sub = [r for r in rows if r["group"] == g]
        for k in keys:
            v = np.array([r[k] for r in sub], dtype=float)
            arr[k].extend(list(v - v.mean() if v.std() > 1e-12 else v))
        cv_ = np.array([r["coverage"] for r in sub], dtype=float)
        label.extend(list(cv_ - cv_.mean() if cv_.std() > 1e-12 else cv_))

    y = np.array(label)
    print(f"{'特征':12s} {'组内Spearman':>12s}")
    print("-" * 28)
    for k in keys:
        print(f"{k:12s} {spearman(np.array(arr[k]), y):>12.3f}")

    # 单特征基线：每组取该特征最大的那张，看是否就是覆盖率最大
    def hit_rate(key: str, sign: float = 1.0) -> float:
        hits = 0
        groups = sorted({r["group"] for r in rows})
        for g in groups:
            sub = [r for r in rows if r["group"] == g]
            best_cov = max(s["coverage"] for s in sub)
            pick = max(sub, key=lambda s: sign * s[key])
            hits += int(abs(pick["coverage"] - best_cov) < 1e-9)
        return hits / len(groups)

    print("\n单特征 Top-1 命中率：")
    for k in keys:
        print(f"  {k:12s} {hit_rate(k):.3f}")
    print(f"  当前 utility  {hit_rate('utility'):.3f}")
    print(f"\nCSV -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
