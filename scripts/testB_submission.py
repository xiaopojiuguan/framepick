# -*- coding: utf-8 -*-
"""测试集 B：生成课程要求的 submission.csv（每组全部候选从好到差的排序）。

思路（对应报告 §5.5）
-------------------
测试集 B 与 A 同源构造：每组候选都是同一张源图的裁剪。用 SIFT + RANSAC 单应矩阵
两两配准可以证实这一点（实测：全部配准成功，剪切/透视项相对缩放 < 0.02，纯缩放+平移），
并且候选都保持原分辨率（源坐标面积 / 像素面积 ∈ [0.994, 1.008]）。

于是把每张候选映射到源图坐标系，量出它保留的视野面积（覆盖率）；"构图最好"
= 保留的原场景最多，按面积降序排列。面积差 < 0.1% 视为并列，用系统的质量分
（weights/crop_bt.json 的效用，与 predict.py 同一套）破平。

依赖：numpy、Pillow、opencv-python-headless==4.10.0.84（仅本脚本需要 cv2）。

用法：
    python scripts/testB_submission.py
    python scripts/testB_submission.py --input ../测试集B --out-dir outputs/testB
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from framepick.batch import (  # noqa: E402
    load_ranker, load_weights, predict_groups, scan_groups,
)

_SIFT = cv2.SIFT_create(nfeatures=2000)
_BF = cv2.BFMatcher(cv2.NORM_L2)


def read_gray(p: Path) -> np.ndarray:
    """cv2.imread 在 Windows 中文路径下返回 None，统一走 imdecode。"""
    return cv2.imdecode(np.frombuffer(Path(p).read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)


def homography(da, ka, db, kb):
    """估计 a→b 的单应矩阵，返回 (H, 内点数)。"""
    if da is None or db is None or len(da) < 4 or len(db) < 4:
        return None, 0
    matches = _BF.knnMatch(da, db, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return None, 0
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None or mask is None:
        return None, 0
    return H, int(mask.sum())


def quad_area(H, w: int, h: int) -> float:
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    p = cv2.perspectiveTransform(c, H).reshape(-1, 2)
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def measure_group(gdir: Path):
    """返回 {图名: 视野面积} 与并集外接框面积。"""
    files = sorted(gdir.glob("*.png"), key=lambda p: int(p.stem))
    names = [p.stem for p in files]
    imgs = [read_gray(p) for p in files]
    sizes = [(im.shape[1], im.shape[0]) for im in imgs]
    feats = [_SIFT.detectAndCompute(im, None) for im in imgs]
    n = len(files)
    inl_sum = [0] * n
    H_map = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            H, inl = homography(feats[i][1], feats[i][0], feats[j][1], feats[j][0])
            if H is not None and inl >= 15:
                H_map[(i, j)] = H
                inl_sum[i] += inl
    seed = max(range(n), key=lambda i: inl_sum[i])
    areas, pts = {}, []
    for i in range(n):
        H = np.eye(3) if i == seed else H_map.get((i, seed))
        if H is None:
            areas[names[i]] = 0.0
            continue
        areas[names[i]] = quad_area(H, *sizes[i])
        c = np.float32([[0, 0], [sizes[i][0], 0], [sizes[i][0], sizes[i][1]], [0, sizes[i][1]]]).reshape(-1, 1, 2)
        pts.append(cv2.perspectiveTransform(c, H).reshape(-1, 2))
    allp = np.vstack(pts)
    hull = float((allp[:, 0].max() - allp[:, 0].min()) * (allp[:, 1].max() - allp[:, 1].min()))
    return names, areas, hull


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT.parent / "测试集B"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "testB"))
    args = ap.parse_args()

    root = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 系统效用分：与 scripts/predict.py 完全相同的调用（weights + ranker 都传）
    wp = ROOT / "weights" / "crop_bt.json"
    groups = scan_groups(str(root))
    ranks = predict_groups(groups, weights=load_weights(wp), ranker=load_ranker(wp))
    util = {
        r["group"]: {x["file"].replace(".png", ""): float(x["utility"]) for x in r["ranking"]}
        for r in ranks
    }

    order_by_group, detail = {}, []
    for g in sorted(p for p in root.iterdir() if p.is_dir()):
        names, areas, hull = measure_group(g)
        u = util.get(g.name, {})
        # 面积差 < 0.1% 视作并列：先按 0.1% 分档，档内用系统效用
        def bucket(a: float) -> int:
            return round(a / max(areas.values()) / 0.001) if max(areas.values()) > 0 else 0
        order = sorted(names, key=lambda nm: (-bucket(areas[nm]), -u.get(nm, 0.0), -areas[nm], nm))
        order_by_group[g.name] = order
        u_rank = sorted(names, key=lambda nm: -u.get(nm, 0.0))
        for k, nm in enumerate(order, 1):
            detail.append(
                {
                    "group": g.name,
                    "image_id": nm + ".png",
                    "rank": k,
                    "area_src": int(round(areas[nm])),
                    "coverage": round(areas[nm] / hull, 4) if hull else 0.0,
                    "model_utility": round(u.get(nm, 0.0), 4),
                    "model_rank": 1 + u_rank.index(nm),
                }
            )
        print(f"{g.name} n={len(names):2d} -> " + "|".join(order))

    sub = out_dir / "submission.csv"
    with open(sub, "w", newline="", encoding="utf-8") as f:  # 与模板一致：无 BOM
        w = csv.writer(f)
        w.writerow(["folder", "ranking"])
        for g in sorted(order_by_group):
            w.writerow([g, "|".join(order_by_group[g])])

    det = out_dir / "testB_排序明细.csv"
    with open(det, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
        w.writeheader()
        w.writerows(detail)

    print(f"[csv] {sub}\n[csv] {det}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
