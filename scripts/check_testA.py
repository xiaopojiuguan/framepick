"""测试集 A 的真值还原与一致性检查。

用 SIFT + 单应矩阵看清了测试集 A 的真实构造：每组的候选 PNG **全部是同一张原图
的不同裁剪**——候选到 GT 的单应矩阵剪切成分为 0、透视项约 1e-6，即纯缩放+平移，
且 warp 回去后能覆盖 GT 的 65%~100%。GT.jpg 就是那张原图，候选是"裁掉了多少"的
不同方案。

于是"与真值是否一致"有了可量化的口径：**选中的裁剪在 GT 坐标系下覆盖了原图多大
比例**，覆盖越大越接近真值。本脚本按这个口径排序，回答两个问题：

1. 每组"正确答案"（覆盖率最大的候选）是哪张；
2. 我们系统按美学/技术质量选出的那张，在这个排名里排第几。

    python scripts/check_testA.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _read(path: Path) -> np.ndarray | None:
    # cv2.imread 在 Windows 上遇到中文路径返回 None，必须 fromfile + imdecode
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE) if buf.size else None


_SIFT = cv2.SIFT_create(nfeatures=3000)
_BF = cv2.BFMatcher()


def coverage(cand: np.ndarray, gt: np.ndarray) -> tuple[float, int]:
    """候选 warp 回 GT 坐标系后，覆盖 GT 的比例 + RANSAC 内点数。"""
    kg, dg = _SIFT.detectAndCompute(gt, None)
    kc, dc = _SIFT.detectAndCompute(cand, None)
    if dc is None or dg is None or len(kc) < 8 or len(kg) < 8:
        return 0.0, 0
    matches = _BF.knnMatch(dc, dg, k=2)
    good = [
        a for a, b in ((m[0], m[1]) for m in matches if len(m) == 2)
        if a.distance < 0.75 * b.distance
    ]
    if len(good) < 4:
        return 0.0, 0
    src = np.float32([kc[a.queryIdx].pt for a in good]).reshape(-1, 1, 2)
    dst = np.float32([kg[a.trainIdx].pt for a in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None or mask is None:
        return 0.0, 0
    warped = cv2.warpPerspective(cand, H, (gt.shape[1], gt.shape[0]))
    return float((warped > 0).mean()), int(mask.sum())


def load_result(path: Path) -> dict[str, str]:
    """{组名: 我们选中的文件名}"""
    out: dict[str, str] = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("image_id") and row.get("rank") == "1":
                out[row["group"]] = row["image_id"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=str(ROOT.parent / "测试集"))
    ap.add_argument("--result", default=str(ROOT / "outputs" / "final" / "testA_result.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "final" / "testA_gt_check.csv"))
    args = ap.parse_args()

    picked = load_result(Path(args.result))
    rows = []
    for gdir in sorted(p for p in Path(args.testset).iterdir() if p.is_dir()):
        gt = _read(gdir / "GT.jpg")
        if gt is None:
            continue
        scores = []
        for c in sorted(gdir.glob("*.png")):
            img = _read(c)
            if img is None:
                continue
            cov, inl = coverage(img, gt)
            scores.append({"file": c.name, "cov": cov, "inl": inl})
        if not scores:
            continue
        scores.sort(key=lambda d: (-d["cov"], -d["inl"]))
        chosen = picked.get(gdir.name, "")
        names = [s["file"] for s in scores]
        rank = names.index(chosen) + 1 if chosen in names else 0
        rows.append(
            {
                "group": gdir.name,
                "n_cand": len(scores),
                "answer": scores[0]["file"],
                "answer_cov": scores[0]["cov"],
                "chosen": chosen,
                "chosen_cov": next((s["cov"] for s in scores if s["file"] == chosen), 0.0),
                "gt_rank": rank,
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    print(f"{'组':5s} {'候选':>4s} {'答案(覆盖最大)':>13s} {'覆盖':>6s} "
          f"{'我们选的':>10s} {'覆盖':>6s} {'排名':>4s}")
    print("-" * 62)
    for r in rows:
        flag = "✓" if r["gt_rank"] == 1 else ("·" if 1 <= r["gt_rank"] <= 3 else "✗")
        print(
            f"{r['group']:5s} {r['n_cand']:4d} {r['answer']:>13s} {r['answer_cov']*100:5.1f}% "
            f"{r['chosen']:>10s} {r['chosen_cov']*100:5.1f}% {r['gt_rank']:>3d}{flag}"
        )
    n = len(rows)
    hit1 = sum(1 for r in rows if r["gt_rank"] == 1)
    hit3 = sum(1 for r in rows if 1 <= r["gt_rank"] <= 3)
    print("-" * 62)
    print(f"Top-1 一致: {hit1}/{n} = {hit1/n:.3f}")
    print(f"Top-3     : {hit3}/{n} = {hit3/n:.3f}")
    print(f"CSV -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
