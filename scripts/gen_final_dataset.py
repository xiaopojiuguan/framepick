"""生成期末验证数据集：真实照片 → 连拍组 + 真值。

为什么不用公开的 ATF 数据集直接训练/评测：ATF 的连拍是 5,953 组真实拍摄，但
它没有"哪一张最好"的逐张标注（只有组内用户二选一的偏好对），而且体积数十 GB。
本脚本用真实照片按**手持连拍的物理规律**合成序列，好处是：

1. 真值来自拍摄参数（曝光偏差、失焦程度、取景偏移），而不是来自我们自己的特征，
   不存在"用打分器给打分器出题"的循环；
2. 可以按难度分层（easy / medium / hard），观察性能随难度如何退化；
3. 体积可控、可复现（固定种子 + 母图缓存）。

退化项与真实连拍的对应关系：
- 取景窗口平移/缩放  → 手持时的构图漂移
- 曝光增益 / 白平衡   → 自动曝光在连拍间的抖动
- 离焦 + 运动模糊     → 对焦失败、快门过慢
- 噪声 + JPEG 重编码  → 高感光与机内压缩
"""

from __future__ import annotations

import argparse
import json
import math
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "final"
PARENTS = DATA / "parents"
GROUPS = DATA / "groups"

BASE_W, BASE_H = 1000, 750
N_SHOTS = 8

# 图源：Pexels（Pexels License，可免费使用、无需署名）。它的照片 ID 是整数，
# 因此在没有 API key 的情况下也能直接按 ID 拉图；不可用的 ID 返回 404，跳过即可。
PEXELS = "https://images.pexels.com/photos/{pid}/pexels-photo-{pid}.jpeg"


# ---------------------------------------------------------------- 下载母图


def _fetch_one(pid: int) -> Path | None:
    p = PARENTS / f"px{pid}.jpg"
    url = f"{PEXELS.format(pid=pid)}?auto=compress&cs=tinysrgb&w={BASE_W}&h={BASE_H}&fit=crop"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 framepick"})
        with urllib.request.urlopen(req, timeout=25) as r:
            data = r.read()
        if len(data) < 45000:  # 太小多半不是正常照片
            return None
        p.write_bytes(data)
        return p
    except Exception:  # noqa: BLE001
        return None


def download_parents(n: int, workers: int = 12) -> list[Path]:
    PARENTS.mkdir(parents=True, exist_ok=True)
    have = sorted(PARENTS.glob("px*.jpg"))
    if len(have) >= n:
        print(f"[dl ] 复用已有母图 {len(have)} 张")
        return have[:n]

    rng = random.Random(20260813)
    got = list(have)
    tries = 0
    while len(got) < n and tries < 40:
        tries += 1
        # 逐批随机采样 ID 并并发探测
        batch = rng.sample(range(1_200_000, 6_500_000), 120)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            res = [p for p in ex.map(_fetch_one, batch) if p is not None]
        got.extend(res)
        print(f"[dl ] 第 {tries} 批命中 {len(res)}，累计 {len(got)}/{n}")
    print(f"[dl ] 母图可用 {len(got)} 张")
    return got[:n]


# ---------------------------------------------------------------- 退化算子


def _motion_blur(arr: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    """沿给定角度的线性运动模糊（频域卷积，核为线段）。"""
    if length <= 1:
        return arr
    L = int(length)
    k = np.zeros((L, L), dtype=np.float32)
    c = (L - 1) / 2.0
    th = math.radians(angle_deg)
    for t in np.linspace(-c, c, L * 3):
        y = int(round(c + t * math.sin(th)))
        x = int(round(c + t * math.cos(th)))
        if 0 <= y < L and 0 <= x < L:
            k[y, x] = 1.0
    k /= k.sum()
    out = np.zeros_like(arr, dtype=np.float32)
    pad = L // 2
    for ch in range(arr.shape[2]):
        a = np.pad(arr[..., ch], pad, mode="edge")
        # 逐行移位累加，避免额外依赖
        acc = np.zeros_like(arr[..., ch], dtype=np.float32)
        for dy in range(L):
            for dx in range(L):
                if k[dy, dx] == 0:
                    continue
                acc += k[dy, dx] * a[dy : dy + arr.shape[0], dx : dx + arr.shape[1]]
        out[..., ch] = acc
    return np.clip(out, 0, 1)


def _defocus(arr: np.ndarray, radius: float) -> np.ndarray:
    if radius < 0.3:
        return arr
    im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    im = im.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(im, dtype=np.float32) / 255.0


def _exposure(arr: np.ndarray, gain: float, wb_r: float, wb_b: float) -> np.ndarray:
    out = arr * gain
    out[..., 0] *= wb_r
    out[..., 2] *= wb_b
    return np.clip(out, 0, 1)


def _jpeg_roundtrip(arr: np.ndarray, quality: int) -> np.ndarray:
    import io

    im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0


# ---------------------------------------------------------------- 组构造

# 难度 = 干扰张的退化强度与最佳张的差距
TIERS = {
    "easy": dict(blur=(2.0, 4.5), gain=(0.62, 0.78), noise=(0.012, 0.022)),
    "medium": dict(blur=(1.2, 2.4), gain=(0.76, 0.87), noise=(0.006, 0.013)),
    "hard": dict(blur=(0.6, 1.3), gain=(0.88, 0.94), noise=(0.003, 0.007)),
}


def build_group(photo: Path, out_dir: Path, tier: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    base = np.asarray(Image.open(photo).convert("RGB"), dtype=np.float32) / 255.0
    H, W = base.shape[:2]
    cfg = TIERS[tier]

    # 母图中心取景（好构图）：略微收紧，避免把画面边缘杂物带进来
    side = rng.uniform(0.86, 0.94)
    bw, bh = W * side, H * side
    x0 = (W - bw) * rng.uniform(0.42, 0.58)
    y0 = (H - bh) * rng.uniform(0.42, 0.58)

    shots: list[dict] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    best_i = int(rng.integers(0, N_SHOTS))  # 最佳张在组内的位置随机，避免"总是第一张"
    for i in range(N_SHOTS):
        # 取景漂移：最佳张最小，其余张更大
        jit = 0.004 if i == best_i else rng.uniform(0.012, 0.05)
        dx = rng.normal(0, jit) * bw
        dy = rng.normal(0, jit) * bh
        zoom = 1.0 if i == best_i else rng.uniform(0.94, 1.04)
        cw, ch = bw * zoom, bh * zoom
        x1 = float(np.clip(x0 + dx + (bw - cw) / 2, 0, W - cw))
        y1 = float(np.clip(y0 + dy + (bh - ch) / 2, 0, H - ch))
        crop = base[int(y1) : int(y1 + ch), int(x1) : int(x1 + cw)]
        if crop.shape[0] < 200 or crop.shape[1] < 200:
            crop = base[int(y0) : int(y0 + bh), int(x0) : int(x0 + bw)]

        if i == best_i:
            # 最佳张：对焦准、曝光准、无明显噪声
            blur_k, blur_r = 0.0, 0.0
            gain = float(rng.uniform(0.99, 1.02))
            wb_r, wb_b = float(rng.uniform(0.995, 1.005)), float(rng.uniform(0.995, 1.005))
            noise = float(rng.uniform(0.0005, 0.0015))
            motion = 0
        else:
            blur_r = float(rng.uniform(*cfg["blur"]))
            blur_k = float(rng.uniform(*cfg["blur"])) * 0.5
            # 一半欠曝、一半过曝；幅度由难度档决定
            if rng.random() < 0.5:
                gain = float(rng.uniform(cfg["gain"][0], cfg["gain"][1]))
            else:
                gain = float(1.0 / rng.uniform(cfg["gain"][0], cfg["gain"][1]))
            wb_r = float(1.0 + rng.normal(0, 0.02))
            wb_b = float(1.0 + rng.normal(0, 0.02))
            noise = float(rng.uniform(*cfg["noise"]))
            motion = int(rng.integers(0, 4)) if i % 3 == 0 else 0

        arr = crop.copy()
        if motion > 1:
            arr = _motion_blur(arr, motion + 1, float(rng.uniform(0, 180)))
        arr = _defocus(arr, blur_r)
        arr = _exposure(arr, gain, wb_r, wb_b)
        if noise > 0:
            arr = np.clip(arr + rng.normal(0, noise, arr.shape), 0, 1)
        arr = _jpeg_roundtrip(arr, int(rng.integers(88, 96)))

        name = f"IMG_{i + 1:04d}.jpg"
        Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(
            out_dir / name, quality=95
        )

        # 质量分：由退化参数直接算出（与选片算法无关）
        q = 100.0
        q -= 34.0 * min(1.0, blur_r / 3.0)
        q -= 10.0 * min(1.0, blur_k / 1.5)
        q -= 26.0 * min(1.0, abs(math.log(max(gain, 1e-3))) / 0.45)
        q -= 6.0 * min(1.0, abs(wb_r - 1) / 0.05 + abs(wb_b - 1) / 0.05)
        q -= 8.0 * min(1.0, noise / 0.02)
        q -= 12.0 * min(1.0, (abs(dx) + abs(dy)) / (0.05 * bw))
        shots.append(
            dict(
                file=name,
                gain=round(gain, 4),
                blur=round(blur_r, 3),
                motion=round(blur_k, 3),
                noise=round(noise, 5),
                jitter=round(float(abs(dx) / bw + abs(dy) / bh), 4),
                q=round(float(q), 3),
            )
        )

    # 真值 = 质量分最高的一张；相关度按组内分位给 3/2/1/0
    qs = np.array([s["q"] for s in shots])
    order = np.argsort(-qs)
    best = int(order[0])
    rel = [0] * N_SHOTS
    for rank, idx in enumerate(order):
        rel[idx] = 3 if rank == 0 else (2 if rank < 3 else (1 if rank < 5 else 0))

    meta = dict(
        parent=photo.stem,
        tier=tier,
        seed=seed,
        n=N_SHOTS,
        best=int(best),
        best_file=shots[best]["file"],
        rel=rel,
        shots=shots,
        gap=round(float(qs[order[0]] - qs[order[1]]), 2),
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=120)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    photos = download_parents(args.groups)
    if not photos:
        raise SystemExit("没有下载到母图，检查网络")

    tiers = ["easy", "medium", "hard"]
    metas = []
    for gi, photo in enumerate(photos):
        gid = f"g{gi + 1:04d}"
        out_dir = GROUPS / gid
        if (out_dir / "meta.json").exists() and not args.force:
            metas.append(json.loads((out_dir / "meta.json").read_text(encoding="utf-8")))
            continue
        tier = tiers[gi % 3]
        metas.append(build_group(photo, out_dir, tier, args.seed + gi))
        if (gi + 1) % 20 == 0:
            print(f"[gen] {gi + 1}/{len(photos)}")

    # 组级划分：同一母图只出现在一个划分里
    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(metas))
    rng.shuffle(idx)
    n = len(metas)
    n_tr, n_va = int(n * 0.7), int(n * 0.15)
    split = {
        "train": [metas[i]["parent"] for i in idx[:n_tr]],
        "val": [metas[i]["parent"] for i in idx[n_tr : n_tr + n_va]],
        "test": [metas[i]["parent"] for i in idx[n_tr + n_va :]],
    }
    (DATA / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")

    from collections import Counter

    print(f"[ok ] 组数 {n} | 难度 {dict(Counter(m['tier'] for m in metas))}")
    print(f"[ok ] 划分 train={len(split['train'])} val={len(split['val'])} test={len(split['test'])}")
    gaps = [m["gap"] for m in metas]
    print(f"[ok ] 组内最佳/次佳质量差: 均值 {np.mean(gaps):.1f} 中位 {np.median(gaps):.1f}")


if __name__ == "__main__":
    main()
