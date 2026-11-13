"""把每组连拍跑一遍流水线，缓存每张照片的特征，供训练与评测复用。

缓存内容（`data/final/features/<gid>.json`）：

    {
      "gid": "g0001", "tier": "easy", "best": 0,
      "shots": [
        {"file": "IMG_0001.jpg", "rel": 3, "crop": [x1,y1,x2,y2],
         "features": {"quality":..., "aesthetic":..., "composition":..., ...}}
      ]
    }

特征提取是整个流程里最贵的一步（单图约 1.5~2 s），所以只做一次；
之后的训练、消融、评测都直接读缓存，秒级完成。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data" / "final"
GROUPS = DATA / "groups"
OUT = DATA / "features"

import argparse as _argparse


def _set_dirs(groups_dir: str | None, out_dir: str | None) -> None:
    global GROUPS, OUT
    if groups_dir:
        GROUPS = Path(groups_dir)
    if out_dir:
        OUT = Path(out_dir)


def _feature_one_group(task: tuple[str, str, str]) -> str:
    gid, groups_dir, out_dir = task
    GROUPS_LOCAL = Path(groups_dir)
    OUT_LOCAL = Path(out_dir)
    from framepick.candidates import generate_candidates
    from framepick.config import Config
    from framepick.features import candidate_features
    from framepick.fusion import fuse
    from framepick.io_utils import load_image
    from framepick.relative import group_relative
    from framepick.saliency import saliency_map

    meta = json.loads((GROUPS_LOCAL / gid / "meta.json").read_text(encoding="utf-8"))
    cfg = Config()
    cfg.verbose = False

    shots = []
    for i, s in enumerate(meta["shots"]):
        path = GROUPS_LOCAL / gid / s["file"]
        rgb, scale = load_image(path, max_side=cfg.work_size)
        sal = saliency_map(rgb)
        cands = generate_candidates(
            rgb, sal, grid=cfg.grid, max_candidates=cfg.max_candidates,
            min_side=cfg.min_side, dedup_iou=cfg.dedup_iou,
        )
        feats = [candidate_features(rgb, sal, c.box) for c in cands]
        utils = fuse(feats, mode="absolute")          # 第一阶段：图内选最优框
        k = int(max(range(len(utils)), key=lambda j: utils[j]))
        sub = rgb[
            int(cands[k].box[1]) : int(cands[k].box[3]),
            int(cands[k].box[0]) : int(cands[k].box[2]),
        ]
        f = dict(feats[k])
        f["_crop_area"] = float(
            (cands[k].box[2] - cands[k].box[0]) * (cands[k].box[3] - cands[k].box[1])
        ) / float(rgb.shape[0] * rgb.shape[1])
        f["_crop_util"] = float(utils[k])
        f["_n_cand"] = len(cands)
        f["_aspect"] = float(sub.shape[1]) / max(1.0, float(sub.shape[0]))
        shots.append(
            {
                "file": s["file"],
                "rel": int(meta["rel"][i]),
                "q": float(s["q"]),
                "crop": [int(v) for v in cands[k].box],
                "scale": float(scale),
                "features": {kk: float(vv) for kk, vv in f.items()},
            }
        )

    # 组内相对特征（曝光一致性 / 相对锐度 / 相对色彩）：必须看到整组才能算
    rel = group_relative([s["features"] for s in shots])
    for s, r in zip(shots, rel):
        s["features"].update(r)

    rec = dict(
        gid=gid, tier=meta["tier"], best=int(meta["best"]),
        best_file=meta["best_file"], gap=meta["gap"], shots=shots,
    )
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    (OUT_LOCAL / f"{gid}.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return gid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 4) - 1)))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--groups-dir", default=None, help="图片组目录（默认 data/final/groups）")
    ap.add_argument("--out-dir", default=None, help="特征输出目录（默认 data/final/features）")
    args = ap.parse_args()
    _set_dirs(args.groups_dir, args.out_dir)

    gids = sorted(p.name for p in GROUPS.iterdir() if p.is_dir())
    if not args.force:
        gids = [g for g in gids if not (OUT / f"{g}.json").exists()]
    print(f"[feat] 待处理 {len(gids)} 组，进程数 {args.workers}")

    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        tasks = [(g, str(GROUPS), str(OUT)) for g in gids]
        for gid in ex.map(_feature_one_group, tasks, chunksize=1):
            done += 1
            if done % 10 == 0 or done == len(gids):
                el = time.time() - t0
                eta = el / done * (len(gids) - done)
                print(f"[feat] {done}/{len(gids)}  用时 {el:.0f}s  预计剩余 {eta:.0f}s")
    print(f"[ok  ] 完成 {done} 组，特征缓存于 {OUT}")


if __name__ == "__main__":
    main()
