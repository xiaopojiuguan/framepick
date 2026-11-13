"""批量选片：把"一个目录 = 一批场景"跑成"每组选出哪一张"。

老师发布的测试集通常是 ``测试集/组名/图片*`` 的两级结构；本模块对目录结构做
尽量宽松的兼容：

* ``root/组A/1.jpg``、``root/组B/2.jpg``  —— 两级结构（推荐，也是默认）
* ``root/1.jpg`` 且文件名形如 ``组名_序号`` —— 一级结构，按前缀分组

输出统一为 CSV：``group,image_id,rank,utility,reason``，其中每组 rank=1 的那行
就是"选片结果"。
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterable, Sequence

from .fusion import FusionWeights
from .io_utils import IMAGE_EXTS
from .pipeline import FramePick

__all__ = ["scan_groups", "load_weights", "load_ranker", "predict_groups", "write_csv"]


def _images_in(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def scan_groups(root: str | Path) -> dict[str, list[Path]]:
    """扫描目录，返回 {组名: [图片路径...]}。"""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"目录不存在：{root}")

    subdirs = [d for d in sorted(root.iterdir()) if d.is_dir() and _images_in(d)]
    if subdirs:
        return {d.name: _images_in(d) for d in subdirs}

    # 一级结构：按文件名前缀（第一段）分组
    files = _images_in(root)
    groups: dict[str, list[Path]] = {}
    for p in files:
        m = re.match(r"^([^_\-\s]+)", p.stem)
        key = m.group(1) if m else p.stem
        groups.setdefault(key, []).append(p)
    return groups


def load_weights(path: str | Path | None) -> FusionWeights | None:
    """从训练产物里读融合权重；None 表示用内置的冷启动权重。"""
    if not path:
        return None
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    payload = d.get("fusion_weights", d)
    return FusionWeights.from_dict(payload)


def load_ranker(path: str | Path | None) -> dict | None:
    """读组内相对排序模型（dims + 权重），供 FramePick(ranker=...) 使用。"""
    if not path:
        return None
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if "dims" not in d or "w_raw" not in d:
        return None
    return {"dims": list(d["dims"]), "w": [float(x) for x in d["w_raw"]], "gain": 1.5}


def predict_groups(
    groups: dict[str, list[Path]],
    weights: FusionWeights | None = None,
    ranker: dict | None = None,
    progress=None,
) -> list[dict]:
    """对每个组跑流水线，返回逐组结果（已按效用降序）。"""
    fp = FramePick(weights=weights, ranker=ranker)
    out: list[dict] = []
    total = len(groups)
    for i, (name, paths) in enumerate(groups.items(), 1):
        try:
            res = fp.run_series(paths, series_name=name)
        except Exception as exc:  # noqa: BLE001
            out.append({"group": name, "error": str(exc), "ranking": []})
            if progress:
                progress(i, total, name, None)
            continue
        best = res.ranking[0]
        out.append(
            {
                "group": name,
                "best": best.file,
                "utility": float(best.utility),
                "crop": list(best.box),
                "reason": best.reason,
                "ranking": [
                    {"file": r.file, "utility": float(r.utility), "path": r.path}
                    for r in res.ranking
                ],
            }
        )
        if progress:
            progress(i, total, name, best.file)
    return out


def write_csv(results: Iterable[dict], out_csv: str | Path, with_reason: bool = True) -> Path:
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        head = ["group", "image_id", "rank", "utility"]
        if with_reason:
            head.append("reason")
        w.writerow(head)
        for rec in results:
            if not rec.get("ranking"):
                w.writerow([rec["group"], "", "", "", rec.get("error", "")])
                continue
            for i, r in enumerate(rec["ranking"], 1):
                row = [rec["group"], r["file"], i, f"{r['utility']:.4f}"]
                if with_reason:
                    row.append(rec.get("reason", "") if i == 1 else "")
                w.writerow(row)
    return out_csv


def summary(results: Sequence[dict]) -> str:
    ok = [r for r in results if r.get("ranking")]
    return f"共 {len(results)} 组，成功 {len(ok)} 组"
