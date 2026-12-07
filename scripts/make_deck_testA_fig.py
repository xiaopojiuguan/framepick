"""生成课堂 PPT「分布失配」页用的三联对比图。

素材来自课程测试集 A 的某一组：真值 GT、视野占真值比例最高的一张、组内最锐
的一张。三张按同一画面高度并排，越紧的裁剪自然越窄 —— 投影上能直接看出
「裁得越狠、中心块拉普拉斯能量越高」，这正是把连拍权重直接搬到跨取景数据上
会系统性选反的原因。

输出三张独立 PNG（不拼成一张），由 SVG 按统一高度摆位，避免不同宽高比
各自留白导致的参差不齐。

    python scripts/make_deck_testA_fig.py --testdir <测试集根目录> --group A01
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DECK_IMAGES = ROOT / "projects" / "framepick_deck_ppt169_20261113" / "images"
OUT_H = 360  # 输出高度（SVG 里按 180 摆，2 倍图保证投影清晰）


def _save(src: Path, dst: Path, out_h: int) -> tuple[int, int]:
    im = Image.open(src).convert("RGB")
    s = out_h / im.height
    im = im.resize((round(im.width * s), out_h), Image.LANCZOS)
    im.save(dst)
    return im.width, im.height


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--testdir", required=True, help="课程测试集根目录")
    ap.add_argument("--group", default="A01")
    ap.add_argument("--features", default=str(ROOT / "outputs" / "final" / "testA_features.csv"))
    args = ap.parse_args()

    gdir = Path(args.testdir) / args.group
    rows = [r for r in csv.DictReader(open(args.features, encoding="utf-8-sig"))
            if r["group"] == args.group]
    full = max(rows, key=lambda r: float(r["coverage"]))
    sharp = max(rows, key=lambda r: float(r["rel_sharp"]))
    if sharp["file"] == full["file"]:
        sharp = sorted(rows, key=lambda r: float(r["rel_sharp"]))[-2]

    DECK_IMAGES.mkdir(parents=True, exist_ok=True)
    plan = [
        ("testA_gt.png", gdir / "GT.jpg", "真值"),
        ("testA_best.png", gdir / full["file"], "视野最大"),
        ("testA_sharp.png", gdir / sharp["file"], "最锐"),
    ]
    print(f"组 {args.group}")
    for name, src, tag in plan:
        w, h = _save(src, DECK_IMAGES / name, OUT_H)
        svg_w = round(w / 2)
        print(f"  {name:18s} <- {src.name:8s} {tag:6s} SVG 尺寸 {svg_w}×180")
    print(f"  视野最大 {full['file']}  coverage={float(full['coverage']):.3f}  "
          f"rel_sharp={float(full['rel_sharp']):.3f}")
    print(f"  最锐     {sharp['file']}  coverage={float(sharp['coverage']):.3f}  "
          f"rel_sharp={float(sharp['rel_sharp']):.3f}")


if __name__ == "__main__":
    main()
