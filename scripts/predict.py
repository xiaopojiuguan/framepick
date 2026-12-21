"""命令行批量选片：给一个目录，输出每组选中哪一张。

用法（测试集 A/B 通用）：

    python scripts/predict.py --input 测试集B --out 测试集B_选片结果.csv
    framepick --input 测试集B --out out.csv --weights weights/final_bt.json

目录结构：``测试集B/组1/*.jpg``、``测试集B/组2/*.jpg``（也支持单层目录按文件名前缀分组）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from framepick.batch import (  # noqa: E402
    detect_mode, load_ranker, load_weights, predict_groups, scan_groups, summary, write_csv,
)
from framepick.pipeline import FramePick  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="批量选片（每组选一张）")
    ap.add_argument("--input", required=True, help="测试集根目录（组为子目录）")
    ap.add_argument("--out", default="选片结果.csv", help="输出 CSV")
    ap.add_argument(
        "--weights", default=None,
        help="权重文件；默认按数据形态自动选 "
             "（weights/final_bt.json 连拍 / weights/crop_bt.json 多样取景）",
    )
    ap.add_argument(
        "--mode", choices=("auto", "burst", "crop"), default="auto",
        help="排序模式：burst=同机位连拍看技术质量，crop=同图多裁剪看完整度",
    )
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 组（调试用）")
    ap.add_argument(
        "--exclude", action="append", default=[], metavar="PAT",
        help="排除文件的 fnmatch 模式，可重复（如 --exclude 'GT.*'）",
    )
    ap.add_argument(
        "--exclude-gt", action="store_true",
        help="不把 GT.jpg（老师标注真值）当候选；做测试集 A 一致性评测时使用",
    )
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    exclude = list(args.exclude) + (["GT.*", "GT"] if args.exclude_gt else [])
    groups = scan_groups(args.input, exclude=tuple(exclude))
    if args.limit:
        groups = dict(list(groups.items())[: args.limit])
    print(f"[scan] {len(groups)} 组，{sum(len(v) for v in groups.values())} 张")

    mode = detect_mode(groups) if args.mode == "auto" else args.mode
    if args.weights:
        wp = Path(args.weights)
    else:
        wp = ROOT / "weights" / ("crop_bt.json" if mode == "crop" else "final_bt.json")
    print(f"[mode] {mode}  ->  {wp.name}")

    ranker = load_ranker(wp) if wp.exists() else None
    weights = load_weights(wp) if wp.exists() else None
    if ranker:
        print(f"[rank] 使用排序权重：{len(ranker['dims'])} 维")

    def _prog(i, total, name, best):
        if not args.quiet:
            print(f"  [{i}/{total}] {name} -> {best if best else '失败'}")

    results = predict_groups(groups, weights=weights, ranker=ranker, progress=_prog)
    out = write_csv(results, args.out)
    print(f"[done] {summary(results)}，用时 {time.time() - t0:.1f}s")
    print(f"[csv ] {out}")
    best_rows = [r for r in results if r.get("ranking")]
    for r in best_rows[:5]:
        print(f"  {r['group']}: {r['best']}  util={r['utility']:.3f}")


if __name__ == "__main__":
    main()
