"""生成期末报告用图：真实连拍组的选片结果（含难例）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from framepick.batch import load_ranker, load_weights  # noqa: E402
from framepick.pipeline import FramePick  # noqa: E402
from framepick.visualize import contact_sheet  # noqa: E402

DATA = ROOT / "data" / "final"
FIG = ROOT / "docs" / "figures"


def run(group_dir: Path, out_name: str) -> dict:
    wp = ROOT / "weights" / "final_bt.json"
    fp = FramePick(weights=load_weights(wp), ranker=load_ranker(wp))
    paths = sorted(group_dir.glob("*.jpg"))
    res = fp.run_series(paths, series_name=group_dir.name)
    sheet = contact_sheet(res, FIG / out_name, theme="light", cell=360)
    meta = json.loads((group_dir / "meta.json").read_text(encoding="utf-8"))
    top = res.ranking[0].file
    print(f"[{group_dir.name}] {meta['tier']}  选中 {top}  真值 {meta['best_file']}  "
          f"{'命中' if top == meta['best_file'] else '未命中'}  U={res.ranking[0].utility:.3f}")
    return {"group": group_dir.name, "tier": meta["tier"], "hit": top == meta["best_file"], "fig": sheet.name}


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    out = []
    # 常规档：g0003 是 hard 档；难评测集里挑一组
    for gid, name in (("g0003", "final_demo_hard.jpg"),):
        d = DATA / "groups" / gid
        if d.exists():
            out.append(run(d, name))
    vh = sorted((DATA / "groups_vh").glob("v*"))
    if vh:
        out.append(run(vh[0], "final_demo_veryhard.jpg"))
    (ROOT / "outputs" / "final" / "figures.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
