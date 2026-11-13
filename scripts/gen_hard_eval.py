"""生成"更难"的评测集：只用于评测，不参与训练。

主数据集的 hard 档（模糊 0.6~1.3 px、曝光偏差 6%~12%）对我的模型来说仍然偏容易，
Top-1 会顶到 100%，这样的数字没有说服力。这里再造一批更接近真实连拍的数字：

    最佳张与次佳张的差别只有 0.25~0.55 px 的轻微失焦、3%~5% 的曝光偏差

并且**用全新的母图**，与训练/验证/测试完全无重叠，因此可以在上面观察
"难度上去以后性能往哪掉"，而不会污染划分。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import gen_final_dataset as G  # noqa: E402

DATA = ROOT / "data" / "final"
VH = DATA / "groups_vh"

G.TIERS["veryhard"] = dict(blur=(0.25, 0.55), gain=(0.955, 0.975), noise=(0.0008, 0.0020))


def main() -> None:
    n = 20
    photos = G.download_parents(180)
    used = {
        json.loads((p / "meta.json").read_text(encoding="utf-8"))["parent"]
        for p in (DATA / "groups").iterdir()
        if p.is_dir() and (p / "meta.json").exists()
    }
    free = [p for p in photos if p.stem not in used]
    print(f"[vh ] 可用新母图 {len(free)} 张，取 {n} 张")
    if len(free) < n:
        raise SystemExit("新母图不足，先多下载一些")

    metas = []
    VH.mkdir(parents=True, exist_ok=True)
    for i, photo in enumerate(free[:n]):
        gid = f"v{i + 1:03d}"
        out = VH / gid
        if (out / "meta.json").exists():
            metas.append(json.loads((out / "meta.json").read_text(encoding="utf-8")))
            continue
        metas.append(G.build_group(photo, out, "veryhard", 990000 + i))

    gaps = [m["gap"] for m in metas]
    print(f"[vh ] 生成 {len(metas)} 组，最佳/次佳质量差 均值 {sum(gaps)/len(gaps):.1f}")


if __name__ == "__main__":
    main()
