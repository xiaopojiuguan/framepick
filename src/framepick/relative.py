"""组内相对特征 + 组内排序打分。

核心观察（也是本项目的中心论点）：一组连拍里，"哪一张更好"几乎完全由
**相对关系**决定——曝光相对本组中位亮度偏了多少、锐度相对本组最锐的那张差了
多少。绝对分数（比如"平均亮度是否接近 0.45"）在连拍里会失效：整组都偏暗时，
最亮的那张反而被误判为"曝光最好"。

因此这里提供两件事：

1. ``group_relative``：在一组照片之间计算 3 个相对特征
   - ``rel_lum``   与组内中位亮度的接近程度（曝光一致性）
   - ``rel_sharp`` 锐度相对组内最锐者的比例
   - ``rel_color`` 色彩相对组内最鲜艳者的比例
2. ``rank_group``：用训练得到的权重，对组内 z-score 特征线性打分并压到 [0,1]。
"""

from __future__ import annotations

import numpy as np

__all__ = ["group_relative", "rank_group", "REL_DIMS"]

REL_DIMS = ("rel_lum", "rel_sharp", "rel_color", "rel_area")


def group_relative(feats: list[dict], lum_tol: float = 0.10) -> list[dict]:
    """给定一组照片的特征字典，返回每张的相对特征（不修改入参）。"""
    n = len(feats)
    if n == 0:
        return []
    lum = np.asarray([float(f.get("raw_mean_lum", 0.5)) for f in feats], dtype=np.float64)
    lap = np.asarray([float(f.get("raw_lap_var", 0.0)) for f in feats], dtype=np.float64)
    col = np.asarray([float(f.get("colorfulness", 0.0)) for f in feats], dtype=np.float64)
    px = np.asarray([float(f.get("raw_pixels", 0.0)) for f in feats], dtype=np.float64)

    med = float(np.median(lum))
    lap_max = float(np.max(lap)) + 1e-12
    col_max = float(np.max(col)) + 1e-12

    out: list[dict] = []
    for i in range(n):
        # 连拍里多数帧曝光是准的，中位数就是最稳的参考
        rel_lum = float(np.exp(-((lum[i] - med) / max(lum_tol, 1e-6)) ** 2))
        rel_sharp = float(lap[i] / lap_max)
        rel_color = float(col[i] / col_max)
        # 相对面积：一组候选若是同一张原图的不同裁剪，像素数直接反映裁掉了多少。
        # 用对数比而不是线性比——面积差一个数量级时线性比会把其余帧全压成 0。
        if px.max() > 0:
            rel_area = float(
                np.clip(np.log(px[i] + 1e-9) / np.log(px.max() + 1e-9), 0.0, 1.0)
            )
        else:
            rel_area = 0.5
        out.append(
            {
                "rel_lum": rel_lum,
                "rel_sharp": rel_sharp,
                "rel_color": rel_color,
                "rel_area": rel_area,
                "burst_quality": float(0.45 * rel_sharp + 0.35 * rel_lum + 0.20 * rel_color),
            }
        )
    return out


def rank_group(feats: list[dict], dims: list[str], w: list[float], gain: float = 1.5) -> np.ndarray:
    """组内 z-score → 线性打分 → 再标准化 → sigmoid 压到 [0,1]。

    最后一步"再标准化"不是多余的：线性打分本身可能整体偏大，直接套 sigmoid
    会全部挤在 0.99 附近，看不出差距。按组内标准差归一后，效用才真正表示
    "这张比同组平均好多少个组内标准差"。
    """
    X = np.asarray([[float(f.get(d, 0.0)) for d in dims] for f in feats], dtype=np.float64)
    if len(X) == 0:
        return np.zeros(0)
    if len(X) == 1:
        # 组里只有一张时没有"组内比较"可言，z-score 恒为 0 会让效用在
        # sigmoid(0)=0.5 上悬着；这张必然是选中项，直接给满
        return np.ones(1)
    mu = X.mean(axis=0, keepdims=True)
    sd = np.maximum(X.std(axis=0, keepdims=True), 1e-6)
    Z = (X - mu) / sd
    s = Z @ np.asarray(w, dtype=np.float64)
    if len(s) > 1:
        sd_s = float(s.std())
        if sd_s > 1e-9:
            s = (s - float(s.mean())) / sd_s
    return 1.0 / (1.0 + np.exp(-gain * s))
