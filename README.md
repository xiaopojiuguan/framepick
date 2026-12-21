# FramePick · 智能选片系统

> 机器视觉课程大作业（2026 期中 + 期末）— 给定同一场景拍摄的一组照片，自动选出最具美感、最值得保留的一张，并给出**最优取景框**与可解释理由。

![status](https://img.shields.io/badge/status/final%20delivered-brightgreen) ![python](https://img.shields.io/badge/python-3.9%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

## 0. 期末交付物

| 交付 | 位置 |
| --- | --- |
| 可执行文件（双击即用，无需 Python） | [`dist/FramePick.exe`](dist/) — 用 `python packaging/build_exe.py` 重新打包 |
| 批量选片 CLI（测试集 A/B 通用） | `python scripts/predict.py --input <组目录> --out result.csv`（默认包含 GT.jpg；评测时加 `--exclude-gt`） |
| 期末报告 PDF | [`docs/期末报告.pdf`](docs/期末报告.pdf) |
| 课堂展示 PPT | [`docs/期末展示.pptx`](docs/期末展示.pptx) |
| 训练好的权重（7 个参数） | `weights/final_bt.json` |

---

## 1. 问题一句话

同一场景连拍的一组照片差异极小（构图微移、表情/姿态变化、曝光抖动、轻微失焦），**绝对美学分数会失效**——它们几乎打出相同的分。因此我们把任务定义为**组内相对排序**（within-series relative ranking），并在此之上引入**取景框优化**：不仅选哪张，还选"怎么框"。

## 2. 系统流程

```
一组同场景照片
      │
      ▼
① 预处理      去重 / EXIF 校正 / 长边归一化 / 清晰度-曝光快速筛查
      │
      ▼
② 候选生成    全图 + 主体框外扩 + 三分法对齐网格 + 多尺度多宽高比滑窗 → NMS
      │
      ▼
③ 候选评价    技术质量 ‖ 美学模型 ‖ 构图规则 ‖ 多模态大模型语义打分
      │
      ▼
④ 融合与排序  特征融合 w·φ → Bradley-Terry / LambdaRank 组内排序 → Top-1 (+Top-K 备选)
      │
      ▼
⑤ 输出        最佳照片 + 取景框 + 分数拆解 + 自然语言理由
```

## 3. 快速开始

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e .            # 安装为可编辑包（也可用 pip install -r requirements.txt + PYTHONPATH=src）

# 生成一组合成演示图（无需任何数据集）
python scripts/make_demo_data.py

# 跑完整流程，输出排序结果与拼图
python scripts/run_demo.py --input data/sample/series_01 --out outputs/demo

# 或者用 Web 界面
python app/gradio_app.py
```

命令行：

```bash
framepick --input data/sample/series_01 --out outputs/run01 --topk 3
# 未安装时等价写法：PYTHONPATH=src python -m framepick.cli --input ... 
```

输出示例（`outputs/run01/result.json`）：

```json
{
  "series": "series_01",
  "best": {
    "file": "IMG_003.jpg",
    "crop": [82, 140, 1132, 844],
    "scores": {"quality": 0.71, "aesthetic": 0.64, "composition": 0.83, "semantic": 0.70},
    "utility": 0.72,
    "reason": "主体完整且位于右三分线，背景留白充足，焦点锐利，无高光溢出。"
  },
  "ranking": [["IMG_003.jpg", 0.72], ["IMG_007.jpg", 0.68], ["IMG_001.jpg", 0.55]]
}
```

## 4. 效果预览

**真实照片**上的候选框生成与最优裁剪（左：原图 + Top-4 候选框，红为最优；中：谱残差显著性；右：最终裁剪）：

![real candidates](docs/figures/real_candidates.jpg)

以真实照片为底合成的 8 张连拍，走完整流水线后的组内排序（金框为系统选出的 BEST，红框为图内最优取景框）：

![real group](docs/figures/real_group.jpg)

生成这两张图（会缓存照片到 `data/real/`）：

```bash
python scripts/make_real_figures.py
```

在合成连拍上跑出来的联系表（红框为算法给出的最优取景框，黄框为 BEST）：

![demo](docs/figures/demo_series01.jpg)

系统输出示例（`outputs/run01/result.json`）：

```json
{
  "series": "series_01",
  "best": {
    "file": "IMG_001.jpg",
    "crop": [307, 279, 1024, 682],
    "utility": 0.721,
    "scores": {"quality": 0.714, "aesthetic": 0.573, "composition": 0.710, "subject": 0.592},
    "reason": "组内最优：主体居中、画面稳定，焦点锐利，曝光正常，主体完整未被裁断。"
  },
  "ranking": [["IMG_001.jpg", 0.721], ["IMG_003.jpg", 0.607], ["IMG_002.jpg", 0.582]]
}
```

## 5. 目录结构

```
framepick/            核心库
  candidates.py       候选取景框生成（多尺度 + 构图先验 + NMS）
  features.py         技术质量 / 构图 / 显著性特征（纯 numpy）
  saliency.py         谱残差显著性（Hou & Zhang, 2007）
  relative.py         组内相对特征（rel_lum / rel_sharp / rel_color）+ 组内排序
  scorers/            评分器：heuristic / nima / clip-aesthetic / vlm
  fusion.py           特征融合（可学习权重）
  ranker.py           Bradley-Terry 偏好排序 + 评价指标
  batch.py            批量选片：目录扫描 / 分组 / CSV 输出
  pipeline.py         端到端流水线
  cli.py              命令行入口
app/gui.py            tkinter 图形界面（打包为 dist/FramePick.exe）
scripts/
  gen_final_dataset.py 构造 120 组受控连拍（真实照片 + 物理退化，真值可解析）
  gen_hard_eval.py     构造 20 组压力测试集（亚像素级差异）
  build_features.py    多进程特征缓存
  train_final.py       Bradley-Terry 训练，产出 weights/final_bt.json
  evaluate_final.py    8 组消融 + 难度分层 + 压力测试
  predict.py           批量选片 CLI（测试集 A/B 通用）
  make_deck_charts.py  PPT 用的深色版图表
  build_report.py      报告 Markdown → HTML → PDF
packaging/build_exe.py PyInstaller 单文件打包
data/final/           自建数据集（groups/ 与 parents/ 不入库，可用脚本重建）
weights/              训练产物 final_bt.json（7 个权重）
projects/             PPT 工程（SVG 源 + 设计规格 + 讲稿）
docs/                 期中/期末报告、PPT、图表
tests/                单元测试
```

## 6. 报告与展示

| 交付物 | 路径 | 说明 |
| --- | --- | --- |
| 期末报告 | [`docs/期末报告.pdf`](docs/期末报告.pdf) · [`.md`](docs/期末报告.md) | 方法、数据、实验、系统实现、分工，13 页 |
| 课堂展示 PPT | [`docs/期末展示.pptx`](docs/期末展示.pptx) | 10 页，SVG 手绘版式，导出为原生可编辑形状 |
| 期中设计报告 | [`docs/设计报告.pdf`](docs/设计报告.pdf) | 问题定义与四条技术路线调研 |

重新生成：

```bash
python scripts/build_report.py 期末报告.md    # Markdown → HTML → PDF（本机 Chrome 无头打印）
python scripts/make_deck_charts.py            # PPT 用的深色版图表
```

## 7. 期末结果

**课程测试集 A（20 组 / 99 张，带真值）**：与真值一致 **17/20 = 0.850**，选中图落在候选前三 **19/20 = 0.950**。
一致性口径见 [`docs/提交说明_测试集.txt`](docs/提交说明_测试集.txt)：用 SIFT+RANSAC 单应矩阵把候选 warp 回
真值坐标系，覆盖率最大者即"答案"。

| 数据 | Top-1 | 说明 |
| --- | --- | --- |
| 课程测试集 A（多样取景） | **0.850** | 与真值一致，Top-3 0.950 |
| 自建受控集 18 组（同机位连拍） | 1.000 | 见下表 |
| 自建压力测试 20 组（亚像素差异） | 0.600 | 见下表 |

程序按**组内宽高比离散度**自动判断该用哪套权重（`weights/final_bt.json` 连拍 /
`weights/crop_bt.json` 多取景），无需人工指定。

自建数据集：120 组连拍 / 960 张（easy 40 / medium 40 / hard 40），另建 20 组压力测试 / 160 张。
按**组**划分 84 / 18 / 18 防止同场景泄漏。

| 方法 | Top-1 | NDCG@3 | 成对准确率 |
| --- | --- | --- | --- |
| 随机 | 0.222 | 0.457 | 0.530 |
| 仅技术质量 | 0.944 | 0.799 | 0.702 |
| 仅构图 | 0.111 | 0.395 | 0.518 |
| 手工权重 · 组内标准化 | 0.778 | 0.757 | 0.651 |
| **本文方法** | **1.000** | **0.844** | **0.720** |
| 压力测试（20 组，亚像素差异） | 0.600 | 0.688 | 0.611 |

学到的权重：`rel_sharp 0.718` / `quality 0.515` / `aesthetic 0.344` / `composition −0.137` /
`subject −0.120` / `rel_lum 0.007` / `rel_color −0.031`。全部可训练参数 **7 个**，
无神经网络权重，单张处理约 1 s。

## 8. 团队与分工

| 角色 | 姓名 | 学号 | 分工 |
| --- | --- | --- | --- |
| 组长 | 蒋锦宏 | 202493006 | 方法设计与实现、组内相对特征、排序训练、评测体系、报告与 PPT、打包与集成 |
| 组员 | 张满 | 202493002 | 数据集构造与质量校验（连拍退化模型、真值生成）、特征缓存与多进程加速 |
| 组员 | 章丞轩 | 202493001 | 图形界面与批量接口、可执行文件打包、图表与版式、复现实验校验 |

详细分工与 commit 记录见 [`docs/分工报告.md`](docs/分工报告.md)。

## 9. 许可

MIT License，见 [LICENSE](LICENSE)。

