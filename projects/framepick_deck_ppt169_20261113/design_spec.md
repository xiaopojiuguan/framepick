# FramePick 智能选片 — Design Spec

## I. Project Information

| 项 | 值 |
| --- | --- |
| 项目名 | FramePick 智能选片（期末课堂展示） |
| 来源文档 | `sources/期末报告.md`（本组自撰，120 组自建连拍 + 20 组压力测试） |
| 页数 | 10 页 |
| 场合 | 机器视觉课程终期课堂展示，约 8 分钟讲述 + 现场跑 exe |
| 受众 | 课程教师与同班同学（懂 CV 基础，未读过本组报告） |
| 核心信息 | 连拍选片的关键不是"评美"，而是"组内相对"：把相对量做进特征，7 个参数就能在受控测试集上做到 Top-1 1.000 |
| 沟通模式 | `instructional` — 先立问题，再拆两阶段，逐层给证据 |
| 视觉风格 | `dark-tech` — 深色画布、发光强调、几何精确；投影对比最强 |
| 颜色 | 深蓝黑底 + 青主色 + 琥珀强调（琥珀只给"最优/BEST/关键数字"） |
| Content Strategy | 比报告更精简：只保留问题定义、方法主干、关键指标与结论，不引入报告之外的新事实。报告里的消融表压缩为一张柱状图 + 四个数字；三篇指定文献只在讲方法时一句带过，不单独占页。 |

## II. Canvas Specification

- 格式：PPT 16:9
- viewBox：`0 0 1280 720`
- 安全边距：左右 80，上 64，下 68（页脚基线 y=692）

## III. Visual Theme

### Theme Style

`dark-tech`：深色场 + 单一发光强调色，形状语言是直角面板与 1px 细线，不加阴影、不加渐变堆叠，只用两种"面板"（`surface` 实底 / `border` 描边空底）区分层级。留白靠版心与行距，不靠卡片堆。

### Color Scheme

| 角色 | HEX | 用途 |
| --- | --- | --- |
| bg | `#0A0F16` | 画布底 |
| secondary_bg | `#131C26` | 次级区块 |
| surface | `#182330` | 面板实底 |
| primary | `#4CC2FF` | 主强调：阶段名、公式、图标 |
| accent | `#FFB020` | 琥珀强调：BEST、关键数字、警示 |
| secondary_accent | `#7C5CFF` | 第二强调：相对特征组、次要数据系列 |
| text | `#E9F0F7` | 正文与标题 |
| text_secondary | `#93A6B8` | 注释、页脚、单位 |
| border | `#22303D` | 分隔线、面板描边 |
| grid | `#1B2734` | 图表网格、非强调刻度 |

配色纪律：一页内最多 3 个色相（青 / 琥珀 / 紫），琥珀每页不超过 2 处，避免"处处强调"。

## IV. Typography System

### Font Plan

- 默认：`"Microsoft YaHei", Arial, sans-serif`（标题与正文同族，靠字重与字号分层，符合 dark-tech 的"几何精确"）
- 等宽：`Consolas, "Courier New", monospace` — 只用于指标名（`rel_sharp`、`Top-1`）、文件名、命令

| 角色 | 字号 (px) | 说明 |
| --- | --- | --- |
| hero_number | 96 | 封面与结论页的大数字 |
| title | 44 | 页标题 |
| subtitle | 36 | 封面副标题 |
| body / lead | 32 | 正文与每页核心断言 |
| table | 22 | 表格正文、面板内小标题 |
| annotation | 20 | 图注、面板注释、数据标签 |
| footnote | 16 | 页脚、来源、单位 |

### Font Size Hierarchy

按"标题 → 核心断言 → 支撑 → 注释"四级递减；表格与图注掉到 `table`/`annotation` 档，保证 32px 正文不被挤掉。

## V. Layout Principles

### Page Structure

统一页眉：左上 kicker（章节号，18px，primary）→ 页标题（44px）→ 1px 分隔线（y=150）→ 版心。页脚：左"FramePick · 机器视觉 2026 期末"，右页码，均 16px `text_secondary`。

### Layout Pattern Library

- 封面：左文右图（8 帧连拍缩略图，1 帧琥珀高亮）
- 问题页：左大断言 + 右三条要点（breathing，无卡片网格）
- 流程页：两段式横向流程（两个大面板 + 箭头）
- 方法页：左公式 / 右解释，或三列并列
- 数据页：左图右数，或上图下注
- 结论页：大数字横排 + 交付清单

### Spacing Specification

版心 1120×470（x 80–1200，y 150–620）；面板内边距 28；面板间距 28；行距 1.55。

## VI. Icon Usage Specification

### Source

- 库：`tabler-filled`（唯一，不混用）
- 清单：`crop-landscape`、`keyframe-align-center`、`photo`、`scale`、`adjustments-horizontal`、`stack-2`、`chart-area-line`、`alert-triangle`、`bolt`、`gauge`、`circle-check`、`circle-number-1`、`circle-number-2`、`circle-number-3`、`chevron-right`、`star`

### Recommended Icon List

| 页面 | 图标 | 语义 |
| --- | --- | --- |
| P03 | `stack-2` / `circle-number-1` / `circle-number-2` | 两阶段 |
| P04 | `crop-landscape` | 取景框 |
| P05 | `scale` | 定标 |
| P06 | `adjustments-horizontal` | 相对特征 |
| P07 | `chart-area-line` | 训练曲线 |
| P08 | `chart-area-line` | 消融 |
| P09 | `alert-triangle` | 失败分析 |
| P10 | `bolt` / `gauge` / `circle-check` | 速度 / 参数量 / 交付 |

## VII. Visualization Reference List

| 页 | 图 | 类型 | 说明 |
| --- | --- | --- | --- |
| P03 | 两阶段流程图 | process-diagram | 原生 SVG 绘制，不用模板 |
| P06 | 三列特征卡 | comparison | 原生 SVG |
| P08 | `images/eval_bars.png` | 已有柱状图 | 直接嵌入，no-crop |

无 `templates/charts/` 匹配，全部自绘或复用已有 PNG。

## VIII. Image Resource List

| Filename | Dimensions | Ratio | Purpose | Type | Layout pattern | Acquire Via | Status | Reference | text_policy | page_role |
| --------- | --------- | ----- | ------- | ---- | -------------- | ----------- | ------ | --------- | ----------- | --------- |
| real_candidates.jpg | 1592×566 | 2.81 | 展示三路候选框合成与第一阶段选出的最优裁剪 | Diagram | #1 full-bleed band + caption below | user | Existing | 报告图 1：真实照片上的候选框生成三联图 |  |  |
| train_curve.png | 1080×540 | 2.00 | BT 训练收敛曲线 | Diagram | #44 image right + native block left | user | Existing | 报告图 3：训练损失与验证 Top-1 |  |  |
| eval_bars.png | 1140×585 | 1.95 | 八组消融对比 | Diagram | #1 full-bleed band + KPI row above | user | Existing | 报告图 2：测试集消融对比 |  |  |
| demo_veryhard.jpg | 1144×1282 | 0.89 | 压力测试中判错的一组，用于失败分析 | Photography | #29 side image + text column | user | Existing | 报告图 5：压力测试组 IMG_0007 vs IMG_0006 |  |  |

四张图均为本组实验产物（Status: Existing），无需 AI 生成、无需署名。

## IX. Content Outline

### Part 1: 问题与框架（P01–P03）

#### Slide 01 - 封面

- **Cover impact**：核心主张"八张里挑一张，靠的不是审美而是相对" + 构图"左文右图，右侧用 8 个连拍缩略帧排成 4×2，其中 1 帧用琥珀描边标出 BEST"——让观众在第一眼就看到"一组照片里选一张"这件事本身。
- **Layout**：左侧 640px 文字区（kicker / 主标题 / 副标题 / 组员信息），右侧 4×2 缩略帧网格。
- **Title**：智能选片
- **Subtitle**：从一组连拍里选出最值得保留的一张 —— 两阶段方法、组内相对特征与可执行交付
- **Info**：组长 蒋锦宏 202493006 · 组员 张满 202493002 · 章丞轩 202493001 · github.com/xiaopojiuguan/framepick

#### Slide 02 - 问题：连拍的差别只有像素级

- **Layout**：左侧大断言（hero 数字 0.5 px + 一句断言），右侧三条要点（图标 + 标题 + 一行说明），无卡片网格。
- **Title**：连拍的差别，只有像素级
- **Core message**：同一场景连拍 8 张时，人眼能选，机器很难——差别常在 0.5px 的失焦和 5% 的曝光。
- **Content**：
  - 连拍 8 张，构图几乎不变；差别集中在失焦、曝光、白平衡、机位抖动
  - 0.5 px 的失焦，在降采样之后被完全抹平——这就是我们第一版锐度指标失效的原因
  - 打分器给"绝对美感"打分没用：一组全糊的照片里，最不糊的那张才是对的
- **Visualization**：hero number 0.5 + 三条要点

#### Slide 03 - 两阶段：先框内选优，再组内比较

- **Layout**：左右两个大面板（阶段一 / 阶段二），中间箭头连接，下方一行"为什么必须分两段"。
- **Title**：两阶段：先框内选优，再组内比较
- **Core message**：取景优化与选片是两个不同的问题，混在一起做会互相拖累。
- **Content**：
  - 阶段一（图内）：每张照片生成 32 个候选取景框，选"这张图最好的裁剪"，绝对打分
  - 阶段二（组内）：把同组照片放在一起，用相对特征算"谁比谁好多少"，排序输出
  - 分开的理由：阶段一回答"这张照片怎么裁才好看"，阶段二回答"这一组留哪张"，评价尺度根本不同
- **Visualization**：process-diagram

### Part 2: 方法（P04–P07）

#### Slide 04 - 阶段一：三路合成候选取景框

- **Layout**：整宽图片带（`real_candidates.jpg`）+ 下方三条并行说明。
- **Title**：阶段一：三路合成候选取景框
- **Core message**：把"教科书式构图"直接放进候选集，就不必指望评价器自己发明构图。
- **Content**：
  - 整图基线（不裁剪）· 7 种宽高比 × 4 档面积网格滑窗 · 三分点/中心锚定反解
  - 合并后按"显著性质量 + 构图先验 + 面积先验"排序，IoU > 0.88 贪心抑制，保留 32 个
  - 显著性用谱残差（Hou & Zhang 2007），阈值取相对峰值的 0.78
- **Visualization**：image band + caption

#### Slide 05 - 修正：锐度指标为什么必须先定标

- **Layout**：左右对照（旧映射 / 新映射），各配一句结论；下方一行关键数字。
- **Title**：修正：锐度指标为什么必须先定标
- **Core message**：期中的锐度映射在真实照片上几乎恒为 1，组内标准化之后变成常数，等于没有这个特征。
- **Content**：
  - 旧：`1 − exp(−var / 0.0015)` —— 22% 的真实照片直接饱和到 1.0
  - 新：`r / (r + k)`，`r = Var(∇²I) / σ²`，`k = 0.21`，在原生分辨率 512×512 中心块上计算
  - 两个细节：除以 σ² 让低对比度的清晰图不被误判；不降采样，否则 0.5px 失焦被抹平
- **Visualization**：formula comparison（原生 SVG 文本，不走 LaTeX 渲染）

#### Slide 06 - 阶段二：把"相对"做成特征

- **Layout**：三列并列（rel_lum / rel_sharp / rel_color），每列：指标名（等宽）→ 公式 → 一句直觉；底部一条横注。
- **Title**：阶段二：把"相对"做成特征
- **Core message**：只做组内标准化不够——线性缩放改变不了"整组偏暗时最暗那张曝光分最高"这类非线性错位。
- **Content**：
  - `rel_lum` = exp(−((L−median)/0.10)²) —— 连拍里多数帧曝光是准的，中位亮度就是最稳的参考
  - `rel_sharp` = var_i / max_j var_j —— 锐度相对本组最锐者
  - `rel_color` = C_i / max_j C_j —— 色彩相对本组最鲜艳者
  - 横注：把相对量做成特征，等于把先验直接编码进表示，而不是事后缩放
- **Visualization**：comparison（三列）

#### Slide 07 - 排序模型：7 个参数的 Bradley-Terry

- **Layout**：左侧公式 + 训练参数表，右侧训练曲线图（`train_curve.png`）。
- **Title**：排序模型：7 个参数的 Bradley-Terry
- **Core message**：整个系统只有 7 个可训练参数，训练 0.4 秒，因此完全可复现、可解释。
- **Content**：
  - `P(i≻j) = σ(wᵀ(z_i − z_j))`，损失按质量差加权 `ω = √(|Δq|/20 + 0.5)`
  - 训练 84 组 / 2352 个偏好对；Adam，lr 0.06，L2 3e-3，早停 patience 80，96 轮收敛
  - 学到的权重：`rel_sharp` 0.718 最大，`quality` 0.515，`composition`/`subject` 为负
- **Visualization**：image right + param block

### Part 3: 结果与交付（P08–P10）

#### Slide 08 - 结果：消融与难度分层

- **Layout**：上方四个 KPI 横排，下方整宽图 `eval_bars.png`，右侧一行图注。
- **Title**：结果：消融与难度分层
- **Core message**：组内相对特征把 Top-1 从 0.778 拉到 1.000，是这套方法唯一的决定性改动。
- **Content**：
  - Top-1 1.000 · NDCG@3 0.844 · 成对 0.720（测试集 18 组 / 144 张）
  - 对照：手工权重 0.778 · 仅技术质量 0.944 · 仅构图 0.111 · 随机 0.222
  - 仅构图 0.111 低于随机：同场景内构图几乎不变，这个维度在组内是噪声
- **Visualization**：KPI row + image band

#### Slide 09 - 压力测试：亚像素差异下的失败

- **Layout**：左侧竖图（`demo_veryhard.jpg`，no-crop），右侧三条失败分析。
- **Title**：压力测试：亚像素差异下的失败
- **Core message**：把难度拉到"0.25–0.55px 失焦 + 3–5% 曝光"时，Top-1 只有 0.600——这才是真实连拍的常态。
- **Content**：
  - 20 组全新母图，真值由退化参数解析得出；本文方法 0.600，仅技术质量 0.400，随机 0.200
  - 失败一：亚像素级锐度不可分，`rel_sharp` 被画面纹理多少干扰，而不是反映真实对焦
  - 失败二：过曝与"亮"混淆；失败三：构图维度无效但仍在参与
- **Visualization**：image left + analysis list

#### Slide 10 - 交付与结论

- **Layout**：上方三个大数字（1.000 / 7 / 1 s），下方交付清单两列，底部一行 repo 地址。
- **Closing impact**：让观众带走一句话——"这套系统没有神经网络权重，7 个参数、单张 1 秒、双击即用"，用三个数字横排 + 一列交付清单收尾，而不是"谢谢"。
- **Title**：交付与结论
- **Content**：
  - Top-1 1.000（受控测试集）/ 7 个可训练参数 / 单张约 1 秒 · 一组 8 张约 8.5 秒
  - 交付：`dist/FramePick.exe`（双击即用，无需 Python）· 批量 CLI `scripts/predict.py` · 120 组训练数据与特征缓存 · 完整评测脚本
  - 结论：连拍选片的瓶颈在"相对化"，不在"评美"；7 个参数已经能吃掉受控数据，剩下的差距要靠主体区域对齐比较
- **Visualization**：hero numbers + delivery list

## X. Speaker Notes Requirements

每页一份，`notes/<NN>_<name>.md`，含：一句话主张、两个支撑点、与下一页的过渡句、时间提示（总 8 分钟：P01 0:20 / P02 0:50 / P03 1:20 / P04 2:00 / P05 2:40 / P06 3:20 / P07 4:10 / P08 5:10 / P09 6:10 / P10 7:20）。
