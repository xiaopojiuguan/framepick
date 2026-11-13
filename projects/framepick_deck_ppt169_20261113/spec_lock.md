## canvas
- viewBox: 0 0 1280 720
- format: PPT 16:9

## mode
- mode: instructional

## visual_style
- visual_style: dark-tech

## colors
- bg: #0A0F16
- secondary_bg: #131C26
- surface: #182330
- primary: #4CC2FF
- accent: #FFB020
- secondary_accent: #7C5CFF
- text: #E9F0F7
- text_secondary: #93A6B8
- border: #22303D
- grid: #1B2734

## typography
- font_family: "Microsoft YaHei", Arial, sans-serif
- code_family: Consolas, "Courier New", monospace
- body: 32
- lead: 32
- title: 44
- subtitle: 36
- table: 22
- annotation: 20
- footnote: 16
- hero_number: 96

## icons
- library: tabler-filled
- inventory: crop-landscape, keyframe-align-center, photo, scale, adjustments-horizontal, stack-2, chart-area-line, alert-triangle, bolt, gauge, circle-check, circle-number-1, circle-number-2, circle-number-3, chevron-right, star

## images
- real_candidates: images/real_candidates.jpg | no-crop
- train_curve: images/train_curve.png | no-crop
- eval_bars: images/eval_bars.png | no-crop
- demo_veryhard: images/final_demo_veryhard.jpg | no-crop

## page_rhythm
- P01: anchor
- P02: breathing
- P03: dense
- P04: breathing
- P05: dense
- P06: dense
- P07: dense
- P08: dense
- P09: breathing
- P10: anchor

## pptx_structure
- mode: flat

## forbidden
- Mixing icon libraries
- `mask`, `<style>`, `class`, external CSS, `<foreignObject>`, `textPath`, `@font-face`, `<animate*>`, `<set>`, `<script>` / event attributes, `<iframe>`
- HTML named entities in text; write typography as raw Unicode and escape XML reserved characters
- 在本套牌里使用 `#FFFFFF` 纯白或纯黑填充；深色场上的留白一律用 `bg` / `surface`
