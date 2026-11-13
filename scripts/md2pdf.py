"""把任意 Markdown 转成排版简洁的 PDF（无封面，给分工报告这类附件用）。

    python scripts/md2pdf.py docs/分工报告.md

走 Markdown → HTML → 本机 Chrome 无头打印，和 build_report.py 同一套思路，
但不套封面、不注入项目配图，纯粹是「把 md 排好看一点」。
"""

from __future__ import annotations

import html
import re
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]

CSS = """
@page { size: A4; margin: 20mm 18mm 18mm; }
* { box-sizing: border-box; }
body { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; font-size: 10.5pt;
       line-height: 1.75; color: #1f2430; margin: 0; }
h1 { font-size: 20pt; margin: 0 0 6mm; padding-bottom: 3mm; border-bottom: 2px solid #1f2430;
     letter-spacing: .5px; }
h2 { font-size: 13pt; margin: 7mm 0 3mm; padding-left: 3mm; border-left: 4px solid #2f6fed; }
h3 { font-size: 11pt; margin: 5mm 0 2mm; color: #2f6fed; }
p { margin: 2mm 0; }
ul, ol { margin: 2mm 0; padding-left: 6mm; }
li { margin: 1mm 0; }
table { width: 100%; border-collapse: collapse; margin: 3mm 0 4mm; font-size: 9.4pt;
        page-break-inside: avoid; }
th { background: #eef2f8; text-align: left; font-weight: 700; }
th, td { border: 1px solid #d3dae6; padding: 2mm 2.5mm; vertical-align: top; }
tbody tr:nth-child(even) { background: #fafbfd; }
code { font-family: Consolas, "Courier New", monospace; font-size: .9em; background: #f2f4f8;
       padding: .5mm 1.2mm; border-radius: 2px; color: #b02a37; }
pre { background: #f6f8fb; border: 1px solid #e1e6ef; border-radius: 3px; padding: 3mm 4mm;
      overflow-x: auto; page-break-inside: avoid; }
pre code { background: none; padding: 0; color: #1f2430; }
blockquote { margin: 3mm 0; padding: 2mm 4mm; border-left: 3px solid #c9d3e4;
             background: #f8fafc; color: #4a5468; }
hr { border: none; border-top: 1px solid #e1e6ef; margin: 6mm 0; }
a { color: #2f6fed; text-decoration: none; }
strong { font-weight: 700; }
"""


def find_chrome() -> str | None:
    for p in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if Path(p).exists():
            return p
    return None


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "分工报告.md"
    if not src.is_absolute():
        src = (Path.cwd() / src).resolve()
    if not src.exists():
        print(f"找不到 {src}")
        return 1

    md_text = src.read_text(encoding="utf-8")
    body = markdown.markdown(
        md_text, extensions=["tables", "fenced_code", "sane_lists"]
    )
    # 表格里的行内代码块可能被 markdown 转义，这里无需额外处理
    title = html.escape(src.stem)
    doc = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"/>'
        f"<title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>"
    )

    out_html = src.with_suffix(".html")
    out_html.write_text(doc, encoding="utf-8")

    chrome = find_chrome()
    if not chrome:
        print("未找到 Chrome/Edge，只生成了 HTML：", out_html)
        return 1

    out_pdf = src.with_suffix(".pdf")
    subprocess.run(
        [
            chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            out_html.as_uri(),
        ],
        check=False,
        capture_output=True,
    )
    if out_pdf.exists():
        print(f"OK  {out_pdf}  ({out_pdf.stat().st_size / 1024:.0f} KB)")
        return 0
    print("PDF 生成失败")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
