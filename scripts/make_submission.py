"""把期末要交的东西整理成一个可以直接上传的目录。

按《机器视觉大作业2026》第 11 页「组长提交内容」1-6 项组织（用户已确认跳过第 7 项组内互评）：

    00_提交清单.txt
    01_源代码/          FramePick_源代码.zip
    02_可执行文件/      FramePick.exe
    03_分工报告/        分工报告.pdf、commit记录.txt
    04_报告/            智能选片_期末报告_....pdf
    05_测试集结果/     说明.txt、格式样例.csv
    06_课堂展示/        智能选片_课堂展示_....pptx

    python scripts/make_submission.py
"""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
OUT = PARENT / "提交_期末"
NAME = "智能选片"

# 打包源代码时跳过的东西：exe 单独交，导出的 PPTX 与 docs 重复，真实照片可脚本重下
SKIP_PREFIX = (
    "dist/",
    "projects/framepick_deck_ppt169_20261113/exports/",
    "data/real/",
)


def tracked_files() -> list[str]:
    # core.quotepath=false 必须加：否则中文文件名会被转成 \346\234\237 这类八进制
    # 转义，Path.is_file() 直接判否，中文化的文档（期末报告、分工报告）会被静默漏掉
    out = subprocess.run(
        ["git", "-c", "core.quotepath=false", "ls-files"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    files = []
    for raw in out.stdout.splitlines():
        f = raw.strip().strip('"')
        if any(f.startswith(p) for p in SKIP_PREFIX):
            continue
        if (ROOT / f).is_file():
            files.append(f)
    return files


def build_zip(dest: Path) -> tuple[int, int]:
    files = tracked_files()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            z.write(ROOT / f, f"FramePick/{f}")
    return len(files), dest.stat().st_size


def write_commit_log(dest: Path) -> None:
    fmt = "%h | %ad | %an | %s"
    log = subprocess.run(
        ["git", "log", f"--pretty=format:{fmt}", "--date=format:%Y-%m-%d %H:%M"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    stat = subprocess.run(
        ["git", "log", "--stat", "--pretty=format:%n== %h %s"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    head = (
        "FramePick · git commit 记录\n"
        "仓库：https://github.com/xiaopojiuguan/framepick\n"
        f"导出时间：{datetime.now():%Y-%m-%d %H:%M}\n"
        f"提交总数：{len(log.splitlines())}\n"
        + "=" * 72
        + "\n\n【一览】\n\n"
    )
    dest.write_text(head + log + "\n\n" + "=" * 72 + "\n\n【逐次改动】\n" + stat,
                    encoding="utf-8-sig")


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    d1, d2, d3 = OUT / "01_源代码", OUT / "02_可执行文件", OUT / "03_分工报告"
    d4, d5, d6 = OUT / "04_报告", OUT / "05_测试集结果", OUT / "06_课堂展示"
    for d in (d1, d2, d3, d4, d5, d6):
        d.mkdir(parents=True)

    # 0 提交清单
    shutil.copy2(ROOT / "docs" / "提交清单.txt", OUT / "00_提交清单.txt")

    # 1 源代码
    n, size = build_zip(d1 / "FramePick_源代码.zip")

    # 2 可执行文件
    shutil.copy2(ROOT / "dist" / "FramePick.exe", d2 / "FramePick.exe")

    # 3 分工报告 + commit 记录
    shutil.copy2(ROOT / "docs" / "分工报告.pdf", d3 / "分工报告.pdf")
    shutil.copy2(ROOT / "docs" / "分工报告.md", d3 / "分工报告.md")
    write_commit_log(d3 / "commit记录.txt")

    # 4 报告
    shutil.copy2(
        ROOT / "docs" / "期末报告.pdf",
        d4 / f"{NAME}_期末报告_蒋锦宏_张满_章丞轩.pdf",
    )

    # 5 测试集结果：A 已跑、B 的 submission.csv 已生成，附输出格式样例
    shutil.copy2(ROOT / "docs" / "提交说明_测试集.txt", d5 / "说明.txt")
    pairs = (
        ("outputs/final/testA_result.csv", "测试集A_选片结果.csv"),
        ("outputs/final/testA_gt_check.csv", "测试集A_一致性检查.csv"),
        ("outputs/final/testB_sample20.csv", "格式样例_自建数据.csv"),
        ("outputs/testB/submission.csv", "submission.csv"),
        ("outputs/testB/testB_排序明细.csv", "testB_排序明细.csv"),
        ("outputs/testB/测试集B_系统选片结果.csv", "测试集B_系统选片结果.csv"),
    )
    for src, dst in pairs:
        p = ROOT / src
        if p.exists():
            shutil.copy2(p, d5 / dst)

    # 6 课堂展示
    shutil.copy2(
        ROOT / "docs" / "期末展示.pptx",
        d6 / f"{NAME}_课堂展示_蒋锦宏_张满_章丞轩.pptx",
    )
    pdf_backup = ROOT / "docs" / "期末展示.pdf"
    if pdf_backup.exists():
        shutil.copy2(pdf_backup, d6 / f"{NAME}_课堂展示_蒋锦宏_张满_章丞轩_备份.pdf")

    print(f"源代码：{n} 个文件，{size / 1024 / 1024:.1f} MB")
    print(f"输出目录：{OUT}")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(OUT)}  ({p.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
