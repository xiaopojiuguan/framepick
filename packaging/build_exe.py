"""把 GUI 打包成单文件 exe（Windows）。

产物：``dist/FramePick.exe``——双击即可运行，不需要用户装 Python 或改任何代码。

    python packaging/build_exe.py

说明：
* 用 ``--windowed`` 隐藏控制台窗口；
* 把训练好的 ``weights/final_bt.json`` 一起打进去（GUI 启动时从 _MEIPASS 读）；
* numpy / Pillow / tkinter 由 PyInstaller 自动收集，无需手写 hidden-import；
* ``--exclude-module`` 是必须的：``framepick.scorers`` 里 torch / transformers 是
  **函数内延迟导入**（可选美学模型），但 PyInstaller 仍会顺着它们递归分析，
  把整个 torch + transformers + IPython 依赖图拖进来（实测 12 分钟后在
  ``torch._inductor.kernel`` 处崩溃）。本系统交付权重不含任何神经网络，
  这些包在运行时根本用不到，统一排除即可。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
BUILD = ROOT / "build" / "pyi"

# 可选依赖 / 开发环境包：运行 GUI 时一个都不需要，全部排除以缩短分析时间与体积
EXCLUDES = [
    "torch", "torchvision", "transformers", "tokenizers", "safetensors",
    "IPython", "ipykernel", "jupyter", "jupyter_client", "jupyter_core",
    "notebook", "nbformat", "nbconvert", "debugpy", "zmq", "tornado",
    "matplotlib", "mpl_toolkits", "contourpy", "kiwisolver", "cycler",
    "sympy", "mpmath", "optuna", "polars", "narwhals", "altair", "datasets",
    "pyarrow", "pandas", "scipy", "sklearn", "lxml", "bs4", "html5lib",
    "requests", "urllib3", "flask", "werkzeug", "jinja2", "sqlalchemy",
    "pytest", "_pytest", "pluggy", "pygments", "sphinx", "docutils",
    "PyQt5", "PyQt6", "PySide2", "PySide6", "pygame", "wx",
    "tensorboard", "tensorflow", "onnx", "onnxruntime", "cv2",
    "pymupdf", "fitz", "openpyxl", "xlsxwriter", "python_pptx",
    "pyreadline3", "ipython", "psutil", "cryptography", "bcrypt",
]


def main() -> None:
    if not (ROOT / "weights" / "final_bt.json").exists():
        print("[warn] 没有 weights/final_bt.json，打包后会用内置冷启动权重")

    args = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean",
        "--onefile", "--windowed",
        "--name", "FramePick",
        "--paths", str(ROOT / "src"),
        "--add-data", f"{ROOT / 'weights'}{';' if sys.platform == 'win32' else ':'}weights",
        "--distpath", str(DIST),
        "--workpath", str(BUILD),
        "--specpath", str(BUILD),
    ]
    for mod in EXCLUDES:
        args += ["--exclude-module", mod]
    args.append(str(ROOT / "app" / "gui.py"))
    print("[build]", " ".join(args[:8]), "...")
    subprocess.run(args, check=True, cwd=ROOT)

    exe = DIST / ("FramePick.exe" if sys.platform == "win32" else "FramePick")
    if exe.exists():
        print(f"[ok  ] {exe}  ({exe.stat().st_size / 1024 / 1024:.1f} MB)")
    else:
        raise SystemExit("打包失败：没有生成可执行文件")


if __name__ == "__main__":
    main()
