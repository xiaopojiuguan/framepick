"""FramePick 桌面端：批量选片 + 结果审阅。

设计目标（对齐作业要求"可执行文件无需改代码直接运行"）：

* 打开就能用：选一个目录 → 点"开始选片" → 看结果 → 导出 CSV；
* 不依赖浏览器/服务器，纯本地、离线可跑（numpy + Pillow + tkinter）；
* 每组给出排序、取景框、理由，可人工复核。

启动：``python app/gui.py``（打包后的 exe 行为一致）
"""

from __future__ import annotations

import csv
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageTk

# ---- 兼容源码运行与 PyInstaller 打包
if getattr(sys, "frozen", False):
    ROOT = Path(sys._MEIPASS)  # type: ignore[attr-defined]
    sys.path.insert(0, str(ROOT))
else:
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "src"))

from framepick.batch import detect_mode, load_ranker, load_weights, scan_groups  # noqa: E402
from framepick.io_utils import load_image  # noqa: E402
from framepick.pipeline import FramePick  # noqa: E402

APP_TITLE = "FramePick · 智能选片（机器视觉期末）"
BG = "#f6f7f9"
PANEL = "#ffffff"
INK = "#1b1b1b"
MUTED = "#6b7280"
ACCENT = "#1f4e79"
BEST = "#c0392b"


def _weights_path(name: str = "final_bt.json") -> Path | None:
    """weights 目录在源码树里，打包后则在 _MEIPASS/weights 下。"""
    for p in (ROOT / "weights" / name, ROOT.parent / "weights" / name):
        if p.exists():
            return p
    return None


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1180x760")
        self.root.minsize(980, 640)
        self.root.configure(bg=BG)

        self.groups: dict[str, list[Path]] = {}
        self.dir = ""
        self.mode = "burst"
        self.results: list[dict] = []
        self.queue: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.cur_group: str | None = None
        self._img_cache: ImageTk.PhotoImage | None = None

        self._build_style()
        self._build_ui()
        self.root.after(90, self._drain)

    # ------------------------------------------------------------ UI
    def _build_style(self) -> None:
        st = ttk.Style()
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure("TFrame", background=BG)
        st.configure("Panel.TFrame", background=PANEL)
        st.configure("TLabel", background=BG, foreground=INK, font=("Microsoft YaHei UI", 9))
        st.configure("H1.TLabel", background=BG, foreground=ACCENT, font=("Microsoft YaHei UI", 14, "bold"))
        st.configure("Sub.TLabel", background=BG, foreground=MUTED, font=("Microsoft YaHei UI", 9))
        st.configure("TButton", font=("Microsoft YaHei UI", 9), padding=(10, 5))
        st.configure("Accent.TButton", foreground="#ffffff", background=ACCENT,
                     font=("Microsoft YaHei UI", 9, "bold"))
        st.map("Accent.TButton", background=[("active", "#2d6da3")])
        st.configure("Treeview", rowheight=24, font=("Microsoft YaHei UI", 9),
                     background=PANEL, fieldbackground=PANEL)
        st.configure("Treeview.Heading", font=("Microsoft YaHei UI", 9, "bold"))

    def _build_ui(self) -> None:
        head = ttk.Frame(self.root, padding=(14, 12, 14, 6))
        head.pack(fill="x")
        ttk.Label(head, text="FramePick", style="H1.TLabel").pack(side="left")
        ttk.Label(head, text="  从一组相似照片里选出最值得保留的一张", style="Sub.TLabel").pack(side="left")

        bar = ttk.Frame(self.root, padding=(14, 0, 14, 8))
        bar.pack(fill="x")
        ttk.Button(bar, text="选择目录…", command=self.on_pick_dir).pack(side="left")
        self.exclude_gt = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="排除 GT 真值图", variable=self.exclude_gt,
                        command=self._rescan).pack(side="left", padx=(10, 0))
        self.dir_var = tk.StringVar(value="尚未选择目录")
        ttk.Label(bar, textvariable=self.dir_var, style="Sub.TLabel").pack(side="left", padx=10)
        self.btn_run = ttk.Button(bar, text="开始选片", style="Accent.TButton", command=self.on_run)
        self.btn_run.pack(side="right")
        self.btn_csv = ttk.Button(bar, text="导出 CSV", command=self.on_export, state="disabled")
        self.btn_csv.pack(side="right", padx=8)

        body = ttk.Frame(self.root, padding=(14, 0, 14, 8))
        body.pack(fill="both", expand=True)

        left = ttk.Frame(body, style="Panel.TFrame", padding=1)
        left.pack(side="left", fill="y")
        cols = ("group", "n", "best", "util")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", height=22, selectmode="browse")
        for c, t, w in (("group", "分组", 132), ("n", "张数", 52), ("best", "选中", 112), ("util", "效用", 58)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="w" if c in ("group", "best") else "center")
        self.tree.pack(side="left", fill="y", padx=(0, 2))
        sb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        sb.pack(side="left", fill="y")
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.bind("<<TreeviewSelect>>", self.on_select_group)

        right = ttk.Frame(body, style="Panel.TFrame", padding=10)
        right.pack(side="left", fill="both", expand=True, padx=(10, 0))

        self.canvas = tk.Label(right, bg=PANEL, text="选择左侧分组查看结果", fg=MUTED,
                              font=("Microsoft YaHei UI", 10))
        self.canvas.pack(side="top", fill="both", expand=True)

        self.reason = tk.Text(right, height=4, wrap="word", bd=0, bg="#fbfcfd", fg=INK,
                             font=("Microsoft YaHei UI", 9), padx=8, pady=6)
        self.reason.pack(side="bottom", fill="x", pady=(8, 0))
        self.reason.insert("1.0", "")
        self.reason.configure(state="disabled")

        foot = ttk.Frame(self.root, padding=(14, 0, 14, 10))
        foot.pack(fill="x")
        self.pb = ttk.Progressbar(foot, mode="determinate", maximum=100)
        self.pb.pack(side="left", fill="x", expand=True)
        self.status = tk.StringVar(value="就绪")
        ttk.Label(foot, textvariable=self.status, style="Sub.TLabel", width=46, anchor="e").pack(side="left", padx=8)

    # ------------------------------------------------------------ 交互
    def on_pick_dir(self) -> None:
        d = filedialog.askdirectory(title="选择测试集目录（每组一个子文件夹）")
        if not d:
            return
        self.dir = d
        self._rescan()

    def _rescan(self) -> None:
        """重新扫描目录；``排除 GT 真值图`` 勾选时把 GT 当参考图排除。"""
        if not self.dir:
            return
        try:
            groups = scan_groups(self.dir, exclude=("GT.*", "GT") if self.exclude_gt.get() else ())
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("读取失败", str(exc))
            return
        self.groups = groups
        # 连拍数据全部同比例，多样取景的组内宽高比各异 —— 自动判断该用哪套权重
        self.mode = detect_mode(self.groups)
        mode_txt = "多样取景" if self.mode == "crop" else "同机位连拍"
        self.dir_var.set(f"{self.dir}   （{len(self.groups)} 组 · {mode_txt}）")
        self.tree.delete(*self.tree.get_children())
        for name, paths in self.groups.items():
            self.tree.insert("", "end", iid=name, values=(name, len(paths), "—", "—"))
        self.results = []
        self.btn_csv.configure(state="disabled")
        self.status.set(f"已载入 {len(self.groups)} 组，共 {sum(len(v) for v in self.groups.values())} 张")

    def on_run(self) -> None:
        if not self.groups:
            messagebox.showinfo("提示", "请先选择包含分组子目录的文件夹")
            return
        if self.worker and self.worker.is_alive():
            return
        wp = _weights_path("crop_bt.json" if self.mode == "crop" else "final_bt.json")
        self.stop_flag.clear()
        self.results = []
        self.tree.delete(*self.tree.get_children())
        for name, paths in self.groups.items():
            self.tree.insert("", "end", iid=name, values=(name, len(paths), "…", ""))
        self.btn_run.configure(state="disabled")
        self.status.set(f"使用权重 {wp.name if wp else '内置默认'}，开始处理…")
        self.worker = threading.Thread(target=self._work, args=(wp,), daemon=True)
        self.worker.start()

    def _work(self, wp: Path | None) -> None:
        try:
            fp = FramePick(
                weights=load_weights(wp) if wp else None,
                ranker=load_ranker(wp) if wp else None,
            )
            total = len(self.groups)
            for i, (name, paths) in enumerate(self.groups.items(), 1):
                if self.stop_flag.is_set():
                    self.queue.put(("status", "已停止"))
                    break
                t0 = time.time()
                try:
                    res = fp.run_series(paths, series_name=name)
                    best = res.ranking[0]
                    rec = {
                        "group": name,
                        "best": best.file,
                        "utility": float(best.utility),
                        "reason": best.reason,
                        "crop": list(best.box),
                        "path": best.path,
                        "ranking": [{"file": r.file, "utility": float(r.utility), "path": r.path} for r in res.ranking],
                    }
                    self.queue.put(("row", rec))
                except Exception as exc:  # noqa: BLE001
                    self.queue.put(("row", {"group": name, "best": "失败", "utility": 0.0, "error": str(exc)}))
                self.queue.put(("progress", int(i * 100 / total), name, time.time() - t0))
            self.queue.put(("done", None))
        except Exception:  # noqa: BLE001
            self.queue.put(("error", traceback.format_exc()))

    def _drain(self) -> None:
        try:
            while True:
                kind, *payload = self.queue.get_nowait()
                if kind == "row":
                    rec = payload[0]
                    self.results.append(rec)
                    if self.tree.exists(rec["group"]):
                        self.tree.item(rec["group"], values=(
                            rec["group"],
                            len(self.groups.get(rec["group"], [])),
                            rec["best"],
                            f"{rec['utility']:.3f}" if rec.get("utility") else "—",
                        ))
                elif kind == "progress":
                    pct, name, dt = payload
                    self.pb["value"] = pct
                    self.status.set(f"已完成 {name}（{dt:.1f}s）  {pct}%")
                elif kind == "done":
                    self.btn_run.configure(state="normal")
                    if self.results:
                        self.btn_csv.configure(state="normal")
                    self.status.set(f"完成：{len(self.results)} 组，用时见导出文件")
                    if self.results and not self.tree.selection():
                        first = self.results[0]["group"]
                        self.tree.selection_set(first)
                        self.tree.focus(first)
                elif kind == "status":
                    self.status.set(payload[0])
                    self.btn_run.configure(state="normal")
                elif kind == "error":
                    self.btn_run.configure(state="normal")
                    messagebox.showerror("运行出错", payload[0][-1200:])
        except queue.Empty:
            pass
        self.root.after(90, self._drain)

    def on_select_group(self, _evt=None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        name = sel[0]
        self.cur_group = name
        rec = next((r for r in self.results if r["group"] == name), None)
        if not rec:
            return
        self._show(rec)

    def _show(self, rec: dict) -> None:
        try:
            rgb, _ = load_image(rec["path"], max_side=760)
        except Exception:  # noqa: BLE001
            return
        im = Image.fromarray((rgb * 255).astype("uint8"))
        d = ImageDraw.Draw(im)
        x1, y1, x2, y2 = rec["crop"]
        d.rectangle([x1, y1, x2, y2], outline=(200, 40, 40), width=4)
        w = min(760, im.width)
        im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)
        photo = ImageTk.PhotoImage(im)
        self._img_cache = photo
        self.canvas.configure(image=photo, text="")
        self.reason.configure(state="normal")
        self.reason.delete("1.0", "end")
        rank = "\n".join(
            f"{i}. {r['file']}   {r['utility']:.3f}" for i, r in enumerate(rec["ranking"][:5], 1)
        )
        self.reason.insert("1.0", f"选中：{rec['best']}（效用 {rec['utility']:.3f}）\n理由：{rec['reason']}\n\n排序：\n{rank}")
        self.reason.configure(state="disabled")

    def on_export(self) -> None:
        if not self.results:
            return
        p = filedialog.asksaveasfilename(
            title="导出选片结果", defaultextension=".csv",
            initialfile="选片结果.csv", filetypes=[("CSV", "*.csv")],
        )
        if not p:
            return
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["group", "image_id", "rank", "utility", "reason"])
            for rec in self.results:
                for i, r in enumerate(rec.get("ranking", []), 1):
                    w.writerow([rec["group"], r["file"], i, f"{r['utility']:.4f}",
                                rec.get("reason", "") if i == 1 else ""])
        messagebox.showinfo("导出完成", f"已写入\n{p}")


def main() -> None:
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
