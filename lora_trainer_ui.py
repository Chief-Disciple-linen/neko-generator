# -*- coding: utf-8 -*-
"""Lora 训练器 · 图形界面

双击启动后作为轻量界面进程运行；点击「开始训练」时以 `--worker` 方式
启动自身子进程执行真实训练，界面与显卡计算互相隔离，支持实时曲线、日志、
暂停 / 继续、停止并保存中断 LoRA。
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

try:
    from tkinterdnd2 import COPY as DND_COPY, DND_FILES, TkinterDnD
except Exception:  # 缺少拖放组件时仍可正常使用点击选择
    DND_COPY = "copy"
    DND_FILES = "DND_Files"
    TkinterDnD = None

from common import (
    APP_NAME,
    APP_VERSION,
    IMAGE_EXTS,
    app_root,
    bucket_for_image,
    compose_caption,
    detect_arch,
    normalize_caption,
    open_rgb,
    read_json,
    read_lora_info,
    resources_dir,
    safe_filename,
    scan_dataset,
    write_json_atomic,
)

# ---------------------------------------------------------------------------
# 配色与字体
# ---------------------------------------------------------------------------
BG = "#0e1016"
HEADER_BG = "#121522"
PANEL = "#171b25"
CARD = "#1b202c"
CARD_HEAD = "#1e2432"
INPUT_BG = "#0b0e15"
LINE = "#283044"
LINE_SOFT = "#202638"
ACCENT = "#7c7dff"
ACCENT_HOVER = "#9293ff"
ACCENT_DIM = "#a8aaff"
ACCENT_BG = "#262a52"
CYAN = "#56d6ff"
OKC = "#5fe0a5"
WARN = "#ffb95c"
ERRC = "#ff7f8d"
FG = "#eef0f7"
MUTED = "#8d96ad"
MUTED2 = "#6d768c"
FONT = "Microsoft YaHei UI"

STATUS_COLORS = {"idle": MUTED, "running": ACCENT, "warn": WARN, "ok": OKC, "error": ERRC}

# 类别词下拉菜单：下拉显示带中文说明，选中后只保留括号前的英文值（最后一项置空）
CLASS_WORD_OPTIONS = [
    ("Characters（人物）", "Characters"),
    ("scenery（场景）", "scenery"),
    ("art style（美术风格）", "art style"),
    ("actions（动作）", "actions"),
    ("不使用类别词（置空）", ""),
]
CLASS_WORD_LABELS = [label for label, _value in CLASS_WORD_OPTIONS]
CLASS_WORD_VALUE_BY_LABEL = dict(CLASS_WORD_OPTIONS)
CLASS_WORD_VALUES = [value for _label, value in CLASS_WORD_OPTIONS if value]
_CLASS_WORD_LEGACY = {
    "1girl": "Characters",
    "1boy": "Characters",
    "1other": "Characters",
    "2girls": "Characters",
    "2boys": "Characters",
    "multiple girls": "Characters",
    "multiple boys": "Characters",
    "character": "Characters",
    "girl": "Characters",
    "boy": "Characters",
    "scenery": "scenery",
    "landscape": "scenery",
    "outdoors": "scenery",
    "indoors": "scenery",
    "cityscape": "scenery",
    "nature": "scenery",
    "forest": "scenery",
    "beach": "scenery",
    "illustration": "art style",
    "anime style": "art style",
    "watercolor": "art style",
    "sketch": "art style",
    "monochrome": "art style",
    "realistic": "art style",
    "3d render": "art style",
    "pixel art": "art style",
    "action": "actions",
    "standing": "actions",
    "sitting": "actions",
    "walking": "actions",
    "running": "actions",
    "jumping": "actions",
    "dancing": "actions",
    "lying": "actions",
    "sleeping": "actions",
}


def coerce_class_word(raw) -> str:
    """把设置里旧的自定义类别词归入四个下拉选项之一；无法归类或留空时返回空字符串。"""
    text = str(raw or "").strip()
    if not text:
        return ""
    low = text.casefold()
    for label, value in CLASS_WORD_OPTIONS:
        if value and (low == value.casefold() or low == label.casefold()):
            return value
    if low in _CLASS_WORD_LEGACY:
        return _CLASS_WORD_LEGACY[low]
    if low == "art style" or low == "artstyle":
        return "art style"
    return ""


def fmt_hms(sec: float) -> str:
    try:
        sec = max(0, int(round(float(sec))))
    except Exception:
        sec = 0
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fmt_cn_duration(sec: float) -> str:
    sec = max(0, int(round(sec)))
    if sec < 60:
        return f"{max(1, sec)} 秒"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{m} 分 {s:02d} 秒"
    h, m = divmod(m, 60)
    return f"{h} 小时 {m:02d} 分"


def fmt_size(num_bytes: int) -> str:
    mb = float(num_bytes or 0) / 1e6
    return f"{mb:.1f} MB" if mb < 1000 else f"{mb / 1000:.2f} GB"


def parse_resolution(text: str) -> int | None:
    m = re.search(r"(\d+)", str(text or ""))
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def resolution_display(res: int) -> str:
    return f"{int(res)} 分桶"


def resolution_options(arch: str) -> list[str]:
    values = [1024, 768, 512] if arch == "sdxl" else [512, 768, 1024]
    return [resolution_display(v) for v in values]


def _gpu_display_name() -> str:
    """避免在界面进程导入 torch，直接用 Win32 API 取当前主显示适配器名称。"""
    try:
        from ctypes import wintypes

        class DISPLAY_DEVICEW(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("DeviceName", wintypes.WCHAR * 32),
                ("DeviceString", wintypes.WCHAR * 128),
                ("StateFlags", wintypes.DWORD),
                ("DeviceID", wintypes.WCHAR * 128),
                ("DeviceKey", wintypes.WCHAR * 128),
            ]

        user32 = ctypes.windll.user32
        fallback = ""
        for i in range(8):
            dd = DISPLAY_DEVICEW()
            dd.cb = ctypes.sizeof(dd)
            if not user32.EnumDisplayDevicesW(None, i, ctypes.byref(dd), 0):
                break
            if not (dd.StateFlags & 0x1):  # DISPLAY_DEVICE_ACTIVE
                continue
            name = str(dd.DeviceString or "").replace("\x00", "").strip()
            low = name.lower()
            if not name or "remote" in low or "indirect" in low or "basic display" in low:
                continue
            if not fallback:
                fallback = name
            if any(k in low for k in ("amd", "radeon", "nvidia", "geforce", "intel", "arc")):
                return name
        if fallback:
            return fallback
    except Exception:
        pass
    return "DirectML 加速"


def _resolve_data_dir() -> Path:
    env = str(os.environ.get("LORA_TRAINER_DATA_DIR") or "").strip()
    if env:
        p = Path(env)
        p.mkdir(parents=True, exist_ok=True)
        return p
    base = app_root()
    try:
        # 整合进猫娘生成器后，训练数据统一放在程序目录下的「Lora训练器」子文件夹，
        # 避免和猫娘生成器自己的 settings.json / Loras 等数据混在一起。
        p = base / APP_NAME
        p.mkdir(parents=True, exist_ok=True)
        probe = p / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return p
    except Exception:
        p = Path(os.environ.get("LOCALAPPDATA") or str(Path.home())) / APP_NAME
        p.mkdir(parents=True, exist_ok=True)
        return p


# ---------------------------------------------------------------------------
# 主界面
# ---------------------------------------------------------------------------
class LoraTrainerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.data_dir = _resolve_data_dir()
        self.out_root = self.data_dir / "outputs"
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.cache_root = self.data_dir / "cache"
        self.pictures_dir = self.data_dir / "pictures"
        self.pictures_dir.mkdir(parents=True, exist_ok=True)
        self.settings_path = self.data_dir / "settings.json"
        self.settings = read_json(self.settings_path, {})
        if not isinstance(self.settings, dict):
            self.settings = {}
        self.res_dir = resources_dir()

        # 运行状态
        self.proc: subprocess.Popen | None = None
        self.running = False
        self.paused = False
        self._terminal_event = False
        self._forced_stop = False
        self.run_dir: Path | None = None
        self._worker_cfg: dict = {}
        self.evt_pos = 0
        self.evt_buf = b""
        self.total_steps = 0
        self.step = 0
        self.plan: dict = {}
        self.period_start_step = 0
        self.loss_hist: list[tuple[int, float, float]] = []
        self.last_artifact = ""
        self.error_log: Path | None = None
        self._start_time = 0.0
        self._last_progress_time = 0.0
        self._force_stop_job = None
        self._terminal_kind = ""

        # 界面辅助状态
        self.arch = ""
        self.arch_path = ""
        self.dataset_items: list[dict] = []
        self._bucket_cache: dict[tuple, tuple[int, int]] = {}
        self._thumb_refs = []
        self._form_widgets: list[tuple[tk.Widget, str]] = []
        self._trace_on = False
        self._save_job = None
        self._rescan_job = None
        self._model_job = None
        self._last_rank = "8"
        self._banner = None
        self._banner_meta: dict = {}
        self._bottom_state = "idle"
        self.dnd_ready = False
        self._drop_hover = False
        self.preprocessing = False
        self._pre_q = None
        self._pre_thread = None

        self._init_vars()
        self._setup_window()
        self._setup_dnd()
        self._setup_style()
        self._build_header()
        self._build_footer()
        self._build_body()
        self._load_initial_values()
        self._bind_traces()
        self.update_plan()

    # ------------------------------------------------------------------
    # 变量与窗口初始化
    # ------------------------------------------------------------------
    def _init_vars(self):
        self.var_model = tk.StringVar()
        self.var_dataset = tk.StringVar()
        self.var_trigger = tk.StringVar()
        self.var_class = tk.StringVar()
        self.var_name = tk.StringVar()
        self.var_res = tk.StringVar()
        self.var_rank = tk.StringVar()
        self.var_alpha = tk.StringVar()
        self.var_lr = tk.StringVar()
        self.var_epochs = tk.StringVar()
        self.var_batch = tk.StringVar()
        self.var_accum = tk.StringVar()
        self.var_save = tk.StringVar()
        self.var_seed = tk.StringVar()
        self.var_lowvram = tk.BooleanVar(value=True)
        self.var_flip = tk.BooleanVar(value=True)
        self.var_pre_overwrite = tk.BooleanVar(value=True)
        self.var_pre_name = tk.StringVar(value="")

    def _setup_window(self):
        root = self.root
        root.title(APP_NAME)
        root.configure(bg=BG)
        try:
            sw = root.winfo_screenwidth()
            sh = root.winfo_screenheight()
        except Exception:
            sw, sh = 1920, 1080
        w = min(1300, max(1100, sw - 100))
        h = min(880, max(720, sh - 110))
        x = max(0, (sw - w) // 2)
        y = max(0, (sh - h) // 2 - 10)
        root.geometry(f"{w}x{h}+{x}+{y}")
        root.minsize(1120, 720)
        ico = self.res_dir / "trainer_icon.ico"
        if not ico.is_file():
            ico = self.res_dir / "icon.ico"
        if ico.is_file():
            try:
                root.iconbitmap(str(ico))
                root.iconbitmap(default=str(ico))
            except Exception:
                pass
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _setup_dnd(self):
        """加载 tkdnd 扩展，使任意子控件都能接收系统文件拖放。"""
        self.dnd_ready = False
        if TkinterDnD is None:
            return
        try:
            TkinterDnD.require(self.root)
            self.dnd_ready = True
        except Exception:
            self.dnd_ready = False

    def _setup_style(self):
        root = self.root
        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "TCombobox",
            fieldbackground=INPUT_BG,
            background="#252c3d",
            foreground=FG,
            arrowcolor=FG,
            bordercolor=LINE,
            lightcolor="#252c3d",
            darkcolor="#252c3d",
            padding=(8, 4),
            selectbackground=INPUT_BG,
            selectforeground=FG,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("disabled", "#11151e"), ("readonly", INPUT_BG), ("!disabled", INPUT_BG)],
            foreground=[("disabled", MUTED2), ("readonly", FG), ("!disabled", FG)],
            background=[("active", "#30384d"), ("disabled", "#181c26")],
            arrowcolor=[("disabled", MUTED2), ("!disabled", FG)],
        )
        try:
            root.option_add("*TCombobox*Listbox.background", INPUT_BG)
            root.option_add("*TCombobox*Listbox.foreground", FG)
            root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
            root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
            root.option_add("*TCombobox*Listbox.font", (FONT, 9))
        except Exception:
            pass
        style.configure(
            "Dark.Vertical.TScrollbar",
            background="#343d56",
            troughcolor=BG,
            bordercolor=BG,
            darkcolor="#343d56",
            lightcolor="#343d56",
            arrowcolor=MUTED,
            arrowsize=10,
            gripcount=0,
            relief="flat",
            borderwidth=0,
        )
        style.map("Dark.Vertical.TScrollbar", background=[("active", ACCENT), ("pressed", ACCENT)])
        style.configure(
            "Panel.Vertical.TScrollbar",
            background="#343d56",
            troughcolor=PANEL,
            bordercolor=PANEL,
            darkcolor="#343d56",
            lightcolor="#343d56",
            arrowcolor=MUTED,
            arrowsize=10,
            gripcount=0,
            relief="flat",
            borderwidth=0,
        )
        style.map("Panel.Vertical.TScrollbar", background=[("active", ACCENT), ("pressed", ACCENT)])

    # ------------------------------------------------------------------
    # 通用控件工厂
    # ------------------------------------------------------------------
    def _reg(self, widget, state: str | None = None):
        if state is None:
            try:
                state = str(widget.cget("state"))
            except Exception:
                state = "normal"
        if state in ("", "normal"):
            state = "normal"
        self._form_widgets.append((widget, state))
        return widget

    def _make_btn(self, parent, text, command, kind="secondary", small=False, **kw):
        palette = {
            "secondary": ("#283044", "#343e58", FG, "#7a8299"),
            "accent": (ACCENT, ACCENT_HOVER, "#ffffff", "#858ba6"),
            "ghost": (CARD, "#283044", MUTED, "#606980"),
            "soft": ("#222b42", "#2d3854", "#b9ccff", "#65708c"),
            "danger": ("#3a2632", "#4b303f", "#ffa3ad", "#7c6770"),
            "yellow": (WARN, "#ffca7d", "#1d1508", "#8f7853"),
        }
        bg, hover, fg, dfg = palette.get(kind, palette["secondary"])
        font = (FONT, 9, "bold") if kind == "accent" and not small else (FONT, 9)
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=hover,
            activeforeground=fg,
            disabledforeground=dfg,
            relief="flat",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            padx=(10 if small else 14),
            pady=(4 if small else (7 if kind == "accent" else 6)),
            font=font,
            **kw,
        )

        def on_enter(_e):
            if str(btn.cget("state")) != "disabled":
                btn.configure(bg=hover)

        def on_leave(_e):
            if str(btn.cget("state")) != "disabled":
                btn.configure(bg=bg)

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        return btn

    def _make_entry(self, parent, textvariable, font_size=9, width=8, justify="left"):
        ent = tk.Entry(
            parent,
            textvariable=textvariable,
            bg=INPUT_BG,
            fg=FG,
            insertbackground=FG,
            disabledbackground="#11151e",
            disabledforeground=MUTED2,
            readonlybackground=INPUT_BG,
            relief="flat",
            highlightthickness=1,
            highlightbackground=LINE,
            highlightcolor=ACCENT,
            selectbackground="#3a4680",
            selectforeground="#ffffff",
            font=(FONT, font_size),
            width=width,
            justify=justify,
            bd=0,
        )
        ent.configure(insertwidth=1)
        return ent

    def _make_combobox(self, parent, textvariable, values, readonly=True, width=12):
        cb = ttk.Combobox(
            parent,
            textvariable=textvariable,
            values=values,
            state="readonly" if readonly else "normal",
            width=width,
            style="TCombobox",
            font=(FONT, 9),
        )
        # 防止滚轮滚过下拉框时误改参数
        cb.bind("<MouseWheel>", lambda e: "break")
        return cb

    def _card(self, parent, number: str, title: str, badge_var: tk.StringVar | None = None):
        frame = tk.Frame(parent, bg=CARD, highlightbackground=LINE, highlightthickness=1)
        frame.pack(fill="x", padx=12, pady=(0, 10))
        head = tk.Frame(frame, bg=CARD)
        head.pack(fill="x", padx=12, pady=(11, 8))
        num = tk.Label(
            head,
            text=number,
            bg=ACCENT_BG,
            fg=ACCENT_DIM,
            font=(FONT, 8, "bold"),
            width=2,
            pady=1,
        )
        num.pack(side="left")
        tk.Label(head, text=title, bg=CARD, fg=FG, font=(FONT, 10, "bold")).pack(side="left", padx=(8, 0))
        badge = None
        if badge_var is not None:
            badge = tk.Label(
                head,
                textvariable=badge_var,
                bg="#242b3c",
                fg=MUTED,
                font=(FONT, 8),
                padx=7,
                pady=2,
            )
            badge.pack(side="right")
        body = tk.Frame(frame, bg=CARD)
        body.pack(fill="x", padx=12, pady=(0, 12))
        return body, badge

    def _grid_field(self, parent, row: int, col: int, label: str, factory, reg_state: str | None = None):
        cell = tk.Frame(parent, bg=CARD)
        cell.grid(row=row, column=col, sticky="ew", padx=(0 if col == 0 else 6, 6 if col == 0 else 0), pady=(0, 9))
        tk.Label(cell, text=label, bg=CARD, fg=MUTED, font=(FONT, 8), anchor="w").pack(fill="x")
        widget = factory(cell)
        widget.pack(fill="x", pady=(3, 0), ipady=3)
        self._reg(widget, reg_state)
        return widget

    # ------------------------------------------------------------------
    # 顶部与底部
    # ------------------------------------------------------------------
    def _build_header(self):
        # 与猫娘生成器保持一致：68px 品牌头像（按 DPI 缩放），顶部 14、底部 8 留白
        dpi_scale = 1.0
        try:
            dpi_scale = max(1.0, self.root.winfo_fpixels("1i") / 96.0)
        except Exception:
            pass
        icon_px = max(48, int(round(68 * dpi_scale)))
        header_h = icon_px + 22
        header = tk.Frame(self.root, bg=HEADER_BG, height=header_h)
        header.pack(side="top", fill="x")
        header.pack_propagate(False)
        tk.Frame(header, bg="#222942", height=1).pack(side="bottom", fill="x")

        left = tk.Frame(header, bg=HEADER_BG)
        left.pack(side="left", padx=18, pady=(14, 8))
        icon_path = None
        for _icon_name in ("trainer_icon.png", "icon.png"):
            _candidate = self.res_dir / _icon_name
            if _candidate.is_file():
                icon_path = _candidate
                break
        if icon_path is not None:
            try:
                im = Image.open(icon_path).convert("RGBA").resize((icon_px, icon_px), Image.Resampling.LANCZOS)
                self._header_icon = ImageTk.PhotoImage(im)
                tk.Label(left, image=self._header_icon, bg=HEADER_BG, bd=0, highlightthickness=0).pack(side="left", padx=(0, 12))
            except Exception:
                pass
        titles = tk.Frame(left, bg=HEADER_BG)
        titles.pack(side="left")
        row = tk.Frame(titles, bg=HEADER_BG)
        row.pack(anchor="w")
        tk.Label(row, text="Lora 训练器", bg=HEADER_BG, fg=FG, font=(FONT, 17, "bold")).pack(side="left")
        tk.Label(row, text=f"  v{APP_VERSION}", bg=HEADER_BG, fg=MUTED2, font=(FONT, 9)).pack(side="left", pady=(6, 0))
        tk.Label(
            titles,
            text="把一组图片，训练成你的专属角色或画风 LoRA",
            bg=HEADER_BG,
            fg=MUTED,
            font=(FONT, 9),
        ).pack(anchor="w", pady=(1, 0))

        right = tk.Frame(header, bg=HEADER_BG)
        right.pack(side="right", padx=18, pady=12)
        top_row = tk.Frame(right, bg=HEADER_BG)
        top_row.pack(anchor="e")
        btn_help = self._make_btn(top_row, "使用说明", self._open_help, kind="ghost", small=True)
        btn_help.configure(bg="#1b2133", fg="#bcc7e0")
        btn_help.pack(side="left", padx=(0, 8))
        dev_box = tk.Frame(top_row, bg="#1a2135", highlightbackground="#2c3858", highlightthickness=1)
        dev_box.pack(side="left")
        inner = tk.Frame(dev_box, bg="#1a2135")
        inner.pack(padx=10, pady=(5, 5))
        tk.Label(inner, text="●", bg="#1a2135", fg=OKC, font=(FONT, 8)).pack(side="left")
        gpu = _gpu_display_name()
        tk.Label(inner, text=f" {gpu} · DirectML", bg="#1a2135", fg="#b7e8ff", font=(FONT, 9)).pack(side="left")
        tk.Label(right, text="本地离线运行 · 图片与模型不会上传", bg=HEADER_BG, fg=MUTED2, font=(FONT, 8)).pack(
            anchor="e", pady=(4, 0)
        )

    def _build_footer(self):
        footer = tk.Frame(self.root, bg="#090b10", height=28)
        footer.pack(side="bottom", fill="x")
        footer.pack_propagate(False)
        self.lbl_footer_dot = tk.Label(footer, text="●", bg="#090b10", fg=MUTED, font=(FONT, 8))
        self.lbl_footer_dot.pack(side="left", padx=(18, 4))
        self.lbl_footer = tk.Label(footer, text="就绪", bg="#090b10", fg=MUTED, font=(FONT, 8))
        self.lbl_footer.pack(side="left")
        tk.Label(
            footer,
            text=f"v{APP_VERSION} · 工作目录：{self.data_dir}",
            bg="#090b10",
            fg=MUTED2,
            font=(FONT, 8),
        ).pack(side="right", padx=18)

    # ------------------------------------------------------------------
    # 主体
    # ------------------------------------------------------------------
    def _build_body(self):
        body = tk.Frame(self.root, bg=BG)
        body.pack(side="top", fill="both", expand=True, padx=16, pady=(12, 10))
        self._build_left(body)
        self._build_right(body)

    # ---------------- 左栏 ----------------
    def _build_left(self, parent):
        left = tk.Frame(parent, bg=PANEL, width=452, highlightbackground=LINE, highlightthickness=1)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        self.left_panel = left

        lh = tk.Frame(left, bg=PANEL)
        lh.pack(fill="x", padx=14, pady=(11, 7))
        tk.Label(lh, text="训练设置", bg=PANEL, fg=FG, font=(FONT, 11, "bold")).pack(side="left")
        tk.Label(lh, text="自动保存", bg=PANEL, fg=MUTED2, font=(FONT, 8)).pack(side="right")

        # 固定底栏：预计摘要 + 操作按钮
        foot = tk.Frame(left, bg=PANEL)
        foot.pack(side="bottom", fill="x", padx=12, pady=(6, 12))
        plan_box = tk.Frame(foot, bg="#141a29", highlightbackground="#2b3554", highlightthickness=1)
        plan_box.pack(fill="x", pady=(0, 10))
        self.lbl_plan_main = tk.Label(
            plan_box, text="选择训练集后自动计算步数", bg="#141a29", fg="#c8caff", font=(FONT, 10, "bold"), anchor="w"
        )
        self.lbl_plan_main.pack(fill="x", padx=10, pady=(7, 0))
        self.lbl_plan_sub = tk.Label(
            plan_box,
            text="底模 + 训练集 + 预处理 + 参数 → 专属 LoRA",
            bg="#141a29",
            fg=MUTED,
            font=(FONT, 8),
            anchor="w",
            justify="left",
        )
        self.lbl_plan_sub.pack(fill="x", padx=10, pady=(2, 7))

        self.btn_start = self._make_btn(foot, "开始训练", self.start_training, kind="accent")
        self.btn_start.configure(font=(FONT, 11, "bold"), pady=9)
        self.btn_start.pack(fill="x")
        btns = tk.Frame(foot, bg=PANEL)
        btns.pack(fill="x", pady=(8, 0))
        btns.grid_columnconfigure(0, weight=1, uniform="act")
        btns.grid_columnconfigure(1, weight=1, uniform="act")
        btns.grid_columnconfigure(2, weight=1, uniform="act")
        self.btn_continue = self._make_btn(btns, "继续训练", self.continue_training_from_file, kind="yellow", small=True)
        self.btn_continue.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.btn_continue.configure(pady=6, font=(FONT, 9, "bold"))
        self.btn_pause = self._make_btn(btns, "暂停训练", self._toggle_pause, kind="soft", small=True)
        self.btn_pause.grid(row=0, column=1, sticky="ew", padx=3)
        self.btn_pause.configure(pady=6)
        self.btn_stop = self._make_btn(btns, "停止训练", self._stop_training, kind="danger", small=True)
        self.btn_stop.grid(row=0, column=2, sticky="ew", padx=(3, 0))
        self.btn_stop.configure(pady=6)
        self._set_action_buttons_idle()

        # 滚动设置区
        host = tk.Frame(left, bg=PANEL)
        host.pack(side="top", fill="both", expand=True)
        self.left_canvas = tk.Canvas(host, bg=PANEL, highlightthickness=0, bd=0, takefocus=0)
        self.left_sb = ttk.Scrollbar(
            host, orient="vertical", command=self.left_canvas.yview, style="Panel.Vertical.TScrollbar"
        )
        self.left_canvas.configure(yscrollcommand=self.left_sb.set)
        self.left_sb.pack(side="right", fill="y")
        self.left_canvas.pack(side="left", fill="both", expand=True)
        self.left_inner = tk.Frame(self.left_canvas, bg=PANEL)
        self.left_win = self.left_canvas.create_window((0, 0), window=self.left_inner, anchor="nw")
        self.left_inner.bind(
            "<Configure>", lambda e: self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all"))
        )
        self.left_canvas.bind(
            "<Configure>", lambda e: self.left_canvas.itemconfigure(self.left_win, width=e.width)
        )
        self.root.bind_all("<MouseWheel>", self._on_mousewheel, add="+")

        # ---------- 卡片 1：底模与触发词 ----------
        self.var_arch_badge = tk.StringVar(value="未识别")
        c1, badge1 = self._card(self.left_inner, "1", "底模与触发词", self.var_arch_badge)
        self.lbl_arch_badge = badge1

        row_m = tk.Frame(c1, bg=CARD)
        row_m.pack(fill="x")
        self.ent_model = self._make_entry(row_m, self.var_model, font_size=9, width=10)
        self.ent_model.pack(side="left", fill="x", expand=True)
        self.ent_model.bind("<Return>", self._commit_model_entry)
        self.ent_model.bind("<FocusOut>", self._commit_model_entry)
        self._reg(self.ent_model)
        self.btn_pick_model = self._make_btn(row_m, "文件", self._pick_model_file, small=True)
        self.btn_pick_model.pack(side="left", padx=(6, 0))
        self._reg(self.btn_pick_model)
        self.btn_pick_model_dir = self._make_btn(row_m, "目录", self._pick_model_dir, small=True)
        self.btn_pick_model_dir.pack(side="left", padx=(4, 0))
        self._reg(self.btn_pick_model_dir)

        grid = tk.Frame(c1, bg=CARD)
        grid.pack(fill="x", pady=(9, 0))
        grid.grid_columnconfigure(0, weight=3, uniform="meta")
        grid.grid_columnconfigure(1, weight=3, uniform="meta")
        grid.grid_columnconfigure(2, weight=4, uniform="meta")

        def meta_cell(col, label, textvariable, pad):
            cell = tk.Frame(grid, bg=CARD)
            cell.grid(row=0, column=col, sticky="ew", padx=pad)
            tk.Label(cell, text=label, bg=CARD, fg=MUTED, font=(FONT, 8), anchor="w").pack(fill="x")
            widget = self._make_entry(cell, textvariable)
            widget.pack(fill="x", pady=(3, 0), ipady=3)
            self._reg(widget)
            return widget

        self.ent_trigger = meta_cell(0, "触发词（如 yani）", self.var_trigger, (0, 3))

        cell_class = tk.Frame(grid, bg=CARD)
        cell_class.grid(row=0, column=1, sticky="ew", padx=(3, 3))
        tk.Label(cell_class, text="类别词（下拉选择）", bg=CARD, fg=MUTED, font=(FONT, 8), anchor="w").pack(fill="x")
        self.var_class_display = tk.StringVar(value="")
        self.cb_class_word = self._make_combobox(
            cell_class, self.var_class_display, CLASS_WORD_LABELS, readonly=True, width=10
        )
        self.cb_class_word.pack(fill="x", pady=(3, 0))
        self.cb_class_word.bind("<<ComboboxSelected>>", self._on_class_word_selected)
        self._reg(self.cb_class_word)

        self.ent_name = meta_cell(2, "输出名称", self.var_name, (3, 0))
        self.lbl_out_hint = tk.Label(
            c1,
            text="保存位置：outputs\\输出名_日期_时间\\输出名.safetensors",
            bg=CARD,
            fg=MUTED2,
            font=(FONT, 8),
            anchor="w",
        )
        self.lbl_out_hint.pack(fill="x", pady=(6, 0))

        # ---------- 卡片 2：训练集 ----------
        self.var_dataset_badge = tk.StringVar(value="未选择")
        c2, badge2 = self._card(self.left_inner, "2", "训练集", self.var_dataset_badge)
        self.lbl_dataset_badge = badge2

        row_d = tk.Frame(c2, bg=CARD)
        row_d.pack(fill="x")
        self.ent_dataset = self._make_entry(row_d, self.var_dataset, font_size=9, width=10)
        self.ent_dataset.configure(state="readonly", readonlybackground=INPUT_BG)
        self.ent_dataset.pack(side="left", fill="x", expand=True)
        self._reg(self.ent_dataset)
        self.btn_pick_dataset = self._make_btn(row_d, "选择", self._pick_dataset, small=True)
        self.btn_pick_dataset.pack(side="left", padx=(6, 0))
        self._reg(self.btn_pick_dataset)
        self.btn_import_dataset = self._make_btn(row_d, "导入", self._pick_dataset_images, small=True)
        self.btn_import_dataset.pack(side="left", padx=(4, 0))
        self._reg(self.btn_import_dataset)
        self.btn_open_dataset = self._make_btn(row_d, "打开", self._open_dataset_folder, small=True)
        self.btn_open_dataset.pack(side="left", padx=(4, 0))
        self._reg(self.btn_open_dataset)

        self.thumb_wrap = tk.Frame(c2, bg=INPUT_BG, height=68, highlightbackground=LINE_SOFT, highlightthickness=1)
        self.thumb_wrap.pack(fill="x", pady=(8, 0))
        self.thumb_wrap.pack_propagate(False)
        self.thumb_host = tk.Frame(self.thumb_wrap, bg=INPUT_BG)
        self.thumb_host.pack(fill="both", expand=True, padx=6, pady=4)
        self._thumb_placeholder_text = "把图片或文件夹拖到这里，或点上方「选择 / 导入」"
        self.thumb_placeholder = tk.Label(
            self.thumb_host,
            text=self._thumb_placeholder_text,
            bg=INPUT_BG,
            fg=MUTED2,
            font=(FONT, 8),
        )
        self.thumb_placeholder.pack(expand=True)
        self.lbl_dataset_drop_hint = tk.Label(
            c2,
            text="双击打开图片 · 右键缩略图可删除 · 拖入会复制到 pictures",
            bg=CARD,
            fg=MUTED2,
            font=(FONT, 8),
            anchor="w",
            justify="left",
            wraplength=396,
        )
        self.lbl_dataset_drop_hint.pack(fill="x", pady=(5, 0))
        for _w in (self.thumb_wrap, self.thumb_host, self.thumb_placeholder, self.lbl_dataset_drop_hint):
            self._register_drop(_w)

        txt_cap = (
            "导入的图片会复制到软件目录 pictures 文件夹，不改动原始图片；"
            "在「3 预处理」中可自动生成同名 .txt 标注并重命名。"
        )
        tk.Label(
            c2, text=txt_cap, bg=CARD, fg=MUTED2, font=(FONT, 8), justify="left", anchor="w", wraplength=396
        ).pack(fill="x", pady=(4, 0))

        # ---------- 卡片 3：预处理 ----------
        self.var_pre_badge = tk.StringVar(value="未处理")
        c3, badge_pre = self._card(self.left_inner, "3", "预处理", self.var_pre_badge)
        self.lbl_pre_badge = badge_pre

        row_p = tk.Frame(c3, bg=CARD)
        row_p.pack(fill="x")
        self.btn_preprocess = self._make_btn(row_p, "自动标注 + 重命名", self._start_preprocess, kind="soft", small=True)
        self.btn_preprocess.configure(pady=5)
        self.btn_preprocess.pack(side="left")
        self._reg(self.btn_preprocess)
        self.chk_pre_overwrite = tk.Checkbutton(
            row_p,
            text="覆盖已有标注",
            variable=self.var_pre_overwrite,
            bg=CARD,
            fg=MUTED,
            activebackground=CARD,
            activeforeground=FG,
            selectcolor=INPUT_BG,
            disabledforeground=MUTED2,
            highlightthickness=0,
            bd=0,
            font=(FONT, 8),
            cursor="hand2",
        )
        self.chk_pre_overwrite.pack(side="right")
        self._reg(self.chk_pre_overwrite)

        self.lbl_pre_status = tk.Label(
            c3,
            text="导入图片后点上方按钮：自动写入 .txt 标注，并重命名为 img_001、img_002…",
            bg=CARD,
            fg=MUTED,
            font=(FONT, 8),
            justify="left",
            anchor="w",
            wraplength=396,
        )
        self.lbl_pre_status.pack(fill="x", pady=(6, 0))

        lb_host = tk.Frame(c3, bg=INPUT_BG, highlightbackground=LINE_SOFT, highlightthickness=1)
        lb_host.pack(fill="x", pady=(8, 0))
        self.lb_pre_images = tk.Listbox(
            lb_host,
            height=4,
            bg=INPUT_BG,
            fg=FG,
            selectbackground=ACCENT,
            selectforeground="#ffffff",
            highlightthickness=0,
            bd=0,
            font=(FONT, 9),
            activestyle="none",
            exportselection=False,
        )
        pre_sb = ttk.Scrollbar(
            lb_host, orient="vertical", command=self.lb_pre_images.yview, style="Panel.Vertical.TScrollbar"
        )
        self.lb_pre_images.configure(yscrollcommand=pre_sb.set)
        self.lb_pre_images.pack(side="left", fill="x", expand=True, padx=(8, 2), pady=4)
        pre_sb.pack(side="right", fill="y")
        self.lb_pre_images.bind("<<ListboxSelect>>", self._on_pre_list_select)
        self._reg(self.lb_pre_images)

        row_name = tk.Frame(c3, bg=CARD)
        row_name.pack(fill="x", pady=(6, 0))
        self.ent_pre_name = self._make_entry(row_name, self.var_pre_name, font_size=9, width=10)
        self.ent_pre_name.pack(side="left", fill="x", expand=True)
        self.ent_pre_name.bind("<Return>", self._apply_pre_name_rename)
        self._reg(self.ent_pre_name)
        self.btn_pre_rename = self._make_btn(row_name, "重命名", self._apply_pre_name_rename, small=True)
        self.btn_pre_rename.pack(side="left", padx=(6, 0))
        self._reg(self.btn_pre_rename)

        tk.Label(
            c3,
            text="在上方列表选中图片后，可在这里修改文件名（含扩展名），点「重命名」或按回车生效；同名 .txt 会一起改名。",
            bg=CARD,
            fg=MUTED2,
            font=(FONT, 8),
            justify="left",
            anchor="w",
            wraplength=396,
        ).pack(fill="x", pady=(5, 0))

        row_cap = tk.Frame(c3, bg=CARD)
        row_cap.pack(fill="x", pady=(8, 0))
        tk.Label(
            row_cap,
            text="提示词（可编辑，保存到同名 .txt）",
            bg=CARD,
            fg=MUTED,
            font=(FONT, 8),
            anchor="w",
        ).pack(side="left")
        self.var_pre_caption_meta = tk.StringVar(value="")
        self.lbl_pre_caption_meta = tk.Label(
            row_cap,
            textvariable=self.var_pre_caption_meta,
            bg=CARD,
            fg=MUTED2,
            font=(FONT, 8),
            anchor="e",
        )
        self.lbl_pre_caption_meta.pack(side="right")

        cap_host = tk.Frame(c3, bg=INPUT_BG, highlightbackground=LINE_SOFT, highlightthickness=1)
        cap_host.pack(fill="x", pady=(4, 0))
        self.txt_pre_caption = tk.Text(
            cap_host,
            height=5,
            bg=INPUT_BG,
            fg=FG,
            insertbackground=FG,
            selectbackground="#3a4680",
            selectforeground="#ffffff",
            relief="flat",
            bd=0,
            highlightthickness=0,
            font=(FONT, 8),
            wrap="word",
            padx=8,
            pady=6,
            spacing1=1,
            spacing3=1,
            undo=True,
            maxundo=500,
        )
        cap_sb = ttk.Scrollbar(
            cap_host, orient="vertical", command=self.txt_pre_caption.yview, style="Panel.Vertical.TScrollbar"
        )
        self.txt_pre_caption.configure(yscrollcommand=cap_sb.set)
        self.txt_pre_caption.pack(side="left", fill="x", expand=True, padx=(0, 2))
        cap_sb.pack(side="right", fill="y")
        self.txt_pre_caption.bind("<<Modified>>", self._on_pre_caption_modified)
        self.txt_pre_caption.bind("<Control-s>", self._apply_pre_caption_save)
        self.txt_pre_caption.bind("<Control-S>", self._apply_pre_caption_save)
        self._reg(self.txt_pre_caption)
        self._pre_caption_loading = False
        self._pre_caption_dirty = False
        self._pre_caption_image_path = ""

        row_cap_foot = tk.Frame(c3, bg=CARD)
        row_cap_foot.pack(fill="x", pady=(5, 0))
        self.lbl_pre_caption_hint = tk.Label(
            row_cap_foot,
            text="选中上方图片后，可在这里查看或修改提示词。",
            bg=CARD,
            fg=MUTED2,
            font=(FONT, 8),
            justify="left",
            anchor="w",
            wraplength=292,
        )
        self.lbl_pre_caption_hint.pack(side="left", fill="x", expand=True)
        self.btn_pre_save_caption = self._make_btn(
            row_cap_foot, "保存提示词", self._apply_pre_caption_save, kind="soft", small=True
        )
        self.btn_pre_save_caption.configure(pady=3)
        self.btn_pre_save_caption.pack(side="right", padx=(6, 0))
        self._reg(self.btn_pre_save_caption)

        # ---------- 卡片 4：训练参数 ----------
        self.var_param_badge = tk.StringVar(value="自动适配")
        c4, _ = self._card(self.left_inner, "4", "训练参数", self.var_param_badge)
        pg = tk.Frame(c4, bg=CARD)
        pg.pack(fill="x")
        pg.grid_columnconfigure(0, weight=1, uniform="param")
        pg.grid_columnconfigure(1, weight=1, uniform="param")

        self.cb_res = self._grid_field(
            pg, 0, 0, "分辨率（分桶）",
            lambda p: self._make_combobox(p, self.var_res, resolution_options("sdxl"), readonly=True),
            "readonly",
        )
        self.cb_rank = self._grid_field(
            pg, 0, 1, "网络维度 Rank",
            lambda p: self._make_combobox(p, self.var_rank, ["4", "8", "16", "32", "64"], readonly=False),
            "normal",
        )
        self.ent_alpha = self._grid_field(pg, 1, 0, "Alpha（缩放系数）", lambda p: self._make_entry(p, self.var_alpha))
        self.cb_lr = self._grid_field(
            pg, 1, 1, "学习率",
            lambda p: self._make_combobox(p, self.var_lr, ["1e-4", "5e-5", "2e-4", "5e-4", "1e-3"], readonly=False),
            "normal",
        )
        self.ent_epochs = self._grid_field(pg, 2, 0, "训练轮数", lambda p: self._make_entry(p, self.var_epochs))
        self.ent_batch = self._grid_field(pg, 2, 1, "批大小（显存不足请填 1）", lambda p: self._make_entry(p, self.var_batch))
        self.ent_accum = self._grid_field(pg, 3, 0, "梯度累积", lambda p: self._make_entry(p, self.var_accum))
        self.ent_save = self._grid_field(
            pg, 3, 1, "保存间隔（轮，0=仅最终保存）", lambda p: self._make_entry(p, self.var_save)
        )
        self.ent_seed = self._grid_field(
            pg, 4, 0, "随机种子（-1=每次随机）", lambda p: self._make_entry(p, self.var_seed)
        )

        self.chk_lowvram = tk.Checkbutton(
            c4,
            text="低显存模式（梯度检查点，推荐开启）",
            variable=self.var_lowvram,
            bg=CARD,
            fg=FG,
            activebackground=CARD,
            activeforeground=FG,
            selectcolor=INPUT_BG,
            disabledforeground=MUTED2,
            highlightthickness=0,
            bd=0,
            font=(FONT, 9),
            anchor="w",
            cursor="hand2",
        )
        self.chk_lowvram.pack(fill="x", pady=(1, 4))
        self._reg(self.chk_lowvram)

        self.chk_flip = tk.Checkbutton(
            c4,
            text="随机水平翻转（数据增强）",
            variable=self.var_flip,
            bg=CARD,
            fg=FG,
            activebackground=CARD,
            activeforeground=FG,
            selectcolor=INPUT_BG,
            disabledforeground=MUTED2,
            highlightthickness=0,
            bd=0,
            font=(FONT, 9),
            anchor="w",
            cursor="hand2",
        )
        self.chk_flip.pack(fill="x", pady=(0, 5))
        self._reg(self.chk_flip)

        tk.Label(
            c4,
            text="新手建议：角色用 Rank 16 / Alpha 16，画风用 Rank 8 / Alpha 8；学习率先用 1e-4，图片 10～30 张可先练 10 轮看效果。",
            bg=CARD,
            fg=MUTED2,
            font=(FONT, 8),
            justify="left",
            anchor="w",
            wraplength=396,
        ).pack(fill="x", pady=(2, 0))

    # ---------------- 右栏 ----------------
    def _build_right(self, parent):
        right = tk.Frame(parent, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))

        # 横幅容器（通常为空，不占高度）
        self.banner_slot = tk.Frame(right, bg=BG)
        self.banner_slot.pack(fill="x")

        # 三个统计卡片
        stats = tk.Frame(right, bg=BG)
        stats.pack(fill="x", pady=(0, 12))
        self.stats_row = stats
        for i in range(3):
            stats.grid_columnconfigure(i, weight=1, uniform="stat")
        cards = []
        for idx, (title, color) in enumerate(
            [("训练进度", ACCENT), ("当前 Loss", CYAN), ("预计剩余", WARN)]
        ):
            card = tk.Frame(stats, bg=PANEL, highlightbackground=LINE, highlightthickness=1)
            card.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 5, 0 if idx == 2 else 5))
            strip = tk.Frame(card, bg=color, width=3)
            strip.pack(side="left", fill="y")
            strip.pack_propagate(False)
            body = tk.Frame(card, bg=PANEL)
            body.pack(side="left", fill="both", expand=True, padx=14, pady=(11, 11))
            tk.Label(body, text=title, bg=PANEL, fg=MUTED, font=(FONT, 9), anchor="w").pack(fill="x")
            val = tk.Label(body, text="—", bg=PANEL, fg=FG, font=(FONT, 22, "bold"), anchor="w")
            val.pack(fill="x", pady=(3, 1))
            sub = tk.Label(body, text="等待开始", bg=PANEL, fg=MUTED2, font=(FONT, 8), anchor="w")
            sub.pack(fill="x")
            cards.append((val, sub))
        self.lbl_pct, self.lbl_pct_sub = cards[0]
        self.lbl_loss, self.lbl_loss_sub = cards[1]
        self.lbl_eta, self.lbl_eta_sub = cards[2]

        # Loss 曲线
        curve_card = tk.Frame(right, bg=PANEL, highlightbackground=LINE, highlightthickness=1)
        curve_card.pack(fill="x", pady=(0, 12))
        ch = tk.Frame(curve_card, bg=PANEL)
        ch.pack(fill="x", padx=14, pady=(11, 4))
        tk.Label(ch, text="Loss 曲线", bg=PANEL, fg=FG, font=(FONT, 10, "bold")).pack(side="left")
        self.lbl_curve_info = tk.Label(ch, text="等待训练数据", bg=PANEL, fg=MUTED2, font=(FONT, 8))
        self.lbl_curve_info.pack(side="right")
        self.curve = tk.Canvas(curve_card, bg="#0d1018", height=186, highlightthickness=0, bd=0)
        self.curve.pack(fill="x", padx=12, pady=(2, 12))
        self.curve.bind("<Configure>", lambda e: self.draw_curve())

        # 日志
        log_card = tk.Frame(right, bg=PANEL, highlightbackground=LINE, highlightthickness=1)
        log_card.pack(fill="both", expand=True)
        lh = tk.Frame(log_card, bg=PANEL)
        lh.pack(fill="x", padx=14, pady=(10, 7))
        tk.Label(lh, text="训练日志", bg=PANEL, fg=FG, font=(FONT, 10, "bold")).pack(side="left")
        self.btn_open_out = self._make_btn(lh, "打开输出目录", self._open_output_root, small=True)
        self.btn_open_out.configure(bg="#242c3f", fg="#c1c9dd")
        self.btn_open_out.pack(side="right")
        self.btn_open_run = self._make_btn(lh, "本次目录", self._open_run_dir, kind="ghost", small=True)
        self.btn_open_run.configure(state="disabled")
        self.btn_open_run.pack(side="right", padx=(0, 6))

        log_host = tk.Frame(log_card, bg="#0b0d14", highlightbackground=LINE_SOFT, highlightthickness=1)
        log_host.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.log_text = tk.Text(
            log_host,
            bg="#0b0e15",
            fg="#c9d1e3",
            insertbackground=FG,
            relief="flat",
            wrap="word",
            bd=0,
            highlightthickness=0,
            padx=10,
            pady=8,
            font=(FONT, 9),
            spacing1=1,
            spacing3=2,
            selectbackground="#34416e",
            selectforeground="#ffffff",
            state="disabled",
        )
        self.log_sb = ttk.Scrollbar(
            log_host, orient="vertical", command=self.log_text.yview, style="Dark.Vertical.TScrollbar"
        )
        self.log_sb.pack(side="right", fill="y")
        self.log_text.pack(side="left", fill="both", expand=True)
        self.log_text.configure(yscrollcommand=self.log_sb.set)
        self.log_text.tag_configure("time", foreground="#586279")
        self.log_text.tag_configure("info", foreground="#c3cbe0")
        self.log_text.tag_configure("step", foreground="#a6a9ff")
        self.log_text.tag_configure("ok", foreground="#62dda6")
        self.log_text.tag_configure("warn", foreground="#ffbe6b")
        self.log_text.tag_configure("err", foreground="#ff7f8d")
        self.log_text.tag_configure("muted", foreground="#778198")
        self._initial_log()

    # ------------------------------------------------------------------
    # 初始值与状态恢复
    # ------------------------------------------------------------------
    def _find_initial_model(self) -> str:
        saved = str(self.settings.get("model_path") or "").strip()
        if saved and os.path.exists(saved):
            return saved
        search_dirs = [
            self.data_dir / "models",
            self.data_dir.parent / "models",
            self.data_dir.parent.parent / "猫娘生成器" / "models",
            Path(r"D:\猫娘生成器\models"),
        ]
        seen = set()
        for d in search_dirs:
            try:
                key = str(d.resolve()).lower()
            except Exception:
                key = str(d).lower()
            if key in seen or not d.is_dir():
                continue
            seen.add(key)
            try:
                files = [
                    f
                    for f in sorted(d.iterdir())
                    if f.is_file() and f.suffix.lower() in (".safetensors", ".ckpt")
                ]
            except Exception:
                continue
            if files:
                return str(files[0])
        return saved

    def _load_initial_values(self):
        st = self.settings
        model = self._find_initial_model()
        dataset = str(st.get("dataset_dir") or "").strip()
        if dataset and not os.path.isdir(dataset):
            dataset = ""
        self.var_trigger.set(str(st.get("trigger") or ""))
        saved_class = st.get("class_word")
        self.var_class.set("Characters" if saved_class is None else coerce_class_word(saved_class))
        self.var_name.set(str(st.get("output_name") or "my_lora"))
        rank = str(st.get("rank") or "8")
        self.var_rank.set(rank)
        self._last_rank = rank
        self.var_alpha.set(str(st.get("alpha") or rank))
        self.var_lr.set(str(st.get("lr") or "1e-4"))
        self.var_epochs.set(str(st.get("epochs") or "10"))
        self.var_batch.set(str(st.get("batch_size") or "1"))
        self.var_accum.set(str(st.get("grad_accum") or "1"))
        self.var_save.set(str(st.get("save_every") if st.get("save_every") is not None else "2"))
        self.var_seed.set(str(st.get("seed") if st.get("seed") is not None else "42"))
        self.var_lowvram.set(bool(st.get("low_vram", True)))
        self.var_flip.set(bool(st.get("flip", True)))
        saved_res = parse_resolution(str(st.get("resolution") or "")) or 1024
        self.var_res.set(resolution_display(saved_res))

        self.var_model.set(model)
        self._apply_model(model, announce=False, initial=True, saved_res=saved_res, quiet=True)

        # 训练集固定使用软件目录下的 pictures 文件夹（导入 / 拖放只复制副本，不改动原始图片）
        try:
            self.pictures_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        self.var_dataset.set(str(self.pictures_dir))
        self._apply_dataset(str(self.pictures_dir), initial=True, update_name=False)

    def _bind_traces(self):
        for var in (
            self.var_model,
            self.var_dataset,
            self.var_trigger,
            self.var_class,
            self.var_name,
            self.var_res,
            self.var_alpha,
            self.var_lr,
            self.var_epochs,
            self.var_batch,
            self.var_accum,
            self.var_save,
            self.var_seed,
            self.var_lowvram,
            self.var_flip,
        ):
            var.trace_add("write", self._on_any_change)
        self.var_rank.trace_add("write", self._on_rank_change)
        self.var_trigger.trace_add("write", self._on_caption_input_change)
        self.var_class.trace_add("write", self._on_caption_input_change)
        self.var_class.trace_add("write", self._update_class_word_display)
        self.var_model.trace_add("write", self._on_model_typed_change)
        self._trace_on = True
        self._update_class_word_display()

    # ------------------------------------------------------------------
    # 数据集、模型与参数事件
    # ------------------------------------------------------------------
    def _on_any_change(self, *_args):
        if not self._trace_on:
            return
        self.update_plan()
        self._schedule_save()

    def _on_rank_change(self, *_args):
        if not self._trace_on:
            return
        new = str(self.var_rank.get()).strip()
        old = str(self._last_rank).strip()
        alpha = str(self.var_alpha.get()).strip()
        try:
            new_i = int(new)
        except Exception:
            new_i = None
        try:
            old_i = int(old)
        except Exception:
            old_i = None
        if new_i is not None:
            if not alpha:
                self.var_alpha.set(str(new_i))
            else:
                try:
                    if old_i is not None and int(float(alpha)) == old_i:
                        self.var_alpha.set(str(new_i))
                except Exception:
                    pass
            self._last_rank = str(new_i)
        self.update_plan()
        self._schedule_save()

    def _on_class_word_selected(self, _event=None):
        cb = getattr(self, "cb_class_word", None)
        if cb is None:
            return
        label = str(cb.get() or "")
        if label not in CLASS_WORD_VALUE_BY_LABEL:
            return
        self._set_class_word(CLASS_WORD_VALUE_BY_LABEL[label])

    def _set_class_word(self, value: str):
        self.var_class.set(str(value or ""))
        self._update_class_word_display()

    def _update_class_word_display(self, *_args):
        if not hasattr(self, "var_class_display"):
            return
        value = str(self.var_class.get() or "").strip()
        if value not in CLASS_WORD_VALUES:
            value = ""
        try:
            self.var_class_display.set(value)
        except Exception:
            pass

    def _on_caption_input_change(self, *_args):
        if not self._trace_on:
            return
        if self._rescan_job is not None:
            try:
                self.root.after_cancel(self._rescan_job)
            except Exception:
                pass
        self._rescan_job = self.root.after(350, self._rescan_dataset_later)

    def _rescan_dataset_later(self):
        self._rescan_job = None
        self._refresh_dataset(render_thumbs=False)
        self.update_plan()

    def _on_model_typed_change(self, *_args):
        if not self._trace_on:
            return
        if self._model_job is not None:
            try:
                self.root.after_cancel(self._model_job)
            except Exception:
                pass
        self._model_job = self.root.after(650, self._model_typed_commit)

    def _model_typed_commit(self):
        self._model_job = None
        path = self.var_model.get().strip().strip('"')
        if path != self.arch_path:
            self._apply_model(path, announce=False, initial=False, quiet=True)

    def _commit_model_entry(self, _event=None):
        if self._model_job is not None:
            try:
                self.root.after_cancel(self._model_job)
            except Exception:
                pass
            self._model_job = None
        path = self.var_model.get().strip().strip('"')
        if path != self.arch_path:
            self._apply_model(path, announce=False, initial=False, quiet=True)
        self._schedule_save()

    def _apply_model(self, path: str, announce=False, initial=False, saved_res=None, quiet=False, force_default_res=False) -> bool:
        path = str(path or "").strip().strip('"')
        self.arch_path = path
        old_arch = self.arch
        self.var_model.set(path)
        self.root.after_idle(lambda: self.ent_model.xview_moveto(1.0))
        if not path:
            self.arch = ""
            self.var_arch_badge.set("未识别")
            self.lbl_arch_badge.configure(bg="#242b3c", fg=MUTED)
            return False
        try:
            arch = detect_arch(path)
        except Exception as exc:
            self.arch = ""
            self.var_arch_badge.set("未识别")
            self.lbl_arch_badge.configure(bg="#3b2630", fg="#ff9aa5")
            if announce and not quiet:
                messagebox.showwarning("无法识别底模", str(exc), parent=self.root)
            elif not quiet:
                self._set_footer(f"底模无法识别：{os.path.basename(path)}", "warn")
            return False

        self.arch = arch
        label = "SDXL 底模" if arch == "sdxl" else "SD 1.5 底模"
        self.var_arch_badge.set(label)
        self.lbl_arch_badge.configure(bg="#1f3a32", fg="#79e5b4")
        options = resolution_options(arch)
        self.cb_res.configure(values=options)
        allowed = [parse_resolution(o) for o in options]
        recommended = 1024 if arch == "sdxl" else 512
        cur = parse_resolution(self.var_res.get())
        target = None
        if initial:
            if saved_res in allowed:
                target = saved_res
            else:
                target = recommended
        elif force_default_res or old_arch != arch or cur not in allowed:
            target = recommended
        else:
            target = cur
        if target is not None:
            self.var_res.set(resolution_display(target))
        if announce:
            self._set_footer(f"已载入底模：{label}（{os.path.basename(os.path.normpath(path))}）", "ok")
        self.update_plan()
        self._schedule_save()
        return True

    def _pick_model_file(self):
        cur = self.var_model.get().strip()
        initial = os.path.dirname(cur) if cur and os.path.isdir(os.path.dirname(cur)) else str(self.data_dir)
        p = filedialog.askopenfilename(
            parent=self.root,
            title="选择 SDXL / SD 1.5 底模文件",
            initialdir=initial,
            filetypes=[("Stable Diffusion 底模", "*.safetensors *.ckpt"), ("所有文件", "*.*")],
        )
        if p:
            self._apply_model(p, announce=True, force_default_res=True)

    def _pick_model_dir(self):
        cur = self.var_model.get().strip()
        initial = cur if cur and os.path.isdir(cur) else (os.path.dirname(cur) if cur and os.path.isdir(os.path.dirname(cur)) else str(self.data_dir))
        d = filedialog.askdirectory(parent=self.root, title="选择 diffusers 格式模型文件夹", initialdir=initial, mustexist=True)
        if d:
            self._apply_model(d, announce=True, force_default_res=True)

    def _pick_dataset(self):
        if self.running or self.preprocessing:
            return
        initial = str(self.data_dir)
        d = filedialog.askdirectory(
            parent=self.root,
            title="选择要导入训练集的图片文件夹（复制到 pictures，不改原图）",
            initialdir=initial,
            mustexist=True,
        )
        if d:
            self._import_image_paths([d])

    def _pick_dataset_images(self):
        if self.running or self.preprocessing:
            return
        initial = str(self.data_dir)
        paths = filedialog.askopenfilenames(
            parent=self.root,
            title="选择要导入训练集的图片（可多选，复制到 pictures）",
            initialdir=initial,
            filetypes=[("图片文件", "*.png *.jpg *.jpeg *.webp *.bmp"), ("所有文件", "*.*")],
        )
        if paths:
            self._import_image_paths(list(paths))

    # ------------------------------------------------------------------
    # 训练集导入：点击多选 / 拖放 / 双击缩略图打开
    # ------------------------------------------------------------------
    def _register_drop(self, widget):
        if not getattr(self, "dnd_ready", False):
            return
        try:
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind("<<DropEnter>>", self._on_drop_enter)
            widget.dnd_bind("<<DropLeave>>", self._on_drop_leave)
            widget.dnd_bind("<<Drop>>", self._on_drop)
        except Exception:
            pass

    def _set_drop_hover(self, on: bool):
        self._drop_hover = bool(on)
        try:
            self.thumb_wrap.configure(highlightbackground=ACCENT if on else LINE_SOFT)
        except Exception:
            pass
        ph = getattr(self, "thumb_placeholder", None)
        if ph is not None:
            try:
                if ph.winfo_exists():
                    ph.configure(
                        text="松开鼠标，导入图片或文件夹" if on else self._thumb_placeholder_text,
                        fg=ACCENT_DIM if on else MUTED2,
                    )
            except Exception:
                pass
        hint = getattr(self, "lbl_dataset_drop_hint", None)
        if hint is not None:
            try:
                hint.configure(fg=ACCENT_DIM if on else MUTED2)
            except Exception:
                pass

    def _on_drop_enter(self, _event):
        if not self.running and not self.preprocessing:
            self._set_drop_hover(True)
        return DND_COPY

    def _on_drop_leave(self, _event):
        self._set_drop_hover(False)
        return DND_COPY

    def _on_drop(self, event):
        self._set_drop_hover(False)
        data = getattr(event, "data", "") or ""
        paths: list[str] = []
        if isinstance(data, (tuple, list)):
            paths = [str(p) for p in data]
        else:
            text = str(data)
            try:
                paths = [str(p) for p in self.root.tk.splitlist(text)]
            except Exception:
                paths = [text.strip("{}")]
        paths = [p.strip().strip('"') for p in paths if str(p).strip()]
        if paths:
            self.root.after(30, lambda p=paths: self._handle_dropped_paths(p))
        return DND_COPY

    def _handle_dropped_paths(self, paths):
        self._set_drop_hover(False)
        if self.running:
            messagebox.showinfo(
                "训练进行中", "正在训练时不能修改训练集，请等待训练完成或先停止训练。", parent=self.root
            )
            return
        if self.preprocessing:
            messagebox.showinfo(
                "正在预处理", "正在自动标注 / 重命名训练集，请等待预处理完成后再导入图片。", parent=self.root
            )
            return
        self._import_image_paths(paths)

    def _collect_images_in_dir(self, folder) -> list[str]:
        out: list[str] = []
        try:
            for cur_dir, dirs, files in os.walk(folder):
                dirs[:] = sorted(
                    d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "cache", "_cache")
                )
                for fn in sorted(files):
                    if fn.startswith("."):
                        continue
                    if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                        out.append(os.path.join(cur_dir, fn))
        except Exception:
            return out
        return out

    def _existing_image_index(self, target: Path) -> dict[int, list[Path]]:
        """按文件大小索引目标文件夹里已有的图片，用于按内容去重。"""
        index: dict[int, list[Path]] = {}
        try:
            for cur_dir, dirs, files in os.walk(target):
                dirs[:] = sorted(
                    d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "cache", "_cache")
                )
                for fn in files:
                    if fn.startswith("."):
                        continue
                    if os.path.splitext(fn)[1].lower() not in IMAGE_EXTS:
                        continue
                    p = Path(cur_dir) / fn
                    try:
                        size = p.stat().st_size
                    except Exception:
                        continue
                    index.setdefault(size, []).append(p)
        except Exception:
            pass
        return index

    def _files_identical(self, p1: Path, p2: Path) -> bool:
        try:
            if p1.stat().st_size != p2.stat().st_size:
                return False
            h1, h2 = hashlib.sha1(), hashlib.sha1()
            with open(p1, "rb") as f1, open(p2, "rb") as f2:
                while True:
                    b1 = f1.read(1 << 20)
                    b2 = f2.read(1 << 20)
                    if not b1 and not b2:
                        break
                    if b1 != b2:
                        return False
                    h1.update(b1)
                    h2.update(b2)
            return h1.digest() == h2.digest()
        except Exception:
            return False

    def _copy_images_into(self, sources, target: Path) -> tuple[int, int, int]:
        target.mkdir(parents=True, exist_ok=True)
        try:
            target_res = target.resolve()
        except Exception:
            target_res = target
        existing_by_size = self._existing_image_index(target)

        def duplicate_in_target(sp: Path) -> bool:
            try:
                size = sp.stat().st_size
            except Exception:
                return False
            for tp in existing_by_size.get(size, []):
                if self._files_identical(sp, tp):
                    return True
            return False

        added = duplicated = skipped = 0
        seen: set[str] = set()
        for src in sources:
            sp = Path(src)
            if sp.suffix.lower() not in IMAGE_EXTS or not sp.is_file():
                skipped += 1
                continue
            try:
                key = str(sp.resolve()).lower()
            except Exception:
                key = str(sp).lower()
            if key in seen:
                continue
            seen.add(key)
            try:
                sp.resolve().relative_to(target_res)
                duplicated += 1
                continue
            except Exception:
                pass
            if duplicate_in_target(sp):
                duplicated += 1
                continue
            dest = None
            stem, suffix = sp.stem, sp.suffix
            try:
                for idx in range(0, 1000):
                    cand = target / (sp.name if idx == 0 else f"{stem}_{idx}{suffix}")
                    if not cand.exists():
                        dest = cand
                        break
                    if self._files_identical(sp, cand):
                        dest = None
                        break
            except Exception:
                dest = None
            if dest is None:
                duplicated += 1
                continue
            try:
                shutil.copy2(sp, dest)
            except Exception:
                skipped += 1
                continue
            try:
                existing_by_size.setdefault(dest.stat().st_size, []).append(dest)
            except Exception:
                pass
            src_txt = sp.with_suffix(".txt")
            dst_txt = dest.with_suffix(".txt")
            if src_txt.is_file() and not dst_txt.exists():
                try:
                    shutil.copy2(src_txt, dst_txt)
                except Exception:
                    pass
            added += 1
        return added, duplicated, skipped

    def _import_image_paths(self, paths):
        if self.running:
            messagebox.showinfo(
                "训练进行中", "正在训练时不能修改训练集，请等待训练完成或先停止训练。", parent=self.root
            )
            return
        if self.preprocessing:
            messagebox.showinfo(
                "正在预处理", "正在自动标注 / 重命名训练集，请等待预处理完成后再导入图片。", parent=self.root
            )
            return
        raw = [str(p).strip().strip('"') for p in (paths or []) if str(p).strip()]
        dirs = [p for p in raw if os.path.isdir(p)]
        files = [p for p in raw if os.path.isfile(p)]
        img_files = [p for p in files if os.path.splitext(p)[1].lower() in IMAGE_EXTS]
        target = self.pictures_dir
        try:
            target.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

        # 只拖入 / 选择了 pictures 本身：直接刷新，不重复复制
        if len(dirs) == 1 and not img_files and not files:
            try:
                same = Path(dirs[0]).resolve() == target.resolve()
            except Exception:
                same = False
            if same:
                self._apply_dataset(str(target), initial=False, update_name=False)
                self._set_footer(f"pictures 已是当前训练集（{len(self.dataset_items)} 张图片）", "ok")
                return

        sources = list(img_files)
        for d in dirs:
            sources.extend(self._collect_images_in_dir(d))
        if not sources:
            self._set_footer("没有找到可导入的图片", "warn")
            messagebox.showinfo(
                "未找到图片",
                "拖入 / 选择的内容里没有支持的图片。\n支持格式：png / jpg / jpeg / webp / bmp。",
                parent=self.root,
            )
            return

        added, dup, skipped = self._copy_images_into(sources, target)
        self._apply_dataset(str(target), initial=False, update_name=False)

        extra = []
        if dup:
            extra.append(f"{dup} 张已存在")
        if skipped:
            extra.append(f"跳过 {skipped} 个")
        suffix = "（" + "，".join(extra) + "）" if extra else ""
        if added:
            self._set_footer(f"已导入 {added} 张图片到 pictures{suffix}", "ok")
            self.log_line(f"已导入 {added} 张图片 → {target}{suffix}（原图未改动）", "ok")
            self.log_line("提示：可在「3 预处理」中自动标注并重命名，或者直接修改下方文件名。", "muted")
        elif dup:
            self._set_footer(f"所选图片都已在 pictures 中（{dup} 张）", "warn")
            self.log_line(f"没有新增图片：{dup} 张图片已在 pictures 中（原图未改动）。", "warn")
        else:
            self._set_footer("导入失败：没有复制任何图片", "error")
            messagebox.showinfo(
                "导入失败", "没有成功复制任何图片，请检查文件是否可读取、pictures 文件夹是否可写。", parent=self.root
            )

    def _open_dataset_image(self, path: str):
        p = str(path or "")
        if not p or not os.path.isfile(p):
            messagebox.showinfo("提示", "这张图片不存在或已被移动。", parent=self.root)
            return
        try:
            os.startfile(p)
        except Exception as exc:
            messagebox.showinfo("提示", f"无法打开图片：{exc}", parent=self.root)

    def _bind_thumb_actions(self, widget, path: str):
        widget.bind("<Double-Button-1>", lambda e, p=path: self._open_dataset_image(p))
        widget.bind("<Button-3>", lambda e, p=path: self._show_thumb_menu(e, p))

    def _show_thumb_menu(self, event, path: str):
        if self.running or self.preprocessing:
            return
        menu = getattr(self, "_thumb_menu", None)
        if menu is None:
            menu = tk.Menu(
                self.root,
                tearoff=0,
                bg=CARD,
                fg=FG,
                activebackground=ACCENT,
                activeforeground="#ffffff",
                disabledforeground=MUTED2,
                bd=0,
                relief="flat",
                font=(FONT, 9),
            )
            self._thumb_menu = menu
        menu.delete(0, "end")
        menu.add_command(label="打开图片", command=lambda p=path: self._open_dataset_image(p))
        menu.add_separator()
        menu.add_command(
            label="删除图片",
            foreground=ERRC,
            activeforeground="#ffffff",
            command=lambda p=path: self._delete_dataset_image(p),
        )
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            try:
                menu.grab_release()
            except Exception:
                pass

    def _delete_dataset_image(self, path: str):
        """从 pictures 训练集中删除图片及其同名 .txt 标注（不影响外部原图）。"""
        if self.running or self.preprocessing:
            messagebox.showinfo("请稍候", "训练或预处理进行中，暂时不能删除训练集图片。", parent=self.root)
            return
        try:
            root = self.pictures_dir.resolve()
            target = Path(path).resolve()
            target.relative_to(root)
        except Exception:
            messagebox.showwarning("无法删除", "只能删除 pictures 文件夹里的训练集图片。", parent=self.root)
            return
        rel = os.path.relpath(target, root).replace("\\", "/")
        if not target.is_file():
            messagebox.showinfo("提示", "这张图片已经不存在，列表将刷新。", parent=self.root)
            self._refresh_dataset(render_thumbs=True)
            self.update_plan()
            return
        cap = target.with_suffix(".txt")
        has_cap = cap.is_file()
        extra = "\n对应的同名 .txt 标注也会一起删除。" if has_cap else ""
        msg = (
            f"确定要从训练集删除这张图片吗？\n\n{rel}{extra}\n\n"
            "只会删除 pictures 里的副本，不会影响你的原始图片。"
        )
        if not messagebox.askyesno(
            "删除图片", msg, parent=self.root, default=messagebox.NO, icon="warning"
        ):
            return
        try:
            os.remove(str(target))
        except Exception as exc:
            messagebox.showerror(
                "删除失败",
                f"无法删除图片：{exc}\n\n请检查图片是否被其他程序占用后重试。",
                parent=self.root,
            )
            self.log_line(f"删除图片失败：{rel}（{exc}）", "err")
            return
        cap_deleted = False
        cap_err = ""
        try:
            if cap.is_file():
                os.remove(str(cap))
                cap_deleted = True
        except Exception as exc:
            cap_err = str(exc)
        self._refresh_dataset(render_thumbs=True)
        self.update_plan()
        self._schedule_save()
        self._set_footer(f"已从训练集删除：{target.name}", "ok")
        suffix = "及同名 .txt" if cap_deleted else ""
        self.log_line(f"已删除训练集图片：{rel}{suffix}（原图未改动）", "ok")
        if cap_err:
            self.log_line(f"提示：图片已删除，但同名 .txt 删除失败：{cap_err}", "warn")

    def _apply_dataset(self, path: str, initial=False, update_name=False):
        path = str(path or "").strip().strip('"')
        self._dataset_path = path
        self.var_dataset.set(path)
        self.root.after_idle(lambda: self.ent_dataset.xview_moveto(1.0))
        if not initial and update_name and path:
            cur = self.var_name.get().strip()
            if not cur or cur == "my_lora":
                folder = Path(path).name or "dataset"
                self.var_name.set(safe_filename(f"{folder}_lora")[:60])
        self._refresh_dataset(render_thumbs=True)
        self.update_plan()
        self._schedule_save()

    def _refresh_dataset(self, render_thumbs=True, select_path=None):
        d = self.var_dataset.get().strip().strip('"')
        items = scan_dataset(d, self.var_trigger.get(), self.var_class.get()) if d else []
        self.dataset_items = items
        if items:
            with_txt = sum(1 for x in items if x["has_caption"])
            empty = sum(1 for x in items if not x["caption"])
            if empty:
                self.var_dataset_badge.set(f"{len(items)} 张 · {with_txt} 张带标注 · {empty} 张缺标注")
                self.lbl_dataset_badge.configure(bg="#3b2f1f", fg="#ffc470")
            else:
                self.var_dataset_badge.set(f"{len(items)} 张图片 · {with_txt} 张带标注")
                self.lbl_dataset_badge.configure(bg="#1f3a32", fg="#79e5b4")
        elif d and os.path.isdir(d):
            self.var_dataset_badge.set("文件夹里没有图片")
            self.lbl_dataset_badge.configure(bg="#3b2f1f", fg="#ffc470")
        elif d:
            self.var_dataset_badge.set("路径不存在")
            self.lbl_dataset_badge.configure(bg="#3b2630", fg="#ff9aa5")
        else:
            self.var_dataset_badge.set("未选择")
            self.lbl_dataset_badge.configure(bg="#242b3c", fg=MUTED)
        if render_thumbs:
            self._render_thumbnails()
        self._refresh_pre_list(select_path=select_path)
        self._update_pre_summary()

    def _update_dataset_badge(self):
        if not hasattr(self, "var_dataset_badge"):
            return
        items = getattr(self, "dataset_items", [])
        if not items:
            return
        with_txt = sum(1 for x in items if x.get("has_caption"))
        empty = sum(1 for x in items if not x.get("caption"))
        if empty:
            self.var_dataset_badge.set(f"{len(items)} 张 · {with_txt} 张带标注 · {empty} 张缺标注")
            self.lbl_dataset_badge.configure(bg="#3b2f1f", fg="#ffc470")
        else:
            self.var_dataset_badge.set(f"{len(items)} 张图片 · {with_txt} 张带标注")
            self.lbl_dataset_badge.configure(bg="#1f3a32", fg="#79e5b4")

    # ------------------------------------------------------------------
    # 卡片 3：预处理（自动标注 + 自动重命名 + 手动改名）
    # ------------------------------------------------------------------
    def _set_pre_status(self, text: str, kind: str = "muted"):
        colors = {"muted": MUTED, "running": ACCENT_DIM, "ok": OKC, "warn": WARN, "error": ERRC}
        try:
            self.lbl_pre_status.configure(text=text, fg=colors.get(kind, MUTED))
        except Exception:
            pass

    def _refresh_pre_list(self, select_path=None):
        lb = getattr(self, "lb_pre_images", None)
        if lb is None:
            return
        prev_rel = None
        try:
            sel = lb.curselection()
            old_items = getattr(self, "pre_list_items", [])
            if sel and sel[0] < len(old_items):
                prev_rel = old_items[sel[0]].get("rel")
        except Exception:
            prev_rel = None
        self.pre_list_items = list(self.dataset_items)
        try:
            lb.delete(0, "end")
            for it in self.pre_list_items:
                lb.insert("end", it.get("rel") or os.path.basename(it["path"]))
        except Exception:
            pass
        if not self.pre_list_items:
            self.var_pre_name.set("")
            self._show_pre_caption(-1)
            return
        idx_sel = 0
        if select_path:
            target = os.path.normcase(os.path.abspath(str(select_path)))
            for i, it in enumerate(self.pre_list_items):
                if os.path.normcase(os.path.abspath(it["path"])) == target:
                    idx_sel = i
                    break
        elif prev_rel:
            for i, it in enumerate(self.pre_list_items):
                if it.get("rel") == prev_rel:
                    idx_sel = i
                    break
        try:
            lb.selection_set(idx_sel)
            lb.activate(idx_sel)
            lb.see(idx_sel)
        except Exception:
            pass
        self.var_pre_name.set(os.path.basename(self.pre_list_items[idx_sel]["path"]))
        self._show_pre_caption(idx_sel)

    def _on_pre_list_select(self, _event=None):
        try:
            sel = self.lb_pre_images.curselection()
            if sel and sel[0] < len(self.dataset_items):
                it = self.dataset_items[sel[0]]
                self.var_pre_name.set(os.path.basename(it["path"]))
                self._show_pre_caption(sel[0])
        except Exception:
            pass

    def _show_pre_caption(self, idx: int):
        """在预处理卡片里显示并编辑选中图片的 .txt 提示词。"""
        txt = getattr(self, "txt_pre_caption", None)
        if txt is None:
            return
        if getattr(self, "_pre_caption_dirty", False):
            self._save_pre_caption(silent=True)
        items = getattr(self, "pre_list_items", []) or []
        self._pre_caption_loading = True
        self._pre_caption_dirty = False
        self._pre_caption_image_path = ""
        meta = ""
        hint = "选中上方图片后，可在这里查看或修改提示词。"
        hint_color = MUTED2
        try:
            txt.configure(state="normal")
            txt.delete("1.0", "end")
            if not items:
                hint = "导入图片后，选中图片即可在这里查看或修改提示词。"
            elif idx < 0 or idx >= len(items):
                hint = "请在列表中选中一张图片。"
            else:
                it = items[idx]
                self._pre_caption_image_path = str(it.get("path") or "")
                raw = normalize_caption(it.get("raw_caption") or "")
                has_file = bool(it.get("has_caption"))
                if raw:
                    txt.insert("1.0", raw)
                    meta = f"{len(raw)} 字符 · 来自同名 .txt"
                    hint = "可直接修改；点「保存提示词」或按 Ctrl+S 写入同名 .txt。"
                elif has_file:
                    meta = "空标注"
                    hint = "同名 .txt 目前是空的，可在这里直接输入提示词并保存。"
                    hint_color = WARN
                else:
                    meta = "暂无标注"
                    hint = "当前图片还没有 .txt 提示词，可在这里输入后点「保存提示词」。"
                    hint_color = WARN
            txt.edit_reset()
            txt.edit_modified(False)
            txt.yview_moveto(0.0)
            if self.running or self.preprocessing:
                txt.configure(state="disabled")
            if hasattr(self, "var_pre_caption_meta"):
                self.var_pre_caption_meta.set(meta)
            if hasattr(self, "lbl_pre_caption_meta"):
                self.lbl_pre_caption_meta.configure(fg=MUTED2)
            if hasattr(self, "lbl_pre_caption_hint"):
                self.lbl_pre_caption_hint.configure(text=hint, fg=hint_color)
        except Exception:
            pass
        finally:
            self._pre_caption_loading = False

    def _on_pre_caption_modified(self, _event=None):
        txt = getattr(self, "txt_pre_caption", None)
        if txt is None:
            return
        try:
            if not txt.edit_modified():
                return
            if not getattr(self, "_pre_caption_loading", False):
                self._pre_caption_dirty = True
                if hasattr(self, "var_pre_caption_meta"):
                    self.var_pre_caption_meta.set("已修改 · 未保存")
                if hasattr(self, "lbl_pre_caption_meta"):
                    self.lbl_pre_caption_meta.configure(fg=WARN)
            txt.edit_modified(False)
        except Exception:
            pass

    def _apply_pre_caption_save(self, _event=None):
        if self._save_pre_caption(silent=False):
            self._refresh_dataset(render_thumbs=False)
        return "break"

    def _save_pre_caption(self, silent=False) -> bool:
        """把提示词框内容写入当前图片的同名 .txt；清空则移除 .txt。"""
        if self.running or self.preprocessing:
            if not silent:
                messagebox.showinfo("请稍候", "训练或预处理进行中，暂时不能修改提示词。", parent=self.root)
            return False
        txt = getattr(self, "txt_pre_caption", None)
        image_path = getattr(self, "_pre_caption_image_path", "")
        if txt is None or not image_path:
            if not silent:
                messagebox.showinfo("提示", "请先在上方列表中选中一张图片。", parent=self.root)
            return False
        image = Path(image_path)
        try:
            target = image.resolve()
            target.relative_to(self.pictures_dir.resolve())
        except Exception:
            if not silent:
                messagebox.showwarning("无法保存", "只能保存 pictures 文件夹里图片的提示词。", parent=self.root)
            return False
        if not target.is_file():
            if not silent:
                messagebox.showinfo("提示", "这张图片不存在或已被删除，无法保存提示词。", parent=self.root)
            return False
        raw = txt.get("1.0", "end-1c")
        text = normalize_caption(raw)
        cap = target.with_suffix(".txt")
        if not text:
            removed = False
            try:
                if cap.is_file():
                    os.remove(str(cap))
                    removed = True
            except Exception as exc:
                messagebox.showerror("保存失败", f"无法移除提示词文件：{exc}", parent=self.root)
                self.log_line(f"清空提示词失败：{cap.name}（{exc}）", "err")
                return False
            self._pre_caption_dirty = False
            self._pre_caption_loading = True
            try:
                txt.delete("1.0", "end")
                txt.edit_reset()
                txt.edit_modified(False)
            finally:
                self._pre_caption_loading = False
            for coll in (getattr(self, "dataset_items", []), getattr(self, "pre_list_items", [])):
                for it in coll:
                    try:
                        if os.path.normcase(os.path.abspath(it.get("path", ""))) == os.path.normcase(str(target)):
                            it["has_caption"] = False
                            it["caption_file"] = ""
                            it["raw_caption"] = ""
                            it["caption"] = ""
                    except Exception:
                        pass
            self._update_dataset_badge()
            self._update_pre_summary()
            if hasattr(self, "var_pre_caption_meta"):
                self.var_pre_caption_meta.set("暂无标注")
            if hasattr(self, "lbl_pre_caption_meta"):
                self.lbl_pre_caption_meta.configure(fg=MUTED2)
            if hasattr(self, "lbl_pre_caption_hint"):
                self.lbl_pre_caption_hint.configure(
                    text="当前图片还没有 .txt 提示词，可在这里输入后点「保存提示词」。", fg=WARN
                )
            if removed:
                if silent:
                    self.log_line(f"已清空提示词并移除：{cap.name}", "muted")
                else:
                    self.log_line(f"已清空提示词并移除：{cap.name}", "ok")
                    self._set_footer(f"已清空提示词：{target.name}", "ok")
            elif not silent:
                messagebox.showinfo("提示", "提示词为空，未保存。", parent=self.root)
            return True
        try:
            cap.write_text(text, encoding="utf-8")
        except Exception as exc:
            messagebox.showerror("保存失败", f"无法写入提示词文件：{exc}", parent=self.root)
            self.log_line(f"保存提示词失败：{cap.name}（{exc}）", "err")
            return False
        self._pre_caption_dirty = False
        self._pre_caption_loading = True
        try:
            txt.delete("1.0", "end")
            txt.insert("1.0", text)
            txt.edit_reset()
            txt.edit_modified(False)
            txt.yview_moveto(0.0)
        finally:
            self._pre_caption_loading = False
        for coll in (getattr(self, "dataset_items", []), getattr(self, "pre_list_items", [])):
            for it in coll:
                try:
                    if os.path.normcase(os.path.abspath(it.get("path", ""))) == os.path.normcase(str(target)):
                        it["has_caption"] = True
                        it["caption_file"] = str(cap)
                        it["raw_caption"] = text
                        it["caption"] = compose_caption(
                            text, self.var_trigger.get(), self.var_class.get()
                        )
                except Exception:
                    pass
        self._update_dataset_badge()
        self._update_pre_summary()
        if hasattr(self, "var_pre_caption_meta"):
            self.var_pre_caption_meta.set(f"{len(text)} 字符 · 来自同名 .txt")
        if hasattr(self, "lbl_pre_caption_meta"):
            self.lbl_pre_caption_meta.configure(fg=MUTED2)
        if hasattr(self, "lbl_pre_caption_hint"):
            self.lbl_pre_caption_hint.configure(
                text="可直接修改；点「保存提示词」或按 Ctrl+S 写入同名 .txt。", fg=MUTED2
            )
        if silent:
            self.log_line(f"已自动保存提示词：{cap.name}（{len(text)} 字符）", "muted")
        else:
            self.log_line(f"已保存提示词：{cap.name}（{len(text)} 字符）", "ok")
            self._set_footer(f"已保存提示词：{target.name}", "ok")
        return True

    def _update_pre_summary(self):
        if not hasattr(self, "lbl_pre_badge") or getattr(self, "preprocessing", False):
            return
        items = getattr(self, "dataset_items", [])
        n = len(items)
        if n == 0:
            self.var_pre_badge.set("未处理")
            self.lbl_pre_badge.configure(bg="#242b3c", fg=MUTED)
            self._set_pre_status(
                "导入图片后点上方按钮：自动写入 .txt 标注，并重命名为 img_001、img_002…", "muted"
            )
            return
        captioned = sum(1 for x in items if normalize_caption(x.get("raw_caption") or ""))
        if captioned >= n:
            self.var_pre_badge.set(f"已标注 {n} 张")
            self.lbl_pre_badge.configure(bg="#1f3a32", fg="#79e5b4")
            self._set_pre_status(
                "全部图片已有 .txt 标注；可在下方列表中选中图片查看提示词、修改文件名。", "muted"
            )
        else:
            pending = n - captioned
            self.var_pre_badge.set(f"待处理 {pending} 张")
            self.lbl_pre_badge.configure(bg="#3b2f1f", fg="#ffc470")
            self._set_pre_status(
                f"有 {pending} 张图片还没有 .txt 标注，点「自动标注 + 重命名」处理。", "muted"
            )

    def _apply_pre_name_rename(self, _event=None):
        if self.running or self.preprocessing:
            messagebox.showinfo("请稍候", "训练或预处理进行中，暂时不能重命名图片。", parent=self.root)
            return "break"
        sel = self.lb_pre_images.curselection()
        if not sel or sel[0] >= len(self.dataset_items):
            messagebox.showinfo("提示", "请先在上方列表中选中一张图片。", parent=self.root)
            return "break"
        if getattr(self, "_pre_caption_dirty", False):
            if not self._save_pre_caption(silent=False):
                return "break"
        old_path = self.dataset_items[sel[0]]["path"]
        new_name = self.var_pre_name.get().strip()
        ok, result = self._rename_dataset_image(old_path, new_name)
        if not ok:
            messagebox.showwarning("无法重命名", result, parent=self.root)
            return "break"
        if os.path.normcase(os.path.abspath(result)) != os.path.normcase(os.path.abspath(old_path)):
            self._refresh_dataset(render_thumbs=True, select_path=result)
            self.update_plan()
            self._schedule_save()
            self._set_footer(f"已重命名为：{os.path.basename(result)}", "ok")
            self.log_line(f"已重命名：{os.path.basename(old_path)} → {os.path.basename(result)}", "ok")
        else:
            self.var_pre_name.set(os.path.basename(old_path))
        return "break"

    def _rename_dataset_image(self, old_path: str, new_name: str) -> tuple[bool, str]:
        old = Path(str(old_path or ""))
        if not old.is_file():
            return False, "这张图片不存在或已被移动。"
        raw = str(new_name or "").strip()
        if not raw:
            return False, "文件名不能为空。"
        if any(c in raw for c in '<>:"/\\|?*') or any(ord(c) < 32 for c in raw):
            return False, '文件名不能包含 < > : " / \\ | ? * 等字符。'
        if raw.endswith((".", " ")):
            return False, "文件名不能以点或空格结尾。"
        if len(raw) > 120:
            return False, "文件名太长，请控制在 120 个字符以内。"
        p = Path(raw)
        if not p.suffix:
            raw = raw + old.suffix
            p = Path(raw)
        if p.suffix.lower() not in IMAGE_EXTS:
            return False, "只支持 png / jpg / jpeg / webp / bmp 扩展名。"
        reserved = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
        if p.stem.upper() in reserved:
            return False, "这是 Windows 保留文件名，请换一个名称。"
        dest = old.with_name(raw)
        if dest.name == old.name:
            return True, str(old)
        same_casefold = dest.name.lower() == old.name.lower()
        if not same_casefold and dest.exists():
            return False, f"已存在同名文件：{dest.name}"
        old_cap = old.with_suffix(".txt")
        dest_cap = dest.with_suffix(".txt")
        if not same_casefold and dest_cap.exists():
            return False, f"已存在同名标注文件：{dest_cap.name}"
        tmp = old.with_name(f".__rn_{uuid.uuid4().hex[:8]}{old.suffix}")
        try:
            old.rename(tmp)
            try:
                tmp.rename(dest)
            except Exception:
                try:
                    tmp.rename(old)
                except Exception:
                    pass
                raise
        except Exception as exc:
            return False, f"重命名失败：{exc}"
        if old_cap.is_file():
            try:
                if old_cap.name.lower() == dest_cap.name.lower():
                    tmp_cap = old_cap.with_name(f".__rn_{uuid.uuid4().hex[:8]}.txt")
                    old_cap.rename(tmp_cap)
                    tmp_cap.rename(dest_cap)
                else:
                    old_cap.rename(dest_cap)
            except Exception as exc:
                try:
                    if dest.exists() and not old.exists():
                        dest.rename(old)
                except Exception:
                    pass
                return False, f"图片已改名，但 .txt 标注重命名失败：{exc}"
        return True, str(dest)

    def _start_preprocess(self):
        if self.running or self.preprocessing:
            return
        d = self.pictures_dir
        try:
            d.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        items = scan_dataset(d, self.var_trigger.get(), self.var_class.get())
        if not items:
            self._apply_dataset(str(d), initial=False, update_name=False)
            messagebox.showinfo(
                "还没有图片",
                "请先在「2 训练集」中通过「选择 / 导入」或拖放添加图片。\n"
                "导入的图片会复制到软件目录的 pictures 文件夹，不改动原始图片。",
                parent=self.root,
            )
            return
        if getattr(self, "_pre_caption_dirty", False):
            if not self._save_pre_caption(silent=False):
                return
        try:
            self._save_settings_now()
        except Exception:
            pass
        self.preprocessing = True
        self._pre_q = queue.Queue()
        self._hide_banner()
        self._set_form_enabled(False)
        self.btn_start.configure(state="disabled", text="预处理中…", bg="#343a52")
        self.btn_continue.configure(state="disabled", bg="#4a3b24")
        self.btn_preprocess.configure(text="处理中…")
        self.var_pre_badge.set("处理中…")
        self.lbl_pre_badge.configure(bg="#262a52", fg=ACCENT_DIM)
        self._set_pre_status(f"准备预处理：共 {len(items)} 张图片…", "running")
        self.log_line(f"开始预处理：共 {len(items)} 张图片（WD14 自动标注 + 自动重命名）", "info")
        self._set_footer("正在预处理训练集图片…", "running")
        overwrite = bool(self.var_pre_overwrite.get())
        self._pre_thread = threading.Thread(
            target=self._preprocess_worker,
            args=(str(d), overwrite, self.var_trigger.get(), self.var_class.get()),
            daemon=True,
        )
        self._pre_thread.start()
        self.root.after(80, self._poll_preprocess_queue)

    def _preprocess_worker(self, dataset_dir: str, overwrite: bool, trigger: str, class_word: str):
        q = self._pre_q
        try:
            import captioner

            items = scan_dataset(dataset_dir, trigger, class_word)
            n = len(items)
            if not n:
                q.put(("done", {"ok": False, "error": "训练集文件夹里没有图片。"}))
                return
            tagger = None
            model_error = ""

            def on_model_status(msg):
                q.put(("status", str(msg)))

            counts = {"model": 0, "existing": 0, "fallback": 0}
            plans = []
            for idx, it in enumerate(items, 1):
                old = Path(it["path"])
                q.put(("status", f"正在标注 {idx}/{n}：{old.name}"))
                existing_raw = ""
                if it.get("has_caption"):
                    try:
                        existing_raw = normalize_caption(
                            Path(it["caption_file"]).read_text(encoding="utf-8", errors="ignore")
                        )
                    except Exception:
                        existing_raw = ""
                caption = ""
                source = ""
                if existing_raw and not overwrite:
                    caption = existing_raw
                    source = "existing"
                else:
                    # 统一使用内置 WD14 模型标注，不再读取图片元数据里的提示词
                    if tagger is None and not model_error:
                        try:
                            env_model_dir = str(os.environ.get("LORA_TAGGER_MODEL_DIR") or "").strip()
                            if env_model_dir:
                                model_dir = Path(env_model_dir)
                            else:
                                bundled = captioner.bundled_model_dir()
                                model_dir = bundled if bundled is not None else (self.data_dir / "models" / "wd14_tagger")
                            tagger = captioner.Wd14Tagger(model_dir, status_cb=on_model_status)
                            tagger.load()
                        except Exception as exc:
                            tagger = None
                            model_error = str(exc)
                    if tagger is not None:
                        try:
                            caption = tagger.predict(str(old))
                            source = "model" if caption else ""
                        except Exception as exc:
                            model_error = str(exc)
                            tagger = None
                            caption = ""
                    if not caption:
                        caption = normalize_caption(class_word) or normalize_caption(trigger)
                        source = "fallback"
                        reason = model_error.splitlines()[0] if model_error else "WD14 模型未返回标签"
                        q.put(("log", f"提示：{old.name} WD14 自动标注失败（{reason}），已写入默认标注。", "warn"))
                counts[source] += 1
                dest = old.with_name(f"img_{idx:03d}{old.suffix.lower()}")
                plans.append(
                    {"old": old, "dest": dest, "caption": caption, "source": source, "moved": False, "tmp": None}
                )

            # 第一阶段：需要改名的图片都先改成临时名，避免 img_001 之类的名字互相覆盖
            for pl in plans:
                old, dest = pl["old"], pl["dest"]
                if old == dest:
                    continue
                tmp = old.with_name(f".__pre_{uuid.uuid4().hex[:8]}{old.suffix}")
                try:
                    old.rename(tmp)
                    pl["tmp"] = tmp
                    pl["moved"] = True
                except Exception as exc:
                    pl["error"] = f"{old.name}: 重命名失败 {exc}"

            # 已成功挪走的旧图片，其旧 .txt 内容已在内存里，删除旧文件避免留下错位标注
            for pl in plans:
                if pl["moved"]:
                    old_cap = pl["old"].with_suffix(".txt")
                    try:
                        if old_cap.is_file():
                            old_cap.unlink()
                    except Exception:
                        pass

            renamed = 0
            errors = []
            for pl in plans:
                old, dest = pl["old"], pl["dest"]
                if pl.get("error"):
                    errors.append(pl["error"])
                    continue
                src_img = Path(pl["tmp"]) if pl["moved"] else old
                try:
                    if pl["moved"]:
                        src_img.rename(dest)
                        pl["tmp"] = None
                        renamed += 1
                    dest.with_suffix(".txt").write_text(pl["caption"], encoding="utf-8")
                except Exception as exc:
                    errors.append(f"{old.name}: 写入失败 {exc}")
                    if pl.get("tmp") and Path(pl["tmp"]).exists() and not old.exists():
                        try:
                            Path(pl["tmp"]).rename(old)
                        except Exception:
                            pass
            q.put(
                (
                    "done",
                    {
                        "ok": True,
                        "total": n,
                        "counts": counts,
                        "renamed": renamed,
                        "errors": errors,
                        "model_error": model_error,
                    },
                )
            )
        except Exception as exc:
            q.put(("done", {"ok": False, "error": str(exc), "trace": traceback.format_exc()}))

    def _poll_preprocess_queue(self):
        q = self._pre_q
        if q is None:
            return
        done = False
        try:
            while True:
                msg = q.get_nowait()
                kind = msg[0]
                if kind == "status":
                    self._set_pre_status(msg[1], "running")
                elif kind == "log":
                    self.log_line(msg[1], msg[2] if len(msg) > 2 else "info")
                elif kind == "done":
                    self._on_preprocess_done(msg[1])
                    done = True
                    break
        except queue.Empty:
            pass
        if not done and self.preprocessing:
            self.root.after(80, self._poll_preprocess_queue)

    def _on_preprocess_done(self, result: dict):
        self.preprocessing = False
        self._pre_thread = None
        self.btn_preprocess.configure(text="自动标注 + 重命名")
        self._set_form_enabled(True)
        self._set_action_buttons_idle()
        if not result.get("ok"):
            self._refresh_dataset(render_thumbs=True)
            err = str(result.get("error") or "未知错误")
            self.var_pre_badge.set("处理失败")
            self.lbl_pre_badge.configure(bg="#3b2630", fg="#ff9aa5")
            self._set_pre_status(f"预处理失败：{err}", "error")
            self.log_line(f"预处理失败：{err}", "err")
            self._set_footer("预处理失败", "error")
            messagebox.showerror("预处理失败", err, parent=self.root)
            return
        total = int(result.get("total") or 0)
        counts = result.get("counts") or {}
        renamed = int(result.get("renamed") or 0)
        errors = result.get("errors") or []
        self._refresh_dataset(render_thumbs=True)
        parts = []
        if counts.get("model"):
            parts.append(f"{counts['model']} 张 WD14 生成")
        if counts.get("existing"):
            parts.append(f"{counts['existing']} 张保留已有标注")
        if counts.get("fallback"):
            parts.append(f"{counts['fallback']} 张使用默认标注")
        detail = "，".join(parts) if parts else "已全部处理"
        if errors:
            self.var_pre_badge.set(f"部分失败 · {len(errors)} 张")
            self.lbl_pre_badge.configure(bg="#3b2630", fg="#ff9aa5")
            msg = f"预处理完成 {total} 张（{detail}），但有 {len(errors)} 张处理失败：{errors[0]}"
            kind = "error"
            footer_kind = "warn"
        elif counts.get("fallback"):
            self.var_pre_badge.set(f"已标注 {total} 张 · {counts['fallback']} 张默认")
            self.lbl_pre_badge.configure(bg="#3b2f1f", fg="#ffc470")
            msg = (
                f"预处理完成：{total} 张图片已标注并重命名（{detail}）；"
                "部分图片自动标注失败，已写入默认标注，可在下方修改文件名或手动补充 .txt。"
            )
            kind = "warn"
            footer_kind = "warn"
        else:
            msg = f"预处理完成：{total} 张图片已标注并重命名（{detail}）"
            kind = "ok"
            footer_kind = "ok"
        self._set_pre_status(msg, kind)
        log_level = "ok" if kind == "ok" else ("warn" if kind == "warn" else "err")
        self.log_line(f"预处理完成：{total} 张，{detail}，重命名 {renamed} 张。", log_level)
        for err in errors[:3]:
            self.log_line(f"预处理问题：{err}", "warn")
        if result.get("model_error") and counts.get("fallback"):
            first = str(result["model_error"]).splitlines()[0]
            self.log_line(f"自动标注模型提示：{first}", "warn")
        self._set_footer(f"预处理完成：{total} 张图片（重命名 {renamed} 张）", footer_kind)
        self.update_plan()
        self._schedule_save()

    def _render_thumbnails(self):
        for w in self.thumb_host.winfo_children():
            w.destroy()
        self._thumb_refs.clear()
        self.thumb_placeholder = None
        items = self.dataset_items
        if not items:
            lbl = tk.Label(
                self.thumb_host,
                text=self._thumb_placeholder_text,
                bg=INPUT_BG,
                fg=MUTED2,
                font=(FONT, 8),
            )
            lbl.pack(expand=True)
            self.thumb_placeholder = lbl
            self._register_drop(lbl)
            return
        show = items[:5]
        for it in show:
            ph = None
            try:
                im = open_rgb(it["path"])
                im.thumbnail((58, 58), Image.Resampling.LANCZOS)
                tile = Image.new("RGB", (60, 60), (16, 20, 30))
                tile.paste(im, ((60 - im.width) // 2, (60 - im.height) // 2))
                ph = ImageTk.PhotoImage(tile)
            except Exception:
                ph = None
            if ph is not None:
                self._thumb_refs.append(ph)
                lbl = tk.Label(
                    self.thumb_host,
                    image=ph,
                    bg=INPUT_BG,
                    bd=0,
                    cursor="hand2",
                    highlightthickness=1,
                    highlightbackground=INPUT_BG,
                    highlightcolor=ACCENT,
                )
                lbl.pack(side="left", padx=(0, 4))
                self._bind_thumb_actions(lbl, it["path"])
                lbl.bind("<Enter>", lambda e, w=lbl: w.configure(highlightbackground=ACCENT))
                lbl.bind("<Leave>", lambda e, w=lbl: w.configure(highlightbackground=INPUT_BG))
                self._register_drop(lbl)
            else:
                box = tk.Frame(
                    self.thumb_host,
                    bg="#232b3c",
                    width=60,
                    height=60,
                    highlightthickness=1,
                    highlightbackground=INPUT_BG,
                )
                box.pack(side="left", padx=(0, 4))
                box.pack_propagate(False)
                self._bind_thumb_actions(box, it["path"])
                self._register_drop(box)
        if len(items) > len(show):
            more = tk.Label(
                self.thumb_host,
                text=f"+{len(items) - len(show)} 张",
                bg=INPUT_BG,
                fg=MUTED,
                font=(FONT, 9, "bold"),
                cursor="hand2",
            )
            more.pack(side="left", padx=(4, 0))
            more.bind("<Double-Button-1>", lambda e: self._open_dataset_folder())
            self._register_drop(more)

    def _open_dataset_folder(self):
        p = self.var_dataset.get().strip().strip('"')
        if p and os.path.isdir(p):
            try:
                os.startfile(p)
            except Exception as exc:
                messagebox.showinfo("提示", f"无法打开文件夹：{exc}", parent=self.root)
        else:
            messagebox.showinfo("提示", "pictures 文件夹还不存在，请先导入训练图片。", parent=self.root)

    def _dataset_bucket_counts(self, items: list[dict], res: int) -> dict[tuple[int, int], int]:
        cache = getattr(self, "_bucket_cache", None)
        if cache is None:
            cache = self._bucket_cache = {}
        counts: dict[tuple[int, int], int] = {}
        for it in items:
            p = str(it.get("path") or "")
            try:
                st = os.stat(p)
                sig = (int(st.st_size), int(st.st_mtime_ns), int(res))
            except OSError:
                sig = (0, 0, int(res))
            key = (p, sig)
            bucket = cache.get(key)
            if bucket is None:
                bucket = bucket_for_image(p, res)
                cache[key] = bucket
            counts[bucket] = counts.get(bucket, 0) + 1
        return counts

    def update_plan(self):
        if not hasattr(self, "lbl_plan_main"):
            return
        items = getattr(self, "dataset_items", [])
        res = parse_resolution(self.var_res.get()) or (1024 if self.arch == "sdxl" else 512)
        arch_label = "SDXL" if self.arch == "sdxl" else ("SD 1.5" if self.arch == "sd15" else "SDXL / SD 1.5")
        try:
            rank = int(float(str(self.var_rank.get()).strip()))
        except Exception:
            rank = 0
        try:
            epochs = max(1, int(float(str(self.var_epochs.get()).strip())))
        except Exception:
            epochs = 1
        try:
            batch = max(1, int(float(str(self.var_batch.get()).strip())))
        except Exception:
            batch = 1
        try:
            accum = max(1, int(float(str(self.var_accum.get()).strip())))
        except Exception:
            accum = 1
        n = len(items)
        if n <= 0:
            self.lbl_plan_main.configure(text="导入图片后自动计算步数")
            self.lbl_plan_sub.configure(text="底模 + 训练集 + 预处理 + 参数 → 专属 LoRA")
            return
        bucket_counts = self._dataset_bucket_counts(items, res)
        chunks_per_epoch = sum(math.ceil(c / batch) for c in bucket_counts.values())
        steps_per_epoch = math.ceil(chunks_per_epoch / accum)
        total = steps_per_epoch * epochs
        sec_per_step = 3.1 if self.arch != "sd15" else 0.7
        eta = total * sec_per_step
        self.lbl_plan_main.configure(text=f"预计 {total} 步 · 约 {fmt_cn_duration(eta)}")
        self.lbl_plan_sub.configure(
            text=f"{n} 张图片 · {epochs} 轮 · {arch_label} 分桶 {res} · Rank {rank or '-'} · 批 {batch}×{accum}"
        )

    # ------------------------------------------------------------------
    # 日志、曲线与统计
    # ------------------------------------------------------------------
    def _initial_log(self):
        self._clear_log(render=False)
        self.log_line("欢迎使用 Lora 训练器。", "ok")
        self.log_line("在左侧确认底模、训练集、预处理和参数，然后点击「开始训练」。", "muted")
        self.log_line("训练全程在本机完成，不会上传图片或模型；成品保存在 outputs 文件夹。", "muted")
        self.log_line("提示：导入的图片会复制到 pictures 文件夹，不改动原图；可在「3 预处理」中自动标注并重命名。", "muted")
        if getattr(self, "dnd_ready", False):
            self.log_line("提示：可把图片 / 文件夹拖进训练集选框导入；双击缩略图可打开原图。", "muted")

    def _clear_log(self, render=True):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        if render:
            self.log_line("已创建新的训练任务，正在启动工作进程…", "muted")

    def log_line(self, text: str, level: str = "info"):
        if level not in ("time", "info", "step", "ok", "warn", "err", "muted"):
            level = "info"
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"{ts}  ", "time")
        self.log_text.insert("end", f"{text}\n", level)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _clear_curve(self):
        self.loss_hist.clear()
        self.lbl_curve_info.configure(text="等待训练数据")
        self.draw_curve()

    def _set_pct_main(self, text: str):
        size = 22 if str(text).endswith("%") or str(text) in ("—", "00:00") else 16
        self.lbl_pct.configure(text=text, font=(FONT, size, "bold"))

    def _reset_stats(self):
        self._set_pct_main("—")
        self.lbl_pct_sub.configure(text="正在准备…")
        self.lbl_loss.configure(text="—")
        self.lbl_loss_sub.configure(text="等待第一步")
        self.lbl_eta.configure(text="--:--")
        self.lbl_eta_sub.configure(text="已用时 00:00")
        self.lbl_curve_info.configure(text="等待训练数据")

    def draw_curve(self):
        if not hasattr(self, "curve"):
            return
        c = self.curve
        w = c.winfo_width()
        h = c.winfo_height()
        c.delete("all")
        if w < 80 or h < 60:
            return
        pad_l, pad_r, pad_t, pad_b = 48, 16, 12, 22
        x0, x1 = pad_l, w - pad_r
        y0, y1 = pad_t, h - pad_b
        if not self.loss_hist:
            c.create_text(
                (x0 + x1) / 2,
                (y0 + y1) / 2,
                text="开始训练后，这里会实时绘制 Loss 曲线",
                fill="#69738b",
                font=(FONT, 10),
            )
            return
        vals = []
        for _s, raw, ema in self.loss_hist:
            vals.append(raw)
            vals.append(ema)
        lo = min(vals)
        hi = max(vals)
        if hi - lo < 1e-6:
            pad = max(0.02, abs(hi) * 0.15 + 0.01)
        else:
            pad = (hi - lo) * 0.14
        lo -= pad
        hi += pad
        if lo < 0 and min(vals) >= 0:
            lo = 0.0
        xmax = max(self.total_steps or 1, self.loss_hist[-1][0], 1)

        # 网格与坐标
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = y1 - (y1 - y0) * frac
            c.create_line(x0, yy, x1, yy, fill="#20283a", width=1)
            val = lo + (hi - lo) * frac
            c.create_text(x0 - 7, yy, text=f"{val:.3f}", anchor="e", fill="#67728b", font=(FONT, 8))
        for frac in (0.0, 0.5, 1.0):
            xx = x0 + (x1 - x0) * frac
            c.create_line(xx, y0, xx, y1, fill="#192131", width=1)
        c.create_text(x0, y1 + 12, text="0", anchor="w", fill="#67728b", font=(FONT, 8))
        c.create_text(x1, y1 + 12, text=f"{xmax} 步", anchor="e", fill="#67728b", font=(FONT, 8))

        def to_xy(step, val):
            px = x0 + (x1 - x0) * (step / xmax)
            py = y1 - (y1 - y0) * ((val - lo) / (hi - lo))
            return px, py

        raw_pts = [to_xy(s, raw) for s, raw, _e in self.loss_hist]
        ema_pts = [to_xy(s, ema) for s, _r, ema in self.loss_hist]
        if len(self.loss_hist) > 1:
            c.create_line(*[v for p in raw_pts for v in p], fill="#42527e", width=1, joinstyle="round")
            c.create_line(*[v for p in ema_pts for v in p], fill="#8f92ff", width=2, joinstyle="round")
        lx, ly = ema_pts[-1]
        c.create_oval(lx - 5, ly - 5, lx + 5, ly + 5, fill="#4b4d98", outline="")
        c.create_oval(lx - 2, ly - 2, lx + 2, ly + 2, fill="#d4d6ff", outline="")

    # ------------------------------------------------------------------
    # 底栏、横幅与按钮状态
    # ------------------------------------------------------------------
    def _set_footer(self, text: str, kind: str = "idle"):
        color = STATUS_COLORS.get(kind, MUTED)
        self._bottom_state = kind
        self.lbl_footer_dot.configure(fg=color)
        self.lbl_footer.configure(text=text, fg=color if kind in ("error", "ok", "warn") else MUTED)

    def _set_action_buttons_idle(self):
        self.btn_start.configure(state="normal", text="开始训练", bg=ACCENT)
        self.btn_continue.configure(state="normal", text="继续训练", bg=WARN)
        self.btn_pause.configure(state="disabled", text="暂停训练", bg="#222b42")
        self.btn_stop.configure(state="disabled", text="停止训练", bg="#3a2632")

    def _set_action_buttons_running(self):
        self.btn_start.configure(state="disabled", text="训练中…", bg="#343a52")
        self.btn_continue.configure(state="disabled", text="继续训练", bg="#4a3b24")
        self.btn_pause.configure(state="normal", text="暂停训练", bg="#222b42")
        self.btn_stop.configure(state="normal", text="停止训练", bg="#3a2632")

    def _set_form_enabled(self, enabled: bool):
        for widget, normal_state in self._form_widgets:
            try:
                widget.configure(state=normal_state if enabled else "disabled")
            except Exception:
                pass

    def _hide_banner(self):
        if self._banner is not None:
            try:
                self._banner.destroy()
            except Exception:
                pass
        self._banner = None
        self._banner_meta = {}

    def _show_banner(
        self,
        kind: str,
        title: str,
        desc: str,
        path: str = "",
        action_label: str = "打开所在文件夹",
        open_file: bool = False,
    ):
        self._hide_banner()
        palettes = {
            "success": ("#12291f", "#2a5d46", "#82efbd"),
            "warn": ("#2c2418", "#5c4728", "#ffc36d"),
            "error": ("#2e1a22", "#632f3d", "#ff8e9b"),
            "info": ("#182237", "#34466d", "#a9c7ff"),
        }
        bg, border, fg = palettes.get(kind, palettes["info"])
        box = tk.Frame(self.banner_slot, bg=bg, highlightbackground=border, highlightthickness=1)
        box.pack(fill="x", pady=(0, 10))
        self._banner = box
        self._banner_meta = {"path": path, "open_file": open_file}
        icon_map = {"success": "✓", "warn": "!", "error": "×", "info": "i"}
        tk.Label(box, text=icon_map.get(kind, "i"), bg=bg, fg=fg, font=(FONT, 13, "bold"), width=3).pack(
            side="left", padx=(8, 2), pady=8
        )
        text_box = tk.Frame(box, bg=bg)
        text_box.pack(side="left", fill="x", expand=True, pady=7)
        tk.Label(text_box, text=title, bg=bg, fg=fg, font=(FONT, 10, "bold"), anchor="w").pack(fill="x")
        tk.Label(
            text_box, text=desc, bg=bg, fg="#d3d9e8", font=(FONT, 8), anchor="w", justify="left", wraplength=650
        ).pack(fill="x", pady=(1, 0))
        right_box = tk.Frame(box, bg=bg)
        right_box.pack(side="right", padx=(8, 10), pady=7)
        if path:
            btn = self._make_btn(right_box, action_label, self._banner_action, kind="secondary", small=True)
            btn.pack(side="left")
        close = tk.Label(right_box, text="×", bg=bg, fg=MUTED, font=(FONT, 11), cursor="hand2", padx=6)
        close.pack(side="left", padx=(4, 0))
        close.bind("<Button-1>", lambda e: self._hide_banner())

    def _banner_action(self):
        meta = self._banner_meta or {}
        path = meta.get("path") or ""
        if not path:
            return
        try:
            p = Path(path)
            if meta.get("open_file") and p.exists():
                os.startfile(str(p))
            else:
                folder = p if p.is_dir() else p.parent
                os.startfile(str(folder))
        except Exception as exc:
            messagebox.showinfo("提示", f"无法打开：{exc}", parent=self.root)

    # ------------------------------------------------------------------
    # 滚动、打开目录、帮助
    # ------------------------------------------------------------------
    def _on_mousewheel(self, event):
        try:
            x, y = self.root.winfo_pointerxy()
            cx, cy = self.left_canvas.winfo_rootx(), self.left_canvas.winfo_rooty()
            cw, ch = self.left_canvas.winfo_width(), self.left_canvas.winfo_height()
            if cx <= x <= cx + cw and cy <= y <= cy + ch:
                delta = int(-event.delta / 120) if abs(event.delta) >= 120 else (-1 if event.delta > 0 else 1)
                self.left_canvas.yview_scroll(delta, "units")
        except Exception:
            pass

    def _open_output_root(self):
        try:
            self.out_root.mkdir(parents=True, exist_ok=True)
            os.startfile(str(self.out_root))
        except Exception as exc:
            messagebox.showinfo("提示", f"无法打开输出目录：{exc}", parent=self.root)

    def _open_run_dir(self):
        if self.run_dir and self.run_dir.is_dir():
            try:
                os.startfile(str(self.run_dir))
            except Exception as exc:
                messagebox.showinfo("提示", f"无法打开本次目录：{exc}", parent=self.root)

    def _open_help(self):
        candidates = [
            self.data_dir / "使用说明.txt",
            self.data_dir.parent / "使用说明.txt",
            self.res_dir / "使用说明.txt",
            app_root() / "使用说明.txt",
            Path(__file__).resolve().parent / "使用说明.txt",
            Path(__file__).resolve().parent.parent / "使用说明.txt",
        ]
        for c in candidates:
            if c.is_file():
                try:
                    os.startfile(str(c))
                    return
                except Exception:
                    break
        messagebox.showinfo(
            "使用说明",
            "0. 导入：导入 / 拖放 / 选择文件夹都会把图片复制到软件目录 pictures 下，不会改动原图；只有 pictures 里的副本会被预处理。\n"
            "1. 底模：点「文件」选择 SDXL 或 SD 1.5 的 .safetensors / .ckpt（也可点「目录」选 diffusers 文件夹）。\n"
            "2. 训练集：双击缩略图可打开图片，右键缩略图可删除图片（同名 .txt 一起删除）；在「3 预处理」里点「自动标注 + 重命名」，统一用内置 WD14 模型生成 .txt（不读取图片自带提示词），并重命名为 img_001…。\n"
            "3. 预处理列表：选中任意图片可手动修改文件名；下方提示词框可直接修改并保存；同名 .txt 会随图片一起改名。\n"
            "4. 类别词：使用下拉菜单，可选 Characters（人物）、scenery（场景）、art style（美术风格）、actions（动作）或置空；选中后只保留英文值。\n"
            "5. 参数：先保持默认（SDXL 1024 分桶 / Rank 8 / 学习率 1e-4 / 10 轮）即可开始；训练时按每张图原始宽高比自动选择分桶，不再统一裁成正方形。\n"
            "6. 完成后，成品在 outputs\\输出名_日期_时间\\ 里，可直接复制到猫娘生成器的 Loras 文件夹使用。\n\n"
            f"pictures 目录：{self.pictures_dir}\n输出目录：{self.out_root}",
            parent=self.root,
        )

    # ------------------------------------------------------------------
    # 设置读写
    # ------------------------------------------------------------------
    def _schedule_save(self):
        if not self._trace_on:
            return
        if self._save_job is not None:
            try:
                self.root.after_cancel(self._save_job)
            except Exception:
                pass
        self._save_job = self.root.after(350, self._save_settings_now)

    def _collect_settings(self) -> dict:
        st = dict(self.settings)
        st.update(
            {
                "model_path": self.var_model.get().strip(),
                "dataset_dir": str(self.pictures_dir),
                "trigger": self.var_trigger.get(),
                "class_word": self.var_class.get(),
                "output_name": self.var_name.get(),
                "resolution": parse_resolution(self.var_res.get()) or 1024,
                "rank": self.var_rank.get().strip(),
                "alpha": self.var_alpha.get().strip(),
                "lr": self.var_lr.get().strip(),
                "epochs": self.var_epochs.get().strip(),
                "batch_size": self.var_batch.get().strip(),
                "grad_accum": self.var_accum.get().strip(),
                "save_every": self.var_save.get().strip(),
                "seed": self.var_seed.get().strip(),
                "low_vram": bool(self.var_lowvram.get()),
                "flip": bool(self.var_flip.get()),
            }
        )
        return st

    def _save_settings_now(self):
        self._save_job = None
        try:
            self.settings = self._collect_settings()
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(self.settings_path, self.settings)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 校验并开始训练
    # ------------------------------------------------------------------
    def _build_config(self, resume_lora: str = "") -> dict:
        model_path = self.var_model.get().strip().strip('"')
        if not model_path or not os.path.exists(model_path):
            raise ValueError("请先选择底模文件（SDXL / SD 1.5 的 .safetensors、.ckpt 或 diffusers 文件夹）。")
        arch = self.arch
        if arch not in ("sdxl", "sd15"):
            try:
                arch = detect_arch(model_path)
            except Exception as exc:
                raise ValueError(f"底模无法识别：{exc}")

        dataset_dir = str(self.pictures_dir)
        if not os.path.isdir(dataset_dir):
            raise ValueError("pictures 文件夹不存在，请先在「2 训练集」中导入图片。")
        items = scan_dataset(dataset_dir, self.var_trigger.get(), self.var_class.get())
        if not items:
            raise ValueError("pictures 文件夹里没有找到图片（支持 png / jpg / jpeg / webp / bmp）。请先在「2 训练集」中导入图片。")
        self.dataset_items = items
        empty = sum(1 for x in items if not x["caption"])
        if empty and not normalize_caption(self.var_trigger.get()):
            raise ValueError(
                f"有 {empty} 张图片既没有同名 .txt 标注，也没有填写触发词。\n"
                "请填写触发词（如 yani），或为这些图片补上同名 .txt 标注。"
            )

        raw_name = self.var_name.get().strip()
        name = safe_filename(raw_name or "my_lora")
        if not raw_name:
            self.var_name.set(name)

        res = parse_resolution(self.var_res.get())
        if res is None:
            raise ValueError("分桶基准分辨率格式不正确，请在下拉框中选择。")
        if res < 256 or res > 1536 or res % 8 != 0:
            raise ValueError("分桶基准分辨率需要在 256～1536 之间且为 8 的倍数。")
        if arch == "sd15" and res > 1024:
            raise ValueError("SD 1.5 建议使用 512 或 768 分桶基准分辨率。")

        def get_int(label, raw, lo, hi):
            try:
                val = int(float(str(raw).strip()))
            except Exception:
                raise ValueError(f"「{label}」需要填整数。")
            if val < lo or val > hi:
                raise ValueError(f"「{label}」需要在 {lo}～{hi} 之间，当前为 {val}。")
            return val

        def get_float(label, raw, lo, hi):
            try:
                val = float(str(raw).strip())
            except Exception:
                raise ValueError(f"「{label}」需要填数字。")
            if not math.isfinite(val) or val < lo or val > hi:
                raise ValueError(f"「{label}」需要在 {lo:g}～{hi:g} 之间，当前为 {raw}。")
            return val

        rank = get_int("网络维度 Rank", self.var_rank.get(), 1, 128)
        alpha = get_float("Alpha", self.var_alpha.get(), 0.01, 256.0)
        lr = get_float("学习率", self.var_lr.get(), 1e-6, 5e-3)
        epochs = get_int("训练轮数", self.var_epochs.get(), 1, 500)
        batch = get_int("批大小", self.var_batch.get(), 1, 8)
        accum = get_int("梯度累积", self.var_accum.get(), 1, 32)
        save_every = get_int("保存间隔", self.var_save.get(), 0, 100)
        seed = get_int("随机种子", self.var_seed.get(), -1, 2000000000)
        if seed >= 0:
            seed = int(seed)

        resume_lora = str(resume_lora or "").strip().strip('"')
        if resume_lora:
            if not os.path.isfile(resume_lora):
                raise ValueError(f"找不到要继续训练的 LoRA 文件：\n{resume_lora}")
            try:
                rinfo = read_lora_info(resume_lora)
            except Exception as exc:
                raise ValueError(f"所选文件无法用于继续训练：{exc}")
            if rinfo.get("arch") and arch and rinfo["arch"] != arch:
                other = "SDXL" if rinfo["arch"] == "sdxl" else "SD 1.5"
                cur = "SDXL" if arch == "sdxl" else "SD 1.5"
                raise ValueError(f"所选 LoRA 是 {other} 架构，当前底模是 {cur} 架构，无法继续训练。")
            if int(rinfo["rank"]) != rank:
                raise ValueError(
                    f"所选 LoRA 的 Rank 为 {rinfo['rank']}，当前参数 Rank 为 {rank}。\n"
                    "请重新点击「继续训练」自动同步后再开始。"
                )
            if abs(float(rinfo["alpha"]) - alpha) > max(1e-4, abs(alpha) * 1e-4):
                raise ValueError(
                    f"所选 LoRA 的 Alpha 为 {float(rinfo['alpha']):g}，当前参数 Alpha 为 {alpha:g}。\n"
                    "请重新点击「继续训练」自动同步后再开始。"
                )

        # 磁盘空间检查
        try:
            self.out_root.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(str(self.out_root)).free
            if free < 300 * 1024 * 1024:
                raise ValueError(f"输出盘剩余空间不足（{free / 1e9:.2f} GB），至少需要约 300 MB。")
        except ValueError:
            raise
        except Exception:
            pass

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = self.out_root / f"{name}_{stamp}"
        n = 2
        while run_dir.exists():
            run_dir = self.out_root / f"{name}_{stamp}_{n}"
            n += 1

        cfg = {
            "model_path": model_path,
            "model_arch": arch,
            "dataset_dir": dataset_dir,
            "output_name": name,
            "trigger": normalize_caption(self.var_trigger.get()),
            "class_word": normalize_caption(self.var_class.get()),
            "resolution": res,
            "bucketing": True,
            "rank": rank,
            "alpha": alpha,
            "lr": lr,
            "epochs": epochs,
            "batch_size": batch,
            "grad_accum": accum,
            "save_every": save_every,
            "flip": bool(self.var_flip.get()),
            "seed": seed,
            "low_vram": bool(self.var_lowvram.get()),
            "run_dir": str(run_dir),
            "app_data": str(self.data_dir),
            "resume_lora": resume_lora,
        }
        return cfg

    def continue_training_from_file(self):
        if self.running or self.preprocessing:
            return
        if getattr(self, "_pre_caption_dirty", False):
            if not self._save_pre_caption(silent=False):
                return
        try:
            self.out_root.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        initial = str(self.out_root) if self.out_root.is_dir() else str(self.data_dir)
        path = filedialog.askopenfilename(
            parent=self.root,
            title="选择要继续训练的 LoRA（来自 outputs 文件夹）",
            initialdir=initial,
            filetypes=[("LoRA 模型 (*.safetensors)", "*.safetensors"), ("所有文件", "*.*")],
        )
        if not path:
            return
        try:
            info = read_lora_info(path)
        except Exception as exc:
            messagebox.showwarning(
                "无法继续训练",
                f"所选文件不是可继续训练的 LoRA：\n{path}\n\n{exc}",
                parent=self.root,
            )
            return
        arch = self.arch
        if arch not in ("sdxl", "sd15"):
            mp = self.var_model.get().strip().strip('"')
            if mp and os.path.exists(mp):
                try:
                    arch = detect_arch(mp)
                except Exception:
                    arch = ""
        if info.get("arch") and arch and info["arch"] != arch:
            other = "SDXL" if info["arch"] == "sdxl" else "SD 1.5"
            cur = "SDXL" if arch == "sdxl" else "SD 1.5"
            messagebox.showwarning(
                "架构不匹配",
                f"所选 LoRA 是 {other} 架构，当前底模是 {cur} 架构，无法在其基础上继续训练。\n"
                "请先在左侧「1 底模与触发词」选择对应的底模。",
                parent=self.root,
            )
            return
        # 继续训练必须沿用原有 LoRA 的 Rank 和 Alpha，自动同步界面参数
        new_rank = str(int(info["rank"]))
        new_alpha = f"{float(info['alpha']):g}"
        if str(self.var_rank.get()).strip() != new_rank or str(self.var_alpha.get()).strip() != new_alpha:
            self._last_rank = new_rank
            self.var_rank.set(new_rank)
            self.var_alpha.set(new_alpha)
            self._last_rank = new_rank
        self.root.update_idletasks()
        self.start_training(resume_lora=path)

    def start_training(self, resume_lora: str = ""):
        if self.running or self.preprocessing:
            return
        if getattr(self, "_pre_caption_dirty", False):
            if not self._save_pre_caption(silent=False):
                return
        try:
            cfg = self._build_config(resume_lora=resume_lora)
        except ValueError as exc:
            messagebox.showwarning("还不能开始训练", str(exc), parent=self.root)
            return
        except Exception as exc:
            messagebox.showerror("参数检查失败", f"{exc}", parent=self.root)
            return

        run_dir = Path(cfg["run_dir"])
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            write_json_atomic(run_dir / "config.json", cfg)
            write_json_atomic(run_dir / "control.json", {"pause": False, "stop": False})
        except Exception as exc:
            messagebox.showerror("无法创建输出目录", f"{run_dir}\n{exc}", parent=self.root)
            return

        self._save_settings_now()
        self._hide_banner()
        self._clear_log(render=False)
        self._clear_curve()
        self._terminal_event = False
        self._forced_stop = False
        self._terminal_kind = ""
        self.running = True
        self.paused = False
        self.total_steps = 0
        self.step = 0
        self.period_start_step = 0
        self.plan = {}
        self.run_dir = run_dir
        self._worker_cfg = cfg
        self.last_artifact = ""
        self.error_log = None
        self.evt_pos = 0
        self.evt_buf = b""
        self._start_time = time.time()
        self._last_progress_time = self._start_time
        if self._force_stop_job is not None:
            try:
                self.root.after_cancel(self._force_stop_job)
            except Exception:
                pass
            self._force_stop_job = None

        self._reset_stats()
        self.btn_open_run.configure(state="normal")
        self._set_form_enabled(False)
        self._set_action_buttons_running()
        self._set_footer("正在启动训练进程…", "running")
        if cfg.get("resume_lora"):
            self.log_line(f"继续训练：基于已有 LoRA {Path(cfg['resume_lora']).name}  ·  输出目录 {run_dir}", "info")
        else:
            self.log_line(f"新任务：{cfg['output_name']}  ·  输出目录 {run_dir}", "info")
        self._save_settings_now()

        if not self._spawn_worker(run_dir):
            self.running = False
            self._terminal_event = True
            self._set_form_enabled(True)
            self._set_action_buttons_idle()
            self._set_footer("无法启动训练进程", "error")
            self._show_banner("error", "无法启动训练进程", "请查看训练日志或重新打开程序后再试。")
            return
        self.root.after(120, self._poll_events)

    def _spawn_worker(self, run_dir: Path) -> bool:
        cfg_path = run_dir / "config.json"
        if getattr(sys, "frozen", False):
            cmd = [sys.executable, "--worker", str(cfg_path)]
        else:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", str(cfg_path)]
        env = os.environ.copy()
        env.update(
            {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "DIFFUSERS_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "TQDM_DISABLE": "1",
                "PYTHONIOENCODING": "utf-8",
                "PYTHONUTF8": "1",
            }
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(self.data_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            return True
        except Exception as exc:
            self.log_line(f"启动工作进程失败：{exc}", "err")
            return False

    # ------------------------------------------------------------------
    # 子进程事件
    # ------------------------------------------------------------------
    def _read_new_events(self) -> list[dict]:
        if not self.run_dir:
            return []
        evfile = self.run_dir / "events.jsonl"
        if not evfile.is_file():
            return []
        try:
            with open(evfile, "rb") as f:
                f.seek(self.evt_pos)
                chunk = f.read()
                self.evt_pos += len(chunk)
        except OSError:
            return []
        if not chunk:
            return []
        self.evt_buf += chunk
        parts = self.evt_buf.split(b"\n")
        self.evt_buf = parts.pop()
        out = []
        for raw in parts:
            raw = raw.strip()
            if not raw:
                continue
            try:
                out.append(json.loads(raw.decode("utf-8", errors="replace")))
            except Exception:
                continue
        return out

    def _poll_events(self):
        for ev in self._read_new_events():
            self._handle_event(ev)
        if self.proc is not None:
            rc = self.proc.poll()
            if rc is None:
                self.root.after(120, self._poll_events)
                return
            for ev in self._read_new_events():
                self._handle_event(ev)
            if self.evt_buf.strip():
                try:
                    self._handle_event(json.loads(self.evt_buf.decode("utf-8", errors="replace")))
                except Exception:
                    pass
                self.evt_buf = b""
            self.proc = None
            if not self._terminal_event and self.running:
                self._handle_unexpected_exit(rc)
            return
        if self.running and not self._terminal_event:
            self._handle_unexpected_exit(-1)

    def _handle_event(self, ev: dict):
        typ = ev.get("type")
        if typ == "log":
            self.log_line(str(ev.get("text") or ""), str(ev.get("level") or "info"))
            return
        if typ == "status":
            stage = str(ev.get("stage") or "")
            text = str(ev.get("text") or "")
            if stage == "paused":
                self._set_footer("训练已暂停", "warn")
                self.lbl_pct_sub.configure(text="训练已暂停 · 点击「恢复训练」恢复")
                self.btn_pause.configure(text="恢复训练")
            elif stage in ("preparing", "preprocess", "loading", "running", "saving"):
                color = "running"
                self._set_footer(text or "正在训练", color)
                if stage in ("preparing", "preprocess", "loading") and not self.plan:
                    self._set_pct_main("准备中" if stage == "preparing" else ("预处理" if stage == "preprocess" else "加载模型"))
                    self.lbl_pct_sub.configure(text=text or "正在准备…")
                elif stage == "running":
                    self.lbl_pct_sub.configure(text=self.lbl_pct_sub.cget("text").replace("训练已暂停 · 点击「恢复训练」恢复", "正在训练…"))
            elif stage == "done":
                self._set_footer("训练完成", "ok")
            elif stage == "stopped":
                self._set_footer("训练已停止", "warn")
            elif stage == "error":
                self._set_footer("训练出错", "error")
            return
        if typ == "prep":
            done = int(ev.get("done") or 0)
            total = int(ev.get("total") or 0)
            text = str(ev.get("text") or "正在预处理图片")
            self._set_pct_main("预处理")
            self.lbl_pct_sub.configure(text=f"{done} / {total} · {text}" if total else text)
            return
        if typ == "plan":
            self.plan = ev
            self.total_steps = int(ev.get("total_steps") or 0)
            self.step = 0
            self.loss_hist.clear()
            self._set_pct_main("0%")
            self.lbl_pct_sub.configure(
                text=f"第 0 / {self.total_steps} 步 · {ev.get('arch_label', '')} 分桶 {ev.get('resolution', '')}"
            )
            self.lbl_eta.configure(text="--:--")
            self.lbl_eta_sub.configure(text="等待第一步…")
            self.draw_curve()
            return
        if typ == "progress":
            self.step = int(ev.get("step") or 0)
            total = int(ev.get("total_steps") or self.total_steps or 0)
            self.total_steps = total
            loss = float(ev.get("loss") or 0.0)
            ema = float(ev.get("loss_ema") or loss)
            avg = float(ev.get("avg_loss") or loss)
            elapsed = float(ev.get("elapsed") or 0.0)
            eta = float(ev.get("eta") or 0.0)
            sec = float(ev.get("sec_per_step") or 0.0)
            epoch = int(ev.get("epoch") or 0)
            epochs = int(ev.get("epochs") or 0)
            pct = (self.step / total * 100.0) if total else 0.0
            self._set_pct_main(f"{pct:.0f}%")
            self.lbl_pct_sub.configure(text=f"第 {self.step} / {total} 步 · 第 {epoch}/{epochs} 轮")
            self.lbl_loss.configure(text=f"{loss:.4f}")
            self.lbl_loss_sub.configure(text=f"平滑 {ema:.4f} · 均值 {avg:.4f}")
            self.lbl_eta.configure(text=fmt_hms(eta))
            self.lbl_eta_sub.configure(text=f"已用时 {fmt_hms(elapsed)} · {sec:.2f} 秒/步")
            self.loss_hist.append((self.step, loss, ema))
            if len(self.loss_hist) > 6000:
                self.loss_hist = self.loss_hist[-6000:]
            self.lbl_curve_info.configure(text=f"当前 {loss:.4f}  ·  平滑 {ema:.4f}")
            self.draw_curve()
            self._last_progress_time = time.time()
            self._set_footer(f"正在训练 · 第 {self.step}/{total} 步 · 第 {epoch}/{epochs} 轮", "running")
            self.root.title(f"{APP_NAME} — 训练中 {pct:.0f}%")
            return
        if typ == "artifact":
            kind = str(ev.get("kind") or "")
            path = str(ev.get("path") or "")
            if kind == "final" and path:
                self.last_artifact = path
            return
        if typ == "done":
            self._on_done(ev)
            return
        if typ == "stopped":
            self._on_stopped(ev)
            return
        if typ == "error":
            self._on_error(ev)
            return

    def _finish_run_ui(self):
        self.running = False
        self.paused = False
        self._terminal_event = True
        self._set_form_enabled(True)
        self._set_action_buttons_idle()
        self.root.title(APP_NAME)
        self._save_settings_now()

    def _on_done(self, ev: dict):
        if self._terminal_event:
            return
        self._terminal_kind = "done"
        path = str(ev.get("artifact") or self.last_artifact or "")
        self.last_artifact = path
        elapsed = float(ev.get("elapsed") or 0.0)
        total = int(ev.get("total_steps") or self.total_steps or 0)
        size = int(ev.get("size") or (os.path.getsize(path) if path and os.path.isfile(path) else 0))
        self._set_pct_main("100%")
        self.lbl_pct_sub.configure(text=f"共 {total} 步 · 全部完成")
        self.lbl_eta.configure(text="00:00")
        self.lbl_eta_sub.configure(text=f"总用时 {fmt_hms(elapsed)}")
        self.draw_curve()
        self.log_line(f"训练完成，LoRA 已保存：{path}", "ok")
        fname = os.path.basename(path) if path else ""
        self._show_banner(
            "success",
            "训练完成",
            f"{fname}  ·  {fmt_size(size)}  ·  {total} 步  ·  用时 {fmt_hms(elapsed)}\n"
            "可直接复制到猫娘生成器的 Loras 文件夹，或放入 ComfyUI / WebUI 的 models\\loras 目录使用。",
            path=path,
            action_label="打开所在文件夹",
        )
        self._set_footer("训练完成 · 成品已保存", "ok")
        self.settings["last_run_dir"] = str(self.run_dir or "")
        self.settings["last_artifact"] = path
        self._finish_run_ui()

    def _on_stopped(self, ev: dict):
        if self._terminal_event:
            return
        self._terminal_kind = "stopped"
        path = str(ev.get("artifact") or "")
        self._show_banner(
            "warn",
            "训练已停止",
            (
                f"已保存中断前的 LoRA：{os.path.basename(path)}\n可在 outputs 的本次目录中找到，继续用于测试或再训练。"
                if path
                else "本次训练在完成第一个训练步之前停止，没有生成 LoRA 文件。"
            ),
            path=path,
            action_label="打开所在文件夹",
        )
        self._set_footer("训练已停止", "warn")
        self._finish_run_ui()

    def _on_error(self, ev: dict):
        if self._terminal_event:
            return
        self._terminal_kind = "error"
        msg = str(ev.get("text") or "未知错误")
        detail = str(ev.get("detail") or "")
        log_path = str(self.run_dir / "error.log") if self.run_dir else ""
        if detail:
            lines = [ln for ln in detail.strip().splitlines() if ln.strip()]
            for ln in lines[-4:]:
                self.log_line("  " + ln[:240], "muted")
        self._show_banner(
            "error",
            "训练失败",
            msg + "\n可查看错误日志了解详情；如果提示显存不足，请把批大小设为 1、开启低显存模式或降低分辨率。",
            path=log_path,
            action_label="查看错误日志",
            open_file=True,
        )
        self._set_footer(f"训练失败：{msg[:80]}", "error")
        self._finish_run_ui()

    def _handle_unexpected_exit(self, rc: int):
        if self._terminal_event:
            return
        if self._forced_stop:
            self._terminal_kind = "stopped"
            self._show_banner("warn", "训练已停止", "工作进程已结束。若之前已保存阶段 LoRA，可在 outputs 的本次目录中查看。")
            self._set_footer("训练已停止", "warn")
            self._finish_run_ui()
            return
        self._terminal_kind = "error"
        detail = ""
        log_path = ""
        candidates = ["boot_error.log", "error.log", "worker_console.log"]
        if self.run_dir:
            for name in candidates:
                p = self.run_dir / name
                if p.is_file() and p.stat().st_size > 0:
                    try:
                        txt = p.read_text(encoding="utf-8", errors="replace").strip()
                    except Exception:
                        txt = ""
                    if txt:
                        detail = txt[-900:]
                        log_path = str(p)
                        if name != "worker_console.log":
                            break
        self.log_line(f"训练进程意外退出（退出码 {rc}）。", "err")
        if detail:
            for ln in [x for x in detail.splitlines() if x.strip()][-5:]:
                self.log_line("  " + ln[:240], "muted")
        self._show_banner(
            "error",
            "训练进程意外退出",
            f"退出码 {rc}。可能是显存不足或显卡驱动异常；请降低分辨率/批大小后重试。\n"
            "运行日志已保留在本次任务的输出目录中。",
            path=log_path,
            action_label="查看运行日志",
            open_file=True,
        )
        self._set_footer(f"训练进程意外退出（退出码 {rc}）", "error")
        self._finish_run_ui()

    # ------------------------------------------------------------------
    # 暂停 / 停止 / 退出
    # ------------------------------------------------------------------
    def _write_control(self, **updates):
        if not self.run_dir:
            return
        p = self.run_dir / "control.json"
        cur = read_json(p, {})
        if not isinstance(cur, dict):
            cur = {}
        cur.update(updates)
        write_json_atomic(p, cur)

    def _toggle_pause(self):
        if not self.running or self._terminal_event:
            return
        self.paused = not self.paused
        try:
            self._write_control(pause=self.paused, stop=False)
        except Exception as exc:
            self.paused = not self.paused
            messagebox.showinfo("提示", f"无法写入控制信号：{exc}", parent=self.root)
            return
        if self.paused:
            self.btn_pause.configure(text="恢复训练")
            self._set_footer("正在暂停…", "warn")
            self.log_line("已请求暂停，将在当前步骤结束后暂停。", "warn")
        else:
            self.btn_pause.configure(text="暂停训练")
            self._set_footer("正在恢复训练…", "running")
            self.log_line("已请求恢复训练。", "info")

    def _stop_training(self):
        if not self.running or self._terminal_event:
            return
        if not messagebox.askyesno(
            "停止训练",
            "确定要停止当前训练吗？\n已经训练过的步数会保存为「中断版」LoRA。",
            parent=self.root,
        ):
            return
        # 弹窗期间训练可能已经自然完成，此时不要再覆盖界面状态
        if not self.running or self._terminal_event:
            return
        self.paused = False
        try:
            self._write_control(pause=False, stop=True)
        except Exception as exc:
            messagebox.showinfo("提示", f"无法写入控制信号：{exc}", parent=self.root)
            return
        self.btn_pause.configure(state="disabled", text="暂停训练")
        self.btn_stop.configure(state="disabled", text="正在停止…")
        self._set_footer("正在停止训练并保存…", "warn")
        self.log_line("已请求停止，正在保存当前进度…", "warn")
        self._forced_stop = False
        self._force_stop_job = self.root.after(15000, self._force_stop_worker)

    def _force_stop_worker(self):
        self._force_stop_job = None
        if self.proc is not None and self.proc.poll() is None and self.running:
            self._forced_stop = True
            self.log_line("等待超时，正在结束工作进程…", "warn")
            try:
                self._write_control(pause=False, stop=True)
            except Exception:
                pass
            try:
                self.proc.terminate()
            except Exception:
                pass
            self.root.after(1200, self._force_kill_worker)

    def _force_kill_worker(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.kill()
            except Exception:
                pass

    def _on_close(self):
        alive = self.proc is not None and self.proc.poll() is None
        if alive:
            if not messagebox.askyesno(
                "退出程序",
                "训练仍在进行，关闭窗口会中止本次训练。\n确定要退出吗？",
                parent=self.root,
            ):
                return
            self._forced_stop = True
            try:
                self._write_control(pause=False, stop=True)
            except Exception:
                pass
            try:
                self.proc.terminate()
                self.proc.wait(timeout=1.5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        if not alive and getattr(self, "_pre_caption_dirty", False):
            try:
                self._save_pre_caption(silent=True)
            except Exception:
                pass
        self._save_settings_now()
        try:
            self.root.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def _run_worker_entry(cfg_path: str) -> int:
    """子进程入口：在做任何界面操作之前把标准输出重定向到任务目录，再导入训练引擎。"""
    run_dir = None
    try:
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        run_dir = Path(cfg.get("run_dir") or Path(cfg_path).parent)
    except Exception:
        run_dir = Path(cfg_path).parent
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        boot_log = open(run_dir / "worker_boot.log", "w", encoding="utf-8", buffering=1, errors="replace")
        sys.stdout = boot_log
        sys.stderr = boot_log
    except Exception:
        pass
    try:
        from trainer import worker_main

        return int(worker_main(cfg_path) or 0)
    except BaseException:
        tb = traceback.format_exc()
        try:
            (run_dir / "boot_error.log").write_text(tb, encoding="utf-8")
        except Exception:
            pass
        return 1


def main():
    if "--worker" in sys.argv:
        idx = sys.argv.index("--worker")
        if idx + 1 < len(sys.argv):
            sys.exit(_run_worker_entry(sys.argv[idx + 1]))
        sys.exit(2)
    # 单实例：从主程序按钮重复点击时，不重复打开多个训练器窗口
    _ui_mutex = None
    if os.name == "nt":
        try:
            _ui_mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\NekoLoraTrainerUI")
            if _ui_mutex and ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
                messagebox.showinfo(APP_NAME, "Lora 训练器已经打开了。")
                return
        except Exception:
            _ui_mutex = None
    if os.name == "nt":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass
    root = tk.Tk()
    app = LoraTrainerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()