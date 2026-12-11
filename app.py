# -*- coding: utf-8 -*-
"""
猫娘生成器 v1.4  —— HolyMix / Illustrious / SDXL 本地推理客户端

单文件 Tkinter 客户端：无联网、无 ComfyUI、无 Python 环境依赖。
运行设备自动检测：NVIDIA(CUDA) / AMD·Intel(DirectML) / CPU，可在界面右上角手动切换。

v1.4 起 LoRA 模块改为「Loras 仓库」模式：
  · 添加时把文件复制（必要时修补）到软件目录下的 Loras 文件夹，源文件不动；
  · 列表只扫描 Loras 文件夹里的文件，每条带勾选框控制是否启用。
"""

import os
import sys
import json
import time
import queue
import shutil
import struct
import threading
import traceback
import datetime
import ctypes

APP_NAME = "猫娘生成器"
APP_AUTHOR = "首席门徒林恩"
APP_VER = "1.10"



def app_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


BASE_DIR = app_dir()
_RES_BASE = getattr(sys, "_MEIPASS", BASE_DIR)
RES_DIR = os.path.join(_RES_BASE, "resources")
if not os.path.isdir(RES_DIR):
    RES_DIR = os.path.join(BASE_DIR, "resources")
CFG_DIR = os.path.join(RES_DIR, "sdxl_config")


def _writable(p: str) -> bool:
    try:
        os.makedirs(p, exist_ok=True)
        f = os.path.join(p, ".wtest")
        with open(f, "w", encoding="utf-8") as fh:
            fh.write("x")
        os.remove(f)
        return True
    except Exception:
        return False


DATA_DIR = BASE_DIR if _writable(BASE_DIR) else os.path.join(
    os.environ.get("LOCALAPPDATA", BASE_DIR), APP_NAME)
os.makedirs(DATA_DIR, exist_ok=True)
SETTINGS_PATH = os.path.join(DATA_DIR, "settings.json")
OUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUT_DIR, exist_ok=True)
LORA_DIR = os.path.join(DATA_DIR, "Loras")
try:
    os.makedirs(LORA_DIR, exist_ok=True)
except Exception:
    LORA_DIR = os.path.join(BASE_DIR, "Loras")
    os.makedirs(LORA_DIR, exist_ok=True)

DEFAULT_MODEL = r"D:\Comfy-Desktop\ComfyUI-Installs\ComfyUI\ComfyUI\models\checkpoints\HolyMix_00002_.safetensors"

DEFAULT_POS = ("1girl, solo, cat ears, cat tail, masterpiece, best quality, "
               "amazing quality, very aesthetic, absurdres, looking at viewer, "
               "detailed eyes, soft lighting")
DEFAULT_NEG = ("lowres, bad anatomy, bad hands, text, error, missing finger, extra digits, "
               "fewer digits, cropped, worst quality, low quality, low score, bad score, "
               "average score, signature, watermark, username, blurry")
QUALITY = "masterpiece, best quality, very aesthetic, absurdres"

SAMPLERS = ["Euler a", "Euler", "DPM++ 2M", "DPM++ 2M Karras",
            "DPM++ SDE Karras", "UniPC", "DDIM"]

RES_PRESETS = [
    ("832 x 1216  竖版 2:3", 832, 1216),
    ("1216 x 832  横版 3:2", 1216, 832),
    ("1024 x 1024 方形", 1024, 1024),
    ("768 x 1344  竖版 9:16", 768, 1344),
    ("1344 x 768  横版 16:9", 1344, 768),
]

BG = "#12141a"
PANEL = "#1a1d26"
PANEL2 = "#21252f"
LINE = "#2a2f3d"
ACCENT = "#6c8cff"
ACCENT_HOVER = "#8aa2ff"
FG = "#e6e8ef"
MUTED = "#8b91a3"
OKC = "#4ec98a"
ERRC = "#ff6b7a"
INPUT_BG = "#0c0e13"
DISABLED = "#3c4870"

FONT = "Microsoft YaHei UI"


# --------------------------------------------------------------------------
# 设置
# --------------------------------------------------------------------------
def load_settings():
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(d):
    try:
        cur = load_settings()
        cur.update(d)
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(cur, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def find_model():
    try:
        p = load_settings().get("model_path", "")
        if p and os.path.isfile(p):
            return p
    except Exception:
        pass
    mdir = os.path.join(BASE_DIR, "models")
    if os.path.isdir(mdir):
        for n in sorted(os.listdir(mdir)):
            if n.lower().endswith((".safetensors", ".ckpt")):
                return os.path.join(mdir, n)
    if os.path.isfile(DEFAULT_MODEL):
        return DEFAULT_MODEL
    return ""


# --------------------------------------------------------------------------
# LoRA 仓库（Loras 文件夹）：复制 / 修补 / 扫描
# --------------------------------------------------------------------------
LORA_EXT = (".safetensors", ".ckpt", ".pt")

# SDXL 的 UNet 里不存在、或命名与 diffusers 对不上、会导致加载直接报错的层
LORA_BAD_PATTERNS = ("label_emb", "lora_unet_time_embed_", "lora_unet_out_")
LORA_BAD_PREFIX = ("lora_unet_input_blocks_0_0.",)


def lora_is_file(name):
    return str(name).lower().endswith(LORA_EXT)


def _st_header(path):
    """只读 safetensors 头，不加载权重、不吃显存"""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError("文件太短")
        n = struct.unpack("<Q", raw)[0]
        if n <= 0 or n > 200 * 1024 * 1024:
            raise ValueError("头部长度异常")
        head = json.loads(f.read(n).decode("utf-8"))
    return head, 8 + n


def lora_analyze(path):
    """返回 (要剔除的键列表, 家族标签)。不是 safetensors 就返回空列表。"""
    try:
        head, _ = _st_header(path)
    except Exception:
        return [], "UNKNOWN"
    keys = [k for k in head.keys() if k != "__metadata__"]
    has_te2 = any("text_encoder_2" in k or "lora_te2" in k for k in keys)
    kind = "SDXL" if has_te2 else ("SD15" if any("label_emb" in k for k in keys) else "OTHER")
    bad = [k for k in keys
           if any(p in k for p in LORA_BAD_PATTERNS) or k.startswith(LORA_BAD_PREFIX)]
    return bad, kind


def lora_rewrite(src, dst, drop):
    """把 src 中除 drop 之外的张量写到 dst（重算偏移，按块流式复制）"""
    head, data_start = _st_header(src)
    drop = set(drop)
    keys = [k for k in head.keys() if k != "__metadata__"]
    keep = [k for k in keys if k not in drop]
    keep.sort(key=lambda k: head[k]["data_offsets"][0])

    new_head = {}
    if "__metadata__" in head:
        new_head["__metadata__"] = head["__metadata__"]
    off = 0
    for k in keep:
        info = head[k]
        b, e = info["data_offsets"]
        size = e - b
        new_head[k] = {"dtype": info["dtype"], "shape": info["shape"],
                       "data_offsets": [off, off + size]}
        off += size

    jb = json.dumps(new_head, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    jb += b" " * ((8 - (len(jb) % 8)) % 8)

    tmp = dst + ".part"
    with open(src, "rb") as fsrc, open(tmp, "wb") as fdst:
        fdst.write(struct.pack("<Q", len(jb)))
        fdst.write(jb)
        for k in keep:
            b, e = head[k]["data_offsets"]
            fsrc.seek(data_start + b)
            left = e - b
            while left > 0:
                chunk = fsrc.read(min(8 * 1024 * 1024, left))
                if not chunk:
                    raise IOError("文件被截断")
                fdst.write(chunk)
                left -= len(chunk)
    os.replace(tmp, dst)


def lora_clean_in_place(path):
    """Loras 里的副本若还带着坏层，就地修补；返回剔掉的张量数"""
    bad, _ = lora_analyze(path)
    if not bad:
        return 0
    lora_rewrite(path, path, bad)
    return len(bad)


def lora_import(src, dest_dir=None):
    """把用户选的 LoRA 复制（必要时修补）进 Loras 仓库，源文件一动不动。
    返回 (仓库里的路径, 剔掉的张量数)"""
    dest_dir = dest_dir or LORA_DIR
    os.makedirs(dest_dir, exist_ok=True)
    name = os.path.basename(src)
    if not lora_is_file(name):
        name = os.path.splitext(name)[0] + ".safetensors"
    bad, _ = lora_analyze(src)
    dst = os.path.join(dest_dir, name)

    if os.path.exists(dst):
        reuse = False
        if not bad:
            try:
                reuse = os.path.getsize(dst) == os.path.getsize(src)
            except Exception:
                reuse = False
        else:
            # 仓库里那份已经是修补过的同一份，就直接覆盖
            reuse = not lora_analyze(dst)[0]
        if not reuse:
            stem, ext = os.path.splitext(name)
            i = 2
            while os.path.exists(os.path.join(dest_dir, "%s (%d)%s" % (stem, i, ext))):
                i += 1
            dst = os.path.join(dest_dir, "%s (%d)%s" % (stem, i, ext))

    if bad:
        lora_rewrite(src, dst, bad)
        return dst, len(bad)
    shutil.copy2(src, dst)
    return dst, 0


def lora_list_files():
    try:
        names = [n for n in os.listdir(LORA_DIR)
                 if lora_is_file(n) and os.path.isfile(os.path.join(LORA_DIR, n))]
    except Exception:
        names = []
    return sorted(names, key=lambda s: s.lower())


# --------------------------------------------------------------------------
# 设备探测
# --------------------------------------------------------------------------
def probe_devices():
    """返回 dict：cuda / dml 是否可用，设备名，显存(GB)"""
    info = {"cuda": False, "dml": False, "name": "CPU", "vram": 0.0,
            "torch": "", "api": ""}
    try:
        import torch
        info["torch"] = torch.__version__.split("+")[0]
    except Exception:
        return info
    try:
        if torch.cuda.is_available():
            info["cuda"] = True
            info["name"] = torch.cuda.get_device_name(0)
            info["vram"] = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            info["api"] = "CUDA " + str(torch.version.cuda)
            return info
    except Exception:
        pass
    try:
        import torch_directml
        info["name"] = torch_directml.device_name(0)
        info["dml"] = True
        info["api"] = "DirectML"
    except Exception:
        pass
    return info


# --------------------------------------------------------------------------
# 推理引擎
# --------------------------------------------------------------------------
class Engine:
    def __init__(self):
        self.pipe = None
        self.ckpt_path = ""
        self.device_used = ""
        self.lora_key = None
        self.lock = threading.Lock()
        s = load_settings()
        pref = str(s.get("device", "auto") or "auto").strip().lower()
        self.device_pref = pref if pref in ("auto", "gpu", "cpu") else "auto"

    # ---- 选择设备 -------------------------------------------------------
    def _resolve_mode(self):
        try:
            import torch
            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            cuda_ok = False
        dml_ok = False
        try:
            import torch_directml
            dml_ok = True
        except Exception:
            pass

        if self.device_pref == "cpu":
            return "cpu"
        if cuda_ok:
            return "cuda"
        if dml_ok:
            return "dml"
        return "cpu"

    # ---- 加载 -----------------------------------------------------------
    def load(self, ckpt_path, log):
        import torch
        from diffusers import StableDiffusionXLPipeline

        mode = self._resolve_mode()
        if (self.pipe is not None and self.ckpt_path == ckpt_path
                and self.device_used == mode):
            return mode
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError("模型文件不存在：" + ckpt_path)

        log("释放旧模型…")
        self.pipe = None
        self.ckpt_path = ""
        self.device_used = ""
        self.lora_key = None
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

        if self.device_pref == "gpu" and mode == "cpu":
            log("未检测到可用的 GPU，已回退到 CPU 模式。")
        if self.device_pref == "cpu" and (torch.cuda.is_available() or self._has_dml()):
            log("已按设置强制使用 CPU 模式。")

        want = ""
        try:
            want = str(os.environ.get("HOLYMIX_CPU_DTYPE", "") or "").strip().lower()
        except Exception:
            want = ""
        if not want:
            want = str(load_settings().get("cpu_dtype", "") or "").strip().lower()

        if mode in ("cuda", "dml"):
            dtype = torch.float16
        elif want in ("bfloat16", "bf16"):
            dtype = torch.bfloat16
        elif want in ("float16", "fp16", "half", "16"):
            dtype = torch.float16
        else:
            dtype = torch.float32

        if mode == "cuda":
            log("正在加载检查点（NVIDIA / fp16）…")
        elif mode == "dml":
            log("正在加载检查点（DirectML / fp16，首次较慢）…")
        else:
            log("正在加载检查点（CPU 模式，首次较慢）…")

        t = time.time()
        kw = dict(torch_dtype=dtype, local_files_only=True)
        if os.path.isdir(CFG_DIR):
            kw["config"] = CFG_DIR
        pipe = StableDiffusionXLPipeline.from_single_file(ckpt_path, **kw)
        pipe.set_progress_bar_config(disable=True)
        try:
            # fp16 下强制 VAE 用 fp32 解码，否则出图发灰/偏色
            pipe.vae.config.force_upcast = True
        except Exception:
            pass

        if mode == "cuda":
            pipe.enable_model_cpu_offload()
        elif mode == "dml":
            import torch_directml
            pipe = pipe.to(torch_directml.device(0))
        else:
            pipe = pipe.to("cpu")

        for fn in ("enable_vae_slicing", "enable_vae_tiling"):
            try:
                getattr(pipe, fn)()
            except Exception:
                pass
        try:
            pipe.vae.enable_slicing()
        except Exception:
            pass
        try:
            pipe.vae.enable_tiling()
        except Exception:
            pass
        if mode in ("cpu", "dml"):
            try:
                pipe.enable_attention_slicing("max")
            except Exception:
                pass

        self.pipe = pipe
        self.ckpt_path = ckpt_path
        self.device_used = mode
        log("模型就绪（%s，%.1f 秒）" % (mode.upper(), time.time() - t))
        return mode

    def _has_dml(self):
        try:
            import torch_directml  # noqa: F401
            return True
        except Exception:
            return False

    # ---- 调度器 ---------------------------------------------------------
    @staticmethod
    def make_scheduler(pipe, name):
        from diffusers import (EulerAncestralDiscreteScheduler, EulerDiscreteScheduler,
                               DPMSolverMultistepScheduler, DPMSolverSDEScheduler,
                               UniPCMultistepScheduler, DDIMScheduler)
        base = pipe.scheduler.config
        if name == "Euler":
            return EulerDiscreteScheduler.from_config(base)
        if name == "DPM++ 2M":
            return DPMSolverMultistepScheduler.from_config(
                base, algorithm_type="dpmsolver++", use_karras_sigmas=False)
        if name == "DPM++ 2M Karras":
            return DPMSolverMultistepScheduler.from_config(
                base, algorithm_type="dpmsolver++", use_karras_sigmas=True)
        if name == "DPM++ SDE Karras":
            return DPMSolverSDEScheduler.from_config(base, use_karras_sigmas=True)
        if name == "UniPC":
            return UniPCMultistepScheduler.from_config(base)
        if name == "DDIM":
            return DDIMScheduler.from_config(base)
        return EulerAncestralDiscreteScheduler.from_config(base)

    # ---- LoRA -----------------------------------------------------------
    def _apply_loras(self, pipe, specs, log):
        """按 (路径, 权重) 组合加载 LoRA；组合没变就复用已加载的适配器。"""
        # 兜底：仓库里的文件万一带了 diffusers 不认的层，就地修补（源文件不受影响）
        for s in (specs or []):
            p = s.get("path")
            if not p or not os.path.isfile(p):
                continue
            try:
                n = lora_clean_in_place(p)
            except Exception:
                n = 0
            if n:
                log("已自动修补 LoRA：%s（剔除 %d 个程序不认的层）" % (os.path.basename(p), n))
                self.lora_key = None
        specs = [s for s in (specs or []) if s.get("path") and os.path.isfile(s["path"])]
        key = tuple((s["path"], round(float(s.get("weight", 0.8)), 3)) for s in specs)
        if key == self.lora_key:
            return
        try:
            if self.lora_key:
                pipe.unload_lora_weights()
        except Exception:
            pass
        self.lora_key = None
        if not specs:
            self.lora_key = key
            return
        names, weights, shown = [], [], []
        for i, s in enumerate(specs):
            nm = "lora%d" % i
            d = os.path.dirname(s["path"]) or "."
            pipe.load_lora_weights(d, weight_name=os.path.basename(s["path"]),
                                   adapter_name=nm)
            names.append(nm)
            weights.append(float(s.get("weight", 0.8)))
            shown.append("%s(%.2f)" % (os.path.basename(s["path"]), weights[-1]))
        if len(names) == 1:
            pipe.set_adapters(names, adapter_weights=weights)
        else:
            pipe.set_adapters(names, adapter_weights=weights)
        log("已加载 LoRA：%s" % "、".join(shown))
        self.lora_key = key

    # ---- 出图 -----------------------------------------------------------
    @staticmethod
    def _is_oom(err):
        s = str(err).lower()
        return any(k in s for k in ("allocate tensor", "out of memory",
                                    "not enough gpu video memory",
                                    "not enough memory", "memory available"))

    def generate(self, p, on_step=None, should_stop=None):
        import torch
        with self.lock:
            self.load(p["model_path"], p.get("log", print))
            pipe = self.pipe
            pipe.scheduler = self.make_scheduler(pipe, p["sampler"])
            log = p.get("log", print)

            try:
                # 上一次解码会把 VAE 升到 fp32，这里复位成 fp16 让 force_upcast 流程重新生效
                if self.device_used in ("cuda", "dml") and pipe.vae.dtype != torch.float16:
                    pipe.vae = pipe.vae.to(torch.float16)
            except Exception:
                pass

            self._apply_loras(pipe, p.get("loras") or [], log)

            w0, h0 = int(p["width"]), int(p["height"])
            attempts = [(w0, h0)]
            if self.device_used in ("cuda", "dml"):
                # 显存不足时按 0.75 逐级降尺寸重试（贴 64 的倍数）
                w, h = w0, h0
                for _ in range(2):
                    w = max(512, int(w * 0.75) // 64 * 64)
                    h = max(512, int(h * 0.75) // 64 * 64)
                    if (w, h) not in attempts:
                        attempts.append((w, h))

            last = None
            for i, (w, h) in enumerate(attempts):
                if i:
                    log("显存不足，已自动降到 %d×%d 重试（可在界面手动调小尺寸避免降级）…" % (w, h))
                gen = torch.Generator(device="cpu").manual_seed(int(p["seed"]))
                total = max(1, int(p["steps"]))

                def cb(pl, idx, ts, kw):
                    if should_stop is not None and should_stop():
                        raise KeyboardInterrupt("用户已停止")
                    if on_step is not None:
                        on_step(idx + 1, total)
                    return kw

                t = time.time()
                try:
                    out = pipe(prompt=p["prompt"], negative_prompt=p["negative"],
                               num_inference_steps=total, guidance_scale=float(p["cfg"]),
                               width=w, height=h, generator=gen,
                               callback_on_step_end=cb,
                               callback_on_step_end_tensor_inputs=["latents"])
                    return out.images[0], time.time() - t
                except RuntimeError as e:
                    last = e
                    if not self._is_oom(e) or i == len(attempts) - 1:
                        raise
                    try:
                        import gc
                        gc.collect()
                        if self.device_used == "cuda":
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
            raise last


# --------------------------------------------------------------------------
# 界面
# --------------------------------------------------------------------------
def _dpi():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def main():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, simpledialog
    from PIL import Image, ImageTk

    _dpi()
    dev = probe_devices()

    root = tk.Tk()
    root.title("%s v%s" % (APP_NAME, APP_VER))
    root.geometry("1360x900")
    root.minsize(1120, 760)
    root.configure(bg=BG)
    try:
        _meipass = getattr(sys, "_MEIPASS", BASE_DIR)
        _ic = ""
        for _c in (os.path.join(BASE_DIR, "icon.ico"),
                   os.path.join(BASE_DIR, "resources", "icon.ico"),
                   os.path.join(_meipass, "icon.ico"),
                   os.path.join(_meipass, "resources", "icon.ico")):
            if os.path.isfile(_c):
                _ic = _c
                break
        if _ic:
            root.iconbitmap(_ic)
    except Exception:
        pass

    style = ttk.Style()
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure("TFrame", background=BG)
    style.configure("Card.TFrame", background=PANEL)
    style.configure("Card2.TFrame", background=PANEL2)
    style.configure("TLabel", background=PANEL, foreground=FG, font=(FONT, 10))
    style.configure("Muted.TLabel", background=PANEL, foreground=MUTED, font=(FONT, 9))
    style.configure("Head.TLabel", background=PANEL, foreground=FG, font=(FONT, 10, "bold"))
    style.configure("Title.TLabel", background=BG, foreground=FG, font=(FONT, 16, "bold"))
    style.configure("Sub.TLabel", background=BG, foreground=MUTED, font=(FONT, 9))
    style.configure("Dev.TLabel", background=BG, foreground=MUTED, font=(FONT, 9))
    style.configure("TCombobox", fieldbackground=INPUT_BG, background=PANEL2,
                    foreground=FG, arrowcolor=FG, bordercolor=LINE,
                    lightcolor=PANEL2, darkcolor=PANEL2, padding=(6, 3),
                    selectbackground=INPUT_BG, selectforeground=FG)
    style.map("TCombobox", fieldbackground=[("readonly", INPUT_BG)],
              foreground=[("readonly", FG)])
    style.configure("TEntry", fieldbackground=INPUT_BG, foreground=FG,
                    insertcolor=FG, bordercolor=LINE, padding=(6, 4))
    style.configure("TSpinbox", fieldbackground=INPUT_BG, foreground=FG,
                    arrowcolor=FG, bordercolor=LINE, padding=(4, 3))
    style.configure("TButton", background=PANEL2, foreground=FG, borderwidth=0,
                    padding=(14, 8), font=(FONT, 10))
    style.map("TButton", background=[("active", "#2c3242")])
    style.configure("Accent.TButton", background=ACCENT, foreground="#0c1020",
                    font=(FONT, 11, "bold"), padding=(14, 10))
    style.map("Accent.TButton", background=[("active", ACCENT_HOVER),
                                            ("disabled", DISABLED)],
              foreground=[("disabled", "#8e94a8")])
    style.configure("Horizontal.TScale", background=PANEL, troughcolor=PANEL2,
                    bordercolor=PANEL, lightcolor=PANEL2, darkcolor=PANEL2)
    style.configure("Accent.Horizontal.TProgressbar", background=ACCENT,
                    troughcolor=PANEL2, borderwidth=0, thickness=6)
    # 深色细滚动条（clam 主题下才能改色）
    style.configure("Dark.Vertical.TScrollbar", background="#39435a",
                    troughcolor=INPUT_BG, bordercolor=INPUT_BG,
                    darkcolor="#39435a", lightcolor="#39435a", arrowcolor=MUTED,
                    arrowsize=10, gripcount=0, relief="flat", borderwidth=0)
    style.map("Dark.Vertical.TScrollbar",
              background=[("active", ACCENT), ("pressed", ACCENT)],
              arrowcolor=[("active", FG)])
    style.configure("DarkLight.Vertical.TScrollbar", background="#3a4356",
                    troughcolor=PANEL, bordercolor=PANEL,
                    darkcolor="#3a4356", lightcolor="#3a4356", arrowcolor=MUTED,
                    arrowsize=10, gripcount=0, relief="flat", borderwidth=0)
    style.map("DarkLight.Vertical.TScrollbar",
              background=[("active", ACCENT), ("pressed", ACCENT)])

    state = {"model_path": find_model(), "img": None, "photo": None,
             "seed_last": None, "busy": False, "stop_flag": False, "loaded": False,
             "loras": [], "lora_sel": None, "lora_notes": {}}
    st = load_settings()
    # LoRA 助记词：文件名 -> 文本，单独存一份，删掉再加回来也不会丢
    try:
        state["lora_notes"] = dict(st.get("lora_notes") or {})
    except Exception:
        state["lora_notes"] = {}
    # LoRA 记录：新版只存 Loras 仓库里的文件名（file/enabled/weight）。
    # 旧版存的是硬盘绝对路径，这里一次性把那些文件导入仓库（修补后的副本），并改写设置。
    migrated = False
    try:
        for it in (st.get("loras") or []):
            if not isinstance(it, dict):
                continue
            fn = str(it.get("file") or "").strip()
            p = str(it.get("path") or "").strip()
            if p and os.path.isfile(p):
                inside = (os.path.normcase(os.path.abspath(os.path.dirname(p)))
                          == os.path.normcase(os.path.abspath(LORA_DIR)))
                if inside:
                    fn = os.path.basename(p)
                else:
                    try:
                        dst, _n = lora_import(p)
                        fn = os.path.basename(dst)
                        migrated = True
                    except Exception:
                        fn = ""
            if not fn:
                continue
            note = str(it.get("note") or state["lora_notes"].get(fn, "") or "").strip()
            if note:
                state["lora_notes"][fn] = note
            state["loras"].append({"file": fn,
                                   "enabled": bool(it.get("enabled", True)),
                                   "weight": float(it.get("weight", 0.8)),
                                   "note": note})
    except Exception:
        pass
    if migrated:
        try:
            save_settings({"loras": state["loras"]})
        except Exception:
            pass
    engine = Engine()
    msgq = queue.Queue()

    # ---------------- 顶部 ----------------
    header = tk.Frame(root, bg=BG)
    header.pack(fill="x", padx=18, pady=(14, 8))
    left_h = tk.Frame(header, bg=BG)
    left_h.pack(side="left")
    tk.Label(left_h, text=APP_NAME, bg=BG, fg=FG,
             font=(FONT, 16, "bold")).pack(anchor="w")
    tk.Label(left_h, text="HolyMix · Illustrious / SDXL 本地推理   ·   作者：" + APP_AUTHOR,
             bg=BG, fg=MUTED, font=(FONT, 9)).pack(anchor="w", pady=(2, 0))

    # 运行设备下拉
    gpu_lbl = tk.Label(header, text="", bg=BG, fg=MUTED, font=(FONT, 9), justify="right")
    gpu_lbl.pack(side="right", padx=(14, 0))

    dev_names = {}
    if dev["cuda"]:
        dev_names = {"自动检测": "auto", "NVIDIA 显卡 (CUDA)": "gpu", "CPU 模式": "cpu"}
    elif dev["dml"]:
        nm = str(dev.get("name", "")).upper()
        if "AMD" in nm or "RADEON" in nm:
            gpu_opt = "AMD 显卡 (DirectML)"
        elif "INTEL" in nm or "ARC" in nm:
            gpu_opt = "Intel 显卡 (DirectML)"
        else:
            gpu_opt = "显卡 (DirectML)"
        dev_names = {"自动检测": "auto", gpu_opt: "gpu", "CPU 模式": "cpu"}
    else:
        dev_names = {"自动检测": "auto", "CPU 模式": "cpu"}

    cur_pref = getattr(engine, "device_pref", "auto")
    shown = "自动检测"
    for k, v in dev_names.items():
        if v == cur_pref:
            shown = k

    dev_box = ttk.Combobox(header, values=list(dev_names.keys()), state="readonly",
                           width=18, style="TCombobox", font=(FONT, 9))
    dev_box.set(shown)
    dev_box.pack(side="right")
    tk.Label(header, text="运行设备", bg=BG, fg=MUTED,
             font=(FONT, 9)).pack(side="right", padx=(0, 6))

    def on_dev_pick(_e=None):
        v = dev_names.get(dev_box.get(), "auto")
        engine.device_pref = v
        save_settings({"device": v})
        set_status("运行设备已切换为：%s（下次生成时生效）" % dev_box.get())
    dev_box.bind("<<ComboboxSelected>>", on_dev_pick)

    if dev["cuda"]:
        vram = "  %.0f GB" % dev["vram"] if dev["vram"] else ""
        gpu_lbl.configure(text="%s%s\n%s · torch %s"
                          % (dev["name"], vram, dev["api"], dev["torch"]))
    elif dev["dml"]:
        gpu_lbl.configure(text="%s\nDirectML · torch %s" % (dev["name"], dev["torch"]))
    else:
        gpu_lbl.configure(text="未检测到 GPU 加速后端\n将使用 CPU（较慢）", fg=ERRC)

    # ---------------- 主体 ----------------
    body = tk.Frame(root, bg=BG)
    body.pack(fill="both", expand=True, padx=18, pady=(4, 6))

    # 左栏：底部固定「生成」，上面整块可滚动（以后加功能不会被窗口高度挤掉）
    left = tk.Frame(body, bg=PANEL, width=430)
    left.pack(side="left", fill="y")
    left.pack_propagate(False)

    pad = {"padx": 14}

    def make_sb(master, command, light=False):
        # 深色细滚动条，宽度由 style 控制，看得见也拖得动
        return ttk.Scrollbar(master, command=command, orient="vertical",
                             style=("DarkLight.Vertical.TScrollbar" if light
                                    else "Dark.Vertical.TScrollbar"))

    def attach_sb(sb, canvas):
        # 内容装得下就收起来，装不下才露出来（占位不浪费），滚轮照样能用
        def _cb(first, last):
            sb.set(first, last)
            need = not (float(first) <= 0.0 and float(last) >= 1.0)
            try:
                if need and not sb.winfo_manager():
                    sb.pack(side="right", fill="y", before=canvas)
                elif not need and sb.winfo_manager():
                    sb.pack_forget()
            except Exception:
                pass
        canvas.configure(yscrollcommand=_cb)

    # 生成按钮固定在左栏底部
    f_act = tk.Frame(left, bg=PANEL)
    f_act.pack(side="bottom", fill="x", pady=(10, 12), **pad)
    btn_gen = ttk.Button(f_act, text="生 成", style="Accent.TButton", command=lambda: None)
    btn_gen.pack(fill="x")

    left_host = tk.Frame(left, bg=PANEL)
    left_host.pack(side="top", fill="both", expand=True)
    left_canvas = tk.Canvas(left_host, bg=PANEL, highlightthickness=0, bd=0, takefocus=0)
    left_sb = make_sb(left_host, left_canvas.yview, light=True)
    attach_sb(left_sb, left_canvas)
    left_sb.pack(side="right", fill="y")
    left_canvas.pack(side="left", fill="both", expand=True)
    inner = tk.Frame(left_canvas, bg=PANEL)
    left_win = left_canvas.create_window((0, 0), window=inner, anchor="nw")
    inner.bind("<Configure>",
               lambda e: left_canvas.configure(scrollregion=left_canvas.bbox("all")))
    left_canvas.bind("<Configure>",
                     lambda e: left_canvas.itemconfigure(left_win, width=e.width))

    # 右栏：预览 + LoRA + 底部按钮，整栏也可滚动（以后加功能不会挤没预览区）
    right_host = tk.Frame(body, bg=INPUT_BG)
    right_host.pack(side="left", fill="both", expand=True, padx=(14, 0))
    right_canvas = tk.Canvas(right_host, bg=INPUT_BG, highlightthickness=0, bd=0, takefocus=0)
    right_sb = make_sb(right_host, right_canvas.yview)
    attach_sb(right_sb, right_canvas)
    right_sb.pack(side="right", fill="y")
    right_canvas.pack(side="left", fill="both", expand=True)
    right = tk.Frame(right_canvas, bg=INPUT_BG)
    right_win = right_canvas.create_window((0, 0), window=right, anchor="nw")

    def _right_fit(event=None):
        _w = right_canvas.winfo_width()
        _h = right_canvas.winfo_height()
        if _w > 1:
            # 内容比窗口矮就撑满窗口，比窗口高就按内容排，多了就能滚
            right_canvas.itemconfigure(right_win, width=_w,
                                       height=max(right.winfo_reqheight(), _h))
        right_canvas.configure(scrollregion=right_canvas.bbox("all"))
    right_canvas.bind("<Configure>", _right_fit)
    right.bind("<Configure>",
               lambda e: right_canvas.configure(scrollregion=right_canvas.bbox("all")))

    # 检查点
    f_model = tk.Frame(inner, bg=PANEL)
    f_model.pack(fill="x", pady=(10, 0), **pad)
    tk.Label(f_model, text="检查点", bg=PANEL, fg=FG,
             font=(FONT, 10, "bold")).pack(anchor="w")
    row = tk.Frame(f_model, bg=PANEL)
    row.pack(fill="x", pady=(6, 0))
    btn_pick = tk.Button(row, text="选择", bg=PANEL2, fg=FG, relief="flat",
                         font=(FONT, 9), padx=12, pady=5, bd=0,
                         activebackground="#2c3242", activeforeground=FG)
    btn_pick.pack(side="right", padx=(6, 0))
    lbl_model = tk.Label(row, text="（未找到模型）", bg=INPUT_BG, fg=FG, anchor="w",
                         font=(FONT, 9), padx=8, pady=6)
    lbl_model.pack(side="left", fill="x", expand=True)

    # 正面提示词
    f_pos = tk.Frame(inner, bg=PANEL)
    f_pos.pack(fill="x", pady=(10, 0), **pad)
    head = tk.Frame(f_pos, bg=PANEL)
    head.pack(fill="x")
    tk.Label(head, text="正面提示词", bg=PANEL, fg=FG,
             font=(FONT, 10, "bold")).pack(side="left")
    tk.Label(head, text="Positive", bg=PANEL, fg=MUTED,
             font=(FONT, 9)).pack(side="right")

    box = tk.Frame(f_pos, bg=INPUT_BG)
    box.pack(fill="x", pady=(6, 0))
    txt_pos = tk.Text(box, height=4, bg=INPUT_BG, fg=FG, insertbackground=FG,
                      relief="flat", wrap="word", font=(FONT, 9),
                      padx=8, pady=6, highlightthickness=0)
    sb1 = make_sb(box, txt_pos.yview)
    sb1.pack(side="right", fill="y")
    txt_pos.pack(side="left", fill="both", expand=True)
    txt_pos.configure(yscrollcommand=sb1.set)

    bar = tk.Frame(f_pos, bg=PANEL)
    bar.pack(fill="x", pady=(6, 0))
    btn_quality = tk.Button(bar, text="＋ 质量词", bg=PANEL2, fg=FG, relief="flat",
                            font=(FONT, 9), padx=10, pady=4, bd=0,
                            activebackground="#2c3242", activeforeground=FG)
    btn_quality.pack(side="left")
    btn_clear = tk.Button(bar, text="清空", bg=PANEL2, fg=FG, relief="flat",
                          font=(FONT, 9), padx=10, pady=4, bd=0,
                          activebackground="#2c3242", activeforeground=FG)
    btn_clear.pack(side="left", padx=(6, 0))

    # 负面提示词
    f_neg = tk.Frame(inner, bg=PANEL)
    f_neg.pack(fill="x", pady=(10, 0), **pad)
    head2 = tk.Frame(f_neg, bg=PANEL)
    head2.pack(fill="x")
    tk.Label(head2, text="负面提示词", bg=PANEL, fg=FG,
             font=(FONT, 10, "bold")).pack(side="left")
    tk.Label(head2, text="Negative", bg=PANEL, fg=MUTED,
             font=(FONT, 9)).pack(side="right")
    box2 = tk.Frame(f_neg, bg=INPUT_BG)
    box2.pack(fill="x", pady=(6, 0))
    txt_neg = tk.Text(box2, height=3, bg=INPUT_BG, fg=FG, insertbackground=FG,
                      relief="flat", wrap="word", font=(FONT, 9),
                      padx=8, pady=6, highlightthickness=0)
    sb2 = make_sb(box2, txt_neg.yview)
    sb2.pack(side="right", fill="y")
    txt_neg.pack(side="left", fill="both", expand=True)
    txt_neg.configure(yscrollcommand=sb2.set)

    # 生成参数
    f_par = tk.Frame(inner, bg=PANEL)
    f_par.pack(fill="x", pady=(10, 0), **pad)
    tk.Label(f_par, text="生成参数", bg=PANEL, fg=FG,
             font=(FONT, 10, "bold")).pack(anchor="w")

    grid = tk.Frame(f_par, bg=PANEL)
    grid.pack(fill="x", pady=(8, 0))
    grid.columnconfigure(0, weight=1)
    grid.columnconfigure(1, weight=1)

    def lab(r, c, text):
        tk.Label(grid, text=text, bg=PANEL, fg=MUTED,
                 font=(FONT, 9)).grid(row=r, column=c, sticky="w", padx=(0, 8), pady=(6, 0))

    var_sampler = tk.StringVar(value=str(st.get("sampler", "Euler a")))
    var_steps = tk.IntVar(value=int(st.get("steps", 25) or 25))
    var_cfg = tk.DoubleVar(value=float(st.get("cfg", 3.0) or 3.0))
    var_w = tk.IntVar(value=int(st.get("width", 832) or 832))
    var_h = tk.IntVar(value=int(st.get("height", 1216) or 1216))
    var_seed = tk.StringVar(value="-1")

    lab(0, 0, "采样器")
    lab(0, 1, "步数")
    cb_sampler = ttk.Combobox(grid, textvariable=var_sampler, values=SAMPLERS,
                              state="readonly", style="TCombobox", font=(FONT, 9))
    cb_sampler.grid(row=1, column=0, sticky="ew", padx=(0, 8), pady=(2, 0))
    sp_steps = ttk.Spinbox(grid, from_=1, to=60, textvariable=var_steps, width=6,
                           style="TSpinbox", font=(FONT, 9))
    sp_steps.grid(row=1, column=1, sticky="ew", pady=(2, 0))

    lab(2, 0, "CFG 提示词强度")
    tk.Label(grid, text="本模型建议 2.5-4，过高会过曝", bg=PANEL, fg=MUTED,
             font=(FONT, 8)).grid(row=2, column=1, sticky="e", pady=(6, 0))
    sp_cfg = ttk.Spinbox(grid, from_=1.0, to=12.0, increment=0.5,
                         textvariable=var_cfg, width=6, style="TSpinbox",
                         font=(FONT, 9))
    sp_cfg.grid(row=3, column=0, sticky="ew", padx=(0, 8), pady=(2, 0))
    s_cfg = ttk.Scale(grid, from_=1.0, to=10.0, variable=var_cfg,
                      orient="horizontal", style="Horizontal.TScale")
    s_cfg.grid(row=3, column=1, sticky="ew", pady=(2, 0))

    lab(4, 0, "宽度")
    lab(4, 1, "高度")
    cb_w = ttk.Combobox(grid, textvariable=var_w, values=[512, 640, 768, 832, 1024, 1216, 1344],
                        state="readonly", style="TCombobox", font=(FONT, 9))
    cb_w.grid(row=5, column=0, sticky="ew", padx=(0, 8), pady=(2, 0))
    cb_h = ttk.Combobox(grid, textvariable=var_h, values=[768, 832, 1024, 1216, 1344, 1536],
                        state="readonly", style="TCombobox", font=(FONT, 9))
    cb_h.grid(row=5, column=1, sticky="ew", pady=(2, 0))

    lab(6, 0, "尺寸预设")
    var_preset = tk.StringVar(value="")
    cb_pre = ttk.Combobox(grid, textvariable=var_preset,
                          values=[r[0] for r in RES_PRESETS], state="readonly",
                          style="TCombobox", font=(FONT, 9))
    cb_pre.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(2, 0))

    # 生成数量（1-100，默认 1）：单行排布，省地方
    nrow = tk.Frame(grid, bg=PANEL)
    nrow.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(8, 0))
    tk.Label(nrow, text="生成数量", bg=PANEL, fg=MUTED,
             font=(FONT, 9)).pack(side="left")
    var_count = tk.IntVar(value=int(st.get("count", 1) or 1))
    sp_count = ttk.Spinbox(nrow, from_=1, to=100, increment=1, textvariable=var_count,
                           width=6, style="TSpinbox", font=(FONT, 9))
    sp_count.pack(side="left", padx=(8, 4))
    tk.Label(nrow, text="张 ·  1-100 张，每张单独存盘（固定种子时依次 +1）",
             bg=PANEL, fg=MUTED, font=(FONT, 8)).pack(side="left")

    srow = tk.Frame(grid, bg=PANEL)
    srow.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(8, 0))
    tk.Label(srow, text="种子", bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(side="left")
    en_seed = ttk.Entry(srow, textvariable=var_seed, style="TEntry", font=(FONT, 9))
    en_seed.pack(side="left", fill="x", expand=True, padx=(8, 6))
    tk.Label(srow, text="-1 为随机", bg=PANEL, fg=MUTED,
             font=(FONT, 8)).pack(side="left")

    # 生成按钮已在左栏底部创建

    # ---------------- LoRA（Loras 仓库） ----------------
    f_lora = tk.Frame(right, bg=PANEL, padx=10, pady=8)
    # 实际 pack 位置在预览区下方（见下方 f_lora.pack）

    hdr = tk.Frame(f_lora, bg=PANEL)
    hdr.pack(fill="x")
    tk.Label(hdr, text="LoRA（勾选启用，可叠加多个）", bg=PANEL, fg=FG,
             font=(FONT, 10, "bold")).pack(side="left")
    tk.Label(hdr, text="只显示 Loras 文件夹 · 右键单击：启用/禁用、重命名、权重、删除 · 双击写助记词",
             bg=PANEL, fg=MUTED, font=(FONT, 8)).pack(side="right")

    # 列表：每行一个真复选框 + 文件名 + 权重，可滚动、可右键
    lbox_wrap = tk.Frame(f_lora, bg=INPUT_BG)
    lbox_wrap.pack(fill="x", pady=(6, 0))
    lcanvas = tk.Canvas(lbox_wrap, bg=INPUT_BG, highlightthickness=0, bd=0,
                        height=104, takefocus=0)
    sb_l = make_sb(lbox_wrap, lcanvas.yview)
    sb_l.pack(side="right", fill="y")
    lcanvas.pack(side="left", fill="both", expand=True, pady=2)
    lrows = tk.Frame(lcanvas, bg=INPUT_BG)
    lrows_win = lcanvas.create_window((0, 0), window=lrows, anchor="nw")
    lrows.bind("<Configure>",
               lambda e: lcanvas.configure(scrollregion=lcanvas.bbox("all")))
    lcanvas.bind("<Configure>",
                 lambda e: lcanvas.itemconfigure(lrows_win, width=e.width))
    attach_sb(sb_l, lcanvas)

    def _lora_wheel(e):
        first, last = lcanvas.yview()
        if not (first <= 0.0 and last >= 1.0):
            lcanvas.yview_scroll(int(-1 * (e.delta / 120)), "units")
        return "break"

    def _bind_lwheel(w):
        # 标记成「自己管滚轮」，外层整栏滚动就跳过它
        try:
            w._own_wheel = True
        except Exception:
            pass
        w.bind("<MouseWheel>", _lora_wheel)
        for c in w.winfo_children():
            _bind_lwheel(c)

    def _list_visible():
        try:
            lcanvas.update_idletasks()
            cur = int(state.get("lora_sel") or 0)
            rows = lrows.winfo_children()
            if 0 <= cur < len(rows):
                h = lrows.winfo_height()
                if h > lcanvas.winfo_height():
                    lcanvas.yview_moveto(float(cur) / max(1, len(rows)))
        except Exception:
            pass

    lrow = tk.Frame(f_lora, bg=PANEL)
    lrow.pack(fill="x", pady=(6, 0))
    tk.Label(lrow, text="权重", bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(side="left")
    var_lw = tk.StringVar(value="0.80")
    en_lw = ttk.Entry(lrow, textvariable=var_lw, width=6, style="TEntry", font=(FONT, 9))
    en_lw.pack(side="left", padx=(6, 0))
    tk.Label(lrow, text="（0.5-1.0 常用）", bg=PANEL, fg=MUTED,
             font=(FONT, 8)).pack(side="left", padx=(6, 0))

    def lora_save():
        save_settings({"loras": [dict(x) for x in state["loras"]],
                       "lora_notes": dict(state.get("lora_notes") or {})})

    def lora_selected():
        i = state.get("lora_sel")
        if i is None or not (0 <= i < len(state["loras"])):
            return None
        return i

    lrow_refs = []   # 每行控件引用，供 lora_style 就地刷新（不重建，否则点击会丢事件）

    def lora_render(sel=None):
        if sel is not None:
            state["lora_sel"] = sel
        lrow_refs.clear()
        for c in lrows.winfo_children():
            c.destroy()
        if not state["loras"]:
            tk.Label(lrows, text="（Loras 文件夹是空的，点下面「添加…」导入）",
                     bg=INPUT_BG, fg=MUTED, font=(FONT, 9),
                     anchor="w", padx=10, pady=10).pack(fill="x")
            lcanvas.yview_moveto(0.0)
            return
        cur = state.get("lora_sel")
        for i, it in enumerate(state["loras"]):
            on = bool(it.get("enabled"))
            selrow = (i == cur)
            bg = "#2b3550" if selrow else INPUT_BG
            row = tk.Frame(lrows, bg=bg)
            row.pack(fill="x")
            rvar = tk.BooleanVar(master=row, value=on)
            cb = tk.Checkbutton(row, bg=bg, activebackground=bg,
                                selectcolor=INPUT_BG, fg=FG, activeforeground=FG,
                                variable=rvar,
                                bd=0, highlightthickness=0, takefocus=0,
                                font=(FONT, 9), command=lambda i=i: lora_toggle(i))
            cb.pack(side="left", padx=(8, 2), pady=2)
            note = str(it.get("note") or "").strip()
            lbl = tk.Label(row, text=it["file"] + ("   · 助记" if note else ""),
                           bg=bg, fg=(FG if on else MUTED), font=(FONT, 9),
                           anchor="w")
            lbl.pack(side="left", fill="x", expand=True)
            wlbl = tk.Label(row, text="×%.2f" % float(it.get("weight", 0.8)),
                            bg=bg, fg=MUTED, font=(FONT, 8))
            wlbl.pack(side="right", padx=(4, 8))
            lrow_refs.append({"row": row, "cb": cb, "var": rvar,
                              "lbl": lbl, "wlbl": wlbl})
            for w in (row, lbl, wlbl, cb):
                w.bind("<Button-1>", lambda e, i=i: lora_select(i), add="+")
                w.bind("<Button-3>", lambda e, i=i: lora_menu(e, i))
            for w in (row, lbl, wlbl):
                w.bind("<Double-Button-1>",
                       lambda e, i=i: (lora_select(i), lora_note_edit(i)))
            _bind_lwheel(row)
        _bind_lwheel(lrows)
        _bind_lwheel(lcanvas)
        _list_visible()

    def lora_style(i, redraw_row=True):
        # 只改这一行的颜色/文字/勾选状态，绝不销毁控件：
        # 一旦销毁，正在被点的复选框拿不到 release，command 不会触发
        if not (0 <= i < len(lrow_refs)):
            return
        r = lrow_refs[i]
        it = state["loras"][i]
        on = bool(it.get("enabled"))
        bg = "#2b3550" if state.get("lora_sel") == i else INPUT_BG
        try:
            r["row"].configure(bg=bg)
            r["lbl"].configure(bg=bg, fg=(FG if on else MUTED))
            r["wlbl"].configure(bg=bg, text="×%.2f" % float(it.get("weight", 0.8)))
            r["cb"].configure(bg=bg, activebackground=bg)
            if redraw_row:
                note = str(it.get("note") or "").strip()
                r["lbl"].configure(text=it["file"] + ("   · 助记" if note else ""))
            if bool(r["var"].get()) != on:
                r["var"].set(on)
        except Exception:
            pass

    def lora_select(i):
        if not (0 <= i < len(state["loras"])):
            return
        old = state.get("lora_sel")
        state["lora_sel"] = i
        var_lw.set("%.2f" % float(state["loras"][i].get("weight", 0.8)))
        for k in (old, i):
            if k is not None:
                lora_style(k)
        it = state["loras"][i]
        note = str(it.get("note") or "").strip().replace("\n", " ")
        if note:
            set_status("已选：%s ｜ 助记：%s"
                       % (it["file"], note if len(note) <= 40 else note[:40] + "…"), MUTED)
        else:
            set_status("已选：%s（勾选表示启用，右键可看菜单，双击写助记词）" % it["file"], MUTED)

    def lora_toggle(i=None):
        if i is None:
            i = lora_selected()
        if i is None:
            set_status("请先在列表里点一条 LoRA", MUTED)
            return
        it = state["loras"][i]
        it["enabled"] = not bool(it.get("enabled"))
        state["lora_sel"] = i
        lora_save()
        lora_style(i)
        set_status("%s：%s（下次生成时生效）"
                   % ("已启用" if it["enabled"] else "已停用", it["file"]),
                   OKC if it["enabled"] else MUTED)

    def lora_edit_weight(i):
        if not (0 <= i < len(state["loras"])):
            return
        cur = float(state["loras"][i].get("weight", 0.8))
        val = simpledialog.askfloat("LoRA 权重", "输入权重（0.5-1.0 常用）：",
                                    initialvalue=cur, minvalue=-2.0, maxvalue=2.0,
                                    parent=root)
        if val is None:
            return
        state["loras"][i]["weight"] = float(val)
        var_lw.set("%.2f" % float(val))
        state["lora_sel"] = i
        lora_save()
        lora_style(i)
        set_status("已更新权重：%s ×%.2f" % (state["loras"][i]["file"], float(val)), OKC)

    def lora_note_edit(i):
        # 双击 LoRA：弹出文本框写助记词（触发词 / 用法 / 注意事项），关窗自动保存
        if not (0 <= i < len(state["loras"])):
            return
        it = state["loras"][i]
        fn = it["file"]
        cur = str(state.get("lora_notes", {}).get(fn) or it.get("note") or "")

        dlg = tk.Toplevel(root)
        dlg.title("LoRA 助记词 — " + fn)
        dlg.configure(bg=PANEL)
        dlg.geometry("560x400")
        dlg.minsize(420, 300)
        dlg.transient(root)
        try:
            if _ic:
                dlg.iconbitmap(default=_ic)
        except Exception:
            pass

        tk.Label(dlg, text=fn, bg=PANEL, fg=FG, font=(FONT, 10, "bold"),
                 anchor="w").pack(fill="x", padx=14, pady=(12, 0))
        tk.Label(dlg, text="记触发词 / 适合的画风 / 注意事项。关闭窗口或按 Esc 会自动保存。",
                 bg=PANEL, fg=MUTED, font=(FONT, 8), anchor="w").pack(fill="x", padx=14)

        nrow = tk.Frame(dlg, bg=PANEL)
        nrow.pack(side="bottom", fill="x", padx=14, pady=(8, 12))
        tk.Label(nrow, text="助记词只影响这里的显示，不会改动 LoRA 文件本身",
                 bg=PANEL, fg=MUTED, font=(FONT, 8)).pack(side="left")

        def _save_note(event=None):
            txt = ntxt.get("1.0", "end").strip()
            state.setdefault("lora_notes", {})[fn] = txt
            it["note"] = txt
            try:
                lora_save()
            except Exception:
                pass
            lora_style(i)
            set_status("已保存「%s」的助记词%s" % (fn, "" if txt else "（已清空）"), OKC)
            try:
                dlg.destroy()
            except Exception:
                pass

        btn_ok = tk.Button(nrow, text="保存并关闭", bg=ACCENT, fg="#101318", relief="flat",
                           font=(FONT, 9, "bold"), padx=14, pady=4, bd=0,
                           activebackground=ACCENT, activeforeground="#101318",
                           command=_save_note)
        btn_ok.pack(side="right")

        nbox = tk.Frame(dlg, bg=INPUT_BG)
        nbox.pack(fill="both", expand=True, padx=14, pady=(8, 0))
        ntxt = tk.Text(nbox, bg=INPUT_BG, fg=FG, insertbackground=FG, relief="flat",
                       wrap="word", font=(FONT, 9), padx=8, pady=6, height=10,
                       highlightthickness=0, undo=True)
        nsb = make_sb(nbox, ntxt.yview)
        nsb.pack(side="right", fill="y")
        ntxt.pack(side="left", fill="both", expand=True)
        ntxt.configure(yscrollcommand=nsb.set)
        if cur:
            ntxt.insert("1.0", cur)

        dlg.protocol("WM_DELETE_WINDOW", _save_note)
        dlg.bind("<Escape>", _save_note)
        dlg.bind("<Control-s>", _save_note)
        ntxt.focus_set()

    def lora_weight():
        try:
            w = float(var_lw.get())
        except Exception:
            messagebox.showinfo("提示", "权重请填数字，例如 0.8")
            return
        w = max(-2.0, min(2.0, w))
        var_lw.set("%.2f" % w)
        i = lora_selected()
        if i is None:
            set_status("请先在列表里点一条 LoRA，再设定权重", MUTED)
            return
        state["loras"][i]["weight"] = w
        lora_save()
        state["lora_sel"] = i
        lora_style(i)
        set_status("已更新权重：%s ×%.2f" % (state["loras"][i]["file"], w), OKC)

    # 右键菜单：所有行共用一只菜单，点空白处自动收起（跟桌面右键一样）
    lmenu = tk.Menu(root, tearoff=0, bg=PANEL, fg=FG,
                    activebackground=ACCENT, activeforeground="#101318",
                    bd=1, relief="flat", font=(FONT, 9))

    def lora_menu(e, i):
        if not (0 <= i < len(state["loras"])):
            return
        lora_select(i)
        it = state["loras"][i]
        lmenu.delete(0, "end")
        lmenu.add_command(label=("禁用" if it.get("enabled") else "启用"),
                          command=lambda: lora_toggle(i))
        lmenu.add_command(label="重命名…", command=lambda: lora_rename(i))
        lmenu.add_command(label="设置权重…", command=lambda: lora_edit_weight(i))
        lmenu.add_separator()
        lmenu.add_command(label="删除", command=lambda: lora_del(i))
        try:
            lmenu.tk_popup(int(e.x_root), int(e.y_root))
        finally:
            lmenu.grab_release()

    def lora_rename(i):
        if not (0 <= i < len(state["loras"])):
            return
        old = state["loras"][i]["file"]
        base, ext = os.path.splitext(old)
        new = simpledialog.askstring(
            "重命名 LoRA", "新的文件名（扩展名会保持为 %s）：" % ext,
            initialvalue=base, parent=root)
        if new is None:
            return
        new = new.strip()
        if not new:
            return
        for ch in '\\/:*?"<>|':
            if ch in new:
                messagebox.showerror("重命名失败", '文件名不能包含 \\ / : * ? " < > |')
                return
        if not new.lower().endswith(ext.lower()):
            new += ext
        if new == old:
            return
        dst = os.path.join(LORA_DIR, new)
        if os.path.exists(dst):
            messagebox.showerror("重命名失败", "Loras 文件夹里已经有同名文件：\n" + new)
            return
        try:
            os.rename(os.path.join(LORA_DIR, old), dst)
        except Exception as e:
            messagebox.showerror("重命名失败", str(e))
            return
        # 勾选状态、权重、助记词都跟着文件走
        it = state["loras"][i]
        it["file"] = new
        notes = state.setdefault("lora_notes", {})
        if old in notes:
            notes[new] = notes.pop(old)
        it["note"] = str(notes.get(new) or it.get("note") or "")
        lora_save()
        try:
            idx = lora_list_files().index(new)
        except Exception:
            idx = i
        lora_refresh(idx)
        set_status("已重命名：%s → %s" % (old, new), OKC)

    def lora_refresh(select=None):
        # 只扫描 Loras 文件夹：文件是唯一事实来源，权重/勾选状态记在 settings.json
        known = {}
        for it in state["loras"]:
            known[it.get("file")] = it
        items, fixed = [], 0
        for fn in lora_list_files():
            it = known.get(fn) or {"file": fn, "enabled": False, "weight": 0.8}
            it["file"] = fn
            it["note"] = str(state.get("lora_notes", {}).get(fn) or it.get("note") or "")
            try:
                if lora_clean_in_place(os.path.join(LORA_DIR, fn)):
                    fixed += 1
            except Exception:
                pass
            items.append(it)
        state["loras"] = items
        if state.get("lora_sel") is not None and state["lora_sel"] >= len(items):
            state["lora_sel"] = None
        if select is not None and 0 <= select < len(items):
            state["lora_sel"] = select
        lora_render()
        lora_save()
        if fixed:
            set_status("已自动修补 %d 个 LoRA 文件里程序不认的层" % fixed, OKC)

    def lora_add():
        start = str(load_settings().get("lora_dir", "") or "")
        if not (start and os.path.isdir(start)):
            for cand in (LORA_DIR, os.path.join(BASE_DIR, "models"),
                         os.path.expanduser("~")):
                if os.path.isdir(cand):
                    start = cand
                    break
        paths = filedialog.askopenfilenames(
            parent=root, initialdir=start,
            title="选择 LoRA 文件（可多选，任意硬盘路径；会复制到 Loras 文件夹）",
            filetypes=[("LoRA 模型", "*.safetensors *.ckpt *.pt"), ("全部文件", "*.*")])
        if not paths:
            return
        set_status("正在复制并检查 %d 个文件…" % len(paths), MUTED)
        root.update_idletasks()
        ok, fixed, last = 0, 0, None
        for k, p in enumerate(paths):
            if not lora_is_file(p):
                continue
            set_status("正在处理 %d/%d：%s" % (k + 1, len(paths), os.path.basename(p)), MUTED)
            root.update_idletasks()
            try:
                dst, n = lora_import(p)
            except Exception as e:
                messagebox.showerror("导入失败", "%s\n%s" % (os.path.basename(p), e))
                continue
            ok += 1
            if n:
                fixed += 1
            last = dst
            try:
                save_settings({"lora_dir": os.path.dirname(p)})
            except Exception:
                pass
        lora_refresh()
        if last:
            try:
                state["lora_sel"] = lora_list_files().index(os.path.basename(last))
                lora_render()
            except Exception:
                pass
        if ok:
            set_status("已导入 %d 个 LoRA 到 Loras 文件夹%s（源文件未改动，已勾选启用）"
                       % (ok, "，其中 %d 个修补过" % fixed if fixed else ""), OKC)
        else:
            set_status("没有导入任何文件", MUTED)

    def lora_del(i=None):
        if i is None:
            i = lora_selected()
        if i is None:
            set_status("请先在列表里选中要删除的 LoRA", MUTED)
            return
        fn = state["loras"][i]["file"]
        if not messagebox.askyesno("删除", "从 Loras 文件夹删除「%s」？\n（硬盘上原始的 LoRA 文件不受影响）" % fn,
                                   parent=root):
            return
        try:
            os.remove(os.path.join(LORA_DIR, fn))
        except Exception as e:
            messagebox.showerror("删除失败", str(e))
            return
        state["loras"].pop(i)
        state["lora_sel"] = (min(i, len(state["loras"]) - 1) if state["loras"] else None)
        lora_refresh()
        set_status("已从 Loras 删除：" + fn, MUTED)

    def lora_disable_all():
        for it in state["loras"]:
            it["enabled"] = False
        lora_save()
        lora_render()
        set_status("已全部停用（文件仍留在 Loras 文件夹里）", MUTED)

    def lora_open_dir():
        try:
            os.makedirs(LORA_DIR, exist_ok=True)
            os.startfile(LORA_DIR)
        except Exception:
            set_status("打开 Loras 文件夹失败", ERRC)

    def _close_menu(ev=None):
        try:
            if ev is not None and isinstance(ev.widget, tk.Menu):
                return
            lmenu.unpost()
        except Exception:
            pass

    root.bind("<Button-1>", _close_menu, add="+")
    root.bind("<Escape>", lambda e: _close_menu(), add="+")

    btn_lw = tk.Button(lrow, text="设权重", bg=PANEL2, fg=FG, relief="flat",
                       font=(FONT, 9), padx=10, pady=3, bd=0,
                       activebackground="#2c3242", activeforeground=FG,
                       command=lora_weight)
    btn_lw.pack(side="left", padx=(6, 0))
    btn_ltog = tk.Button(lrow, text="启用/停用", bg=PANEL2, fg=FG, relief="flat",
                         font=(FONT, 9), padx=10, pady=3, bd=0,
                         activebackground="#2c3242", activeforeground=FG,
                         command=lambda: lora_toggle(None))
    btn_ltog.pack(side="left", padx=(6, 0))
    # 第二行按钮：文件管理 + 助记词
    lrow2 = tk.Frame(f_lora, bg=PANEL)
    lrow2.pack(fill="x", pady=(6, 0))
    btn_lnote = tk.Button(lrow2, text="助记词…", bg=PANEL2, fg=FG, relief="flat",
                          font=(FONT, 9), padx=10, pady=3, bd=0,
                          activebackground="#2c3242", activeforeground=FG,
                          command=lambda: (lora_note_edit(lora_selected())
                                           if lora_selected() is not None
                                           else set_status("请先在列表里点一条 LoRA", MUTED)))
    btn_lnote.pack(side="left")
    btn_ladd = tk.Button(lrow2, text="添加…", bg=PANEL2, fg=FG, relief="flat",
                         font=(FONT, 9), padx=10, pady=3, bd=0,
                         activebackground="#2c3242", activeforeground=FG,
                         command=lora_add)
    btn_ladd.pack(side="left", padx=(6, 0))
    btn_lopen = tk.Button(lrow2, text="文件夹", bg=PANEL2, fg=FG, relief="flat",
                          font=(FONT, 9), padx=10, pady=3, bd=0,
                          activebackground="#2c3242", activeforeground=FG,
                          command=lora_open_dir)
    btn_lopen.pack(side="left", padx=(6, 0))
    btn_ldis = tk.Button(lrow2, text="全部停用", bg=PANEL2, fg=FG, relief="flat",
                         font=(FONT, 9), padx=10, pady=3, bd=0,
                         activebackground="#2c3242", activeforeground=FG,
                         command=lora_disable_all)
    btn_ldis.pack(side="right", padx=(0, 6))
    btn_ldel = tk.Button(lrow2, text="删除", bg=PANEL2, fg=FG, relief="flat",
                         font=(FONT, 9), padx=10, pady=3, bd=0,
                         activebackground="#2c3242", activeforeground=FG,
                         command=lora_del)
    btn_ldel.pack(side="right", padx=(0, 6))

    lora_refresh()
    if state["loras"]:
        # 启动后自动选中第一条，权重框跟着回填（set_status 还没定义，延到主循环里执行）
        root.after(0, lambda: lora_select(0))

    # ---------------- 预览 ----------------
    canvas_holder = tk.Frame(right, bg=INPUT_BG)
    canvas_holder.pack(fill="both", expand=True)
    preview = tk.Canvas(canvas_holder, bg=INPUT_BG, highlightthickness=0)
    preview.pack(fill="both", expand=True, padx=10, pady=10)
    hint = preview.create_text(0, 0, text="在此预览生成的图像", fill="#4a5060",
                               font=(FONT, 11))

    f_lora.pack(fill="x", padx=10, pady=(0, 8))

    f_btm = tk.Frame(right, bg=INPUT_BG)
    f_btm.pack(fill="x", pady=(0, 10), padx=10)
    btn_out = tk.Button(f_btm, text="打开输出目录", bg=PANEL2, fg=FG, relief="flat",
                        font=(FONT, 9), padx=10, pady=5, bd=0,
                        activebackground="#2c3242", activeforeground=FG)
    btn_out.pack(side="right")
    btn_save = tk.Button(f_btm, text="另存为…", bg=PANEL2, fg=FG, relief="flat",
                         font=(FONT, 9), padx=10, pady=5, bd=0,
                         activebackground="#2c3242", activeforeground=FG)
    btn_save.pack(side="right", padx=(0, 8))

    # 鼠标滚轮：滚动整栏（提示词框 / LoRA 列表各自滚自己的，不抢）
    def _wheel(widget, canvas):
        def _on(e):
            first, last = canvas.yview()
            if first <= 0.0 and last >= 1.0:
                return
            canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

        def walk(w):
            w.bind("<MouseWheel>", _on, add="+")
            for c in w.winfo_children():
                if getattr(c, "_own_wheel", False):
                    continue
                if isinstance(c, (tk.Text, tk.Listbox)):
                    continue
                if c.winfo_class().startswith("T"):
                    continue
                walk(c)

        walk(widget)

    _wheel(inner, left_canvas)
    _wheel(right, right_canvas)

    # ---------------- 底部状态 ----------------
    f_st = tk.Frame(root, bg=BG)
    f_st.pack(fill="x", padx=18, pady=(0, 10))
    bar_prog = ttk.Progressbar(f_st, style="Accent.Horizontal.TProgressbar",
                               mode="determinate", maximum=100, value=0)
    bar_prog.pack(fill="x", pady=(0, 6))
    lbl_status = tk.Label(f_st, text="就绪", bg=BG, fg=MUTED, font=(FONT, 9), anchor="w")
    lbl_status.pack(fill="x")

    def set_status(text, color=MUTED):
        lbl_status.configure(text=text, fg=color)

    # ---------------- 预览绘制 ----------------
    def redraw(event=None):
        cw = preview.winfo_width()
        ch = preview.winfo_height()
        im = state["img"]
        if im is None:
            preview.coords(hint, cw // 2, ch // 2)
            return
        r = min((cw - 20) / im.width, (ch - 20) / im.height)
        nw, nh = max(1, int(im.width * r)), max(1, int(im.height * r))
        photo = ImageTk.PhotoImage(im.resize((nw, nh), Image.LANCZOS))
        state["photo"] = photo
        preview.delete("all")
        preview.create_image(cw // 2, ch // 2, image=photo)

    preview.bind("<Configure>", redraw)

    # ---------------- 动作 ----------------
    def set_model(path):
        state["model_path"] = path
        state["loaded"] = False
        lbl_model.configure(text=os.path.basename(path) if path else "（未找到模型）")
        if path:
            save_settings({"model_path": path})
        set_status("已切换模型，首次生成时会加载" if path else "未找到模型，请点“选择”", MUTED)

    def pick_model():
        p = filedialog.askopenfilename(title="选择检查点文件",
                                       filetypes=[("Safetensors", "*.safetensors"),
                                                  ("Checkpoint", "*.ckpt"), ("全部", "*.*")])
        if p:
            set_model(p)

    def open_out():
        try:
            os.startfile(OUT_DIR)
        except Exception:
            set_status("打开目录失败", ERRC)

    def save_as():
        if state["img"] is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".png",
                                         filetypes=[("PNG", "*.png")])
        if p:
            state["img"].save(p)
            set_status("已保存：" + p, OKC)

    def on_quality():
        cur = txt_pos.get("1.0", "end").strip()
        txt_pos.insert("end", (", " if cur else "") + QUALITY)

    def apply_res(_e=None):
        for name, w, h in RES_PRESETS:
            if name == var_preset.get():
                var_w.set(w)
                var_h.set(h)
                break

    def set_busy(busy):
        state["busy"] = busy
        btn_gen.configure(text="停 止" if busy else "生 成",
                          style="Accent.TButton")
        dev_box.configure(state="disabled" if busy else "readonly")

    def stop_gen():
        state["stop_flag"] = True
        set_status("正在停止…", MUTED)

    def start_gen():
        if state["busy"]:
            stop_gen()
            return
        prompt = txt_pos.get("1.0", "end").strip()
        negative = txt_neg.get("1.0", "end").strip()
        if not prompt:
            messagebox.showinfo("提示", "请输入正面提示词")
            return
        if not state["model_path"] or not os.path.isfile(state["model_path"]):
            messagebox.showerror("错误", "未找到模型文件，请先点击“选择”指定 .safetensors 检查点")
            return
        try:
            w = int(var_w.get())
            h = int(var_h.get())
            steps = int(var_steps.get())
            cfg = float(var_cfg.get())
        except Exception:
            w = h = 0
            steps = 0
            cfg = 0
        if w <= 0 or h <= 0 or w % 64 or h % 64:
            messagebox.showerror("错误", "宽高必须是 64 的整数倍")
            return
        seed = var_seed.get().strip()
        try:
            seed = int(seed)
        except Exception:
            seed = -1
        seed_fixed = seed >= 0
        if not seed_fixed:
            seed = int.from_bytes(os.urandom(4), "little") % (2 ** 31)
        try:
            count = int(var_count.get())
        except Exception:
            count = 1
        count = max(1, min(100, count))
        try:
            var_count.set(count)
        except Exception:
            pass

        p = {"model_path": state["model_path"], "prompt": prompt, "negative": negative,
             "steps": steps, "cfg": cfg, "width": w, "height": h,
             "sampler": var_sampler.get(), "seed": seed,
             "loras": [{"path": os.path.join(LORA_DIR, it["file"]),
                        "weight": float(it.get("weight", 0.8))}
                       for it in state["loras"] if it.get("enabled")]}
        save_settings({"sampler": p["sampler"], "steps": steps, "cfg": cfg,
                       "width": w, "height": h, "model_path": p["model_path"],
                       "prompt": prompt, "negative": negative, "count": count})

        state["stop_flag"] = False
        state["seed_last"] = seed
        set_busy(True)
        bar_prog.configure(value=0)
        set_status("准备中…" + ("（共 %d 张）" % count if count > 1 else ""), MUTED)

        def _save_img(img, pk, k):
            ts = datetime.datetime.now().strftime("holymix_%Y%m%d_%H%M%S")
            base = "%s_s%d" % (ts, int(pk["seed"]))
            fn = "%s.png" % base if count == 1 else "%s_%02d.png" % (base, k + 1)
            path = os.path.join(OUT_DIR, fn)
            n = 1
            while os.path.exists(path):
                n += 1
                fn = ("%s.png" % base if count == 1
                      else "%s_%02d_%d.png" % (base, k + 1, n))
                path = os.path.join(OUT_DIR, fn)
            try:
                from PngImagePlugin import PngInfo
                meta = PngInfo()
                lora_txt = ""
                if pk.get("loras"):
                    lora_txt = ", " + ", ".join(
                        "%s:%.2f" % (os.path.basename(x["path"]), x["weight"])
                        for x in pk["loras"])
                meta.add_text("parameters", "%s\nNegative prompt: %s\nSteps: %d, Sampler: %s, "
                              "CFG scale: %s, Seed: %d, Size: %dx%d, Model: %s%s"
                              % (pk["prompt"], pk["negative"], pk["steps"], pk["sampler"],
                                 pk["cfg"], pk["seed"], pk["width"], pk["height"],
                                 os.path.basename(pk["model_path"]), lora_txt))
                img.save(path, pnginfo=meta)
            except Exception:
                img.save(path)
            return path

        def worker(p=p, count=count, seed_fixed=seed_fixed):
            try:
                t_all = time.time()
                done_n = 0
                last = None
                for k in range(count):
                    if state["stop_flag"]:
                        break
                    pk = dict(p)
                    # 固定种子时依次 +1，方便一张张往上翻；随机种子则每张重新随机
                    pk["seed"] = int(p["seed"]) + k if seed_fixed else \
                        int.from_bytes(os.urandom(4), "little") % (2 ** 31)

                    def on_step_one(cur, total, k=k):
                        tag = (" · 第 %d/%d 张" % (k + 1, count)) if count > 1 else ""
                        msgq.put(("progress", (k * total + cur, max(1, total) * max(1, count), tag)))

                    img, secs = None, 0.0
                    try:
                        img, secs = engine.generate(pk, on_step_one,
                                                    lambda: state["stop_flag"])
                    except KeyboardInterrupt:
                        msgq.put(("stopped", done_n))
                        return
                    path = _save_img(img, pk, k)
                    done_n += 1
                    last = {"img": img, "path": path, "secs": secs, "p": pk,
                            "index": k + 1, "count": count}
                    msgq.put(("done_one", last))
                total_secs = time.time() - t_all
                if state["stop_flag"] and done_n < count:
                    msgq.put(("stopped", done_n))
                elif last:
                    msgq.put(("done", {"img": last["img"], "path": last["path"],
                                       "secs": total_secs, "p": last["p"],
                                       "count": done_n}))
                else:
                    msgq.put(("stopped", 0))
            except KeyboardInterrupt:
                msgq.put(("stopped", None))
            except Exception:
                msgq.put(("error", traceback.format_exc()))

        threading.Thread(target=worker, daemon=True).start()

    def finish():
        set_busy(False)

    def pump():
        try:
            while True:
                kind, payload = msgq.get_nowait()
                if kind == "progress":
                    cur, total = payload[0], payload[1]
                    tag = payload[2] if len(payload) > 2 else ""
                    bar_prog.configure(value=cur * 100.0 / max(1, total))
                    if tag:
                        set_status("生成中%s · 整体 %d%%"
                                   % (tag, int(cur * 100.0 / max(1, total))), MUTED)
                    else:
                        set_status("采样中 %d/%d" % (cur, total), MUTED)
                elif kind == "done_one":
                    d = payload
                    state["img"] = d["img"]
                    redraw()
                    if d.get("count", 1) > 1:
                        set_status("第 %d/%d 张完成 · 种子 %d · %s"
                                   % (d["index"], d["count"], d["p"]["seed"],
                                      os.path.basename(d["path"])), OKC)
                    else:
                        set_status("完成 · 用时 %.1f 秒 · 种子 %d · %s"
                                   % (d["secs"], d["p"]["seed"],
                                      os.path.basename(d["path"])), OKC)
                elif kind == "done":
                    d = payload
                    state["img"] = d["img"]
                    redraw()
                    bar_prog.configure(value=100)
                    p = d["p"]
                    n = int(d.get("count", 1) or 1)
                    if n > 1:
                        set_status("全部完成 · 共 %d 张 · 总用时 %.1f 秒 · 末张种子 %d · %s"
                                   % (n, d["secs"], p["seed"],
                                      os.path.basename(d["path"])), OKC)
                    else:
                        set_status("完成 · 用时 %.1f 秒 · 种子 %d · %s"
                                   % (d["secs"], p["seed"], os.path.basename(d["path"])), OKC)
                    finish()
                elif kind == "stopped":
                    if payload:
                        set_status("已停止（本次已完成 %d 张，其余未生成）" % int(payload), MUTED)
                    else:
                        set_status("已停止", MUTED)
                    finish()
                elif kind == "error":
                    finish()
                    set_status("生成失败", ERRC)
                    try:
                        with open(os.path.join(BASE_DIR, "holymix_error.log"), "a",
                                  encoding="utf-8") as f:
                            f.write(datetime.datetime.now().isoformat() + "\n" + payload + "\n")
                    except Exception:
                        pass
                    messagebox.showerror("生成失败", payload.strip().splitlines()[-1])
        except queue.Empty:
            pass
        root.after(120, pump)

    # ---------------- 初始化界面状态 ----------------
    set_model(state["model_path"])
    for _n, _w, _h in RES_PRESETS:
        if _w == var_w.get() and _h == var_h.get():
            var_preset.set(_n)
            break
    txt_pos.insert("1.0", str(st.get("prompt") or DEFAULT_POS))
    txt_neg.insert("1.0", str(st.get("negative") or DEFAULT_NEG))

    def on_close():
        # 关闭时记住用户当前输入的提示词（含没生成过的情况）
        try:
            save_settings({"prompt": txt_pos.get("1.0", "end").strip(),
                           "negative": txt_neg.get("1.0", "end").strip()})
        except Exception:
            pass
        root.destroy()

    btn_gen.configure(command=start_gen)
    btn_pick.configure(command=pick_model)
    btn_quality.configure(command=on_quality)
    btn_clear.configure(command=lambda: txt_pos.delete("1.0", "end"))
    btn_save.configure(command=save_as)
    btn_out.configure(command=open_out)
    cb_pre.bind("<<ComboboxSelected>>", apply_res)
    root.bind("<Control-Return>", lambda e: start_gen())
    root.protocol("WM_DELETE_WINDOW", on_close)

    pump()
    root.mainloop()

# --------------------------------------------------------------------------
# 自检（--selftest）：不弹窗，跑一张小图，结果写 selftest.log
# --------------------------------------------------------------------------
def _selftest():
    log_path = os.path.join(BASE_DIR, "selftest.log")
    lines = []

    def log(a):
        lines.append(str(a))
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
        except Exception:
            pass

    log("BASE_DIR: " + BASE_DIR)
    log("LORA_DIR: %s" % LORA_DIR)
    log("RES_DIR: %s exists: %s" % (RES_DIR, os.path.isdir(RES_DIR)))
    log("CFG_DIR: %s exists: %s" % (CFG_DIR, os.path.isdir(CFG_DIR)))
    model = DEFAULT_MODEL if os.path.isfile(DEFAULT_MODEL) else find_model()
    log("model: %s exists: %s" % (model, os.path.isfile(model)))
    info = probe_devices()
    log("torch: %s cuda: %s dml: %s gpu: %s" % (info["torch"], info["cuda"],
                                                info["dml"], info["name"]))
    try:
        eng = Engine()
        t = time.time()
        loras = []
        try:
            for it in (load_settings().get("loras") or []):
                if not isinstance(it, dict) or not it.get("enabled", True):
                    continue
                fn = str(it.get("file") or "") or os.path.basename(str(it.get("path") or ""))
                p = os.path.join(LORA_DIR, fn) if fn else ""
                if p and os.path.isfile(p):
                    loras.append({"path": p, "weight": float(it.get("weight", 0.8))})
        except Exception:
            pass
        log("loras: %s" % (", ".join(os.path.basename(x["path"]) for x in loras) or "无"))
        log("Loras 文件夹里共 %d 个文件" % len(lora_list_files()))
        img, secs = eng.generate({
            "model_path": model, "prompt": "1girl, solo, ", "negative": DEFAULT_NEG,
            "steps": 12, "cfg": 3.0, "width": 832, "height": 1216,
            "sampler": "Euler a", "seed": 424242, "log": log, "loras": loras,
        })
        out = os.path.join(BASE_DIR, "selftest.png")
        img.save(out)
        log("RESULT: OK %s in %.1fs -> %s" % (str(img.size), secs, out))
    except Exception:
        log("RESULT: FAIL\n" + traceback.format_exc())


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
        sys.exit(0)
    try:
        main()
    except Exception:
        try:
            import tkinter.messagebox as mb
            mb.showerror("运行错误", traceback.format_exc()[-1500:])
        except Exception:
            pass
        raise
