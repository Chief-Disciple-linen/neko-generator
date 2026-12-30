# -*- coding: utf-8 -*-
"""Lora 训练器 · 公共基础函数（不导入 torch，图形界面可安全使用）"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path

APP_NAME = "Lora训练器"
APP_VERSION = "1.0.0"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resources_dir() -> Path:
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "resources")
    candidates.append(app_root() / "resources")
    candidates.append(Path(__file__).resolve().parent / "resources")
    for p in candidates:
        if (p / "sdxl_config").is_dir():
            return p
    return candidates[-1]


def now_text() -> str:
    return datetime.now().strftime("%H:%M:%S")


def write_json_atomic(path: str | Path, data: dict) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: str | Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {} if default is None else default


def safe_filename(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name or "").strip())
    name = name.strip(" .")
    return name[:80] or "my_lora"


def normalize_caption(text: str) -> str:
    text = (text or "").replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip(" ,，\t")


def compose_caption(raw: str, trigger: str, class_word: str) -> str:
    raw = normalize_caption(raw)
    trig = normalize_caption(trigger)
    cls = normalize_caption(class_word)
    if not raw:
        return ", ".join(x for x in (trig, cls) if x)
    if trig and trig.casefold() not in raw.casefold():
        return f"{trig}, {raw}"
    return raw


def open_rgb(path: str | Path):
    from PIL import Image, ImageOps

    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode != "RGB":
        if "A" in im.getbands() or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            return bg
        return im.convert("RGB")
    return im


# SDXL 在 1024 基准像素量附近的 9 个标准分桶（宽, 高），所有边都是 64 的倍数。
_BASE_BUCKETS_1024 = [
    (1024, 1024),
    (896, 1152),
    (1152, 896),
    (832, 1216),
    (1216, 832),
    (768, 1344),
    (1344, 768),
    (640, 1536),
    (1536, 640),
]


def bucket_shapes(resolution: int = 1024) -> list[tuple[int, int]]:
    """返回指定基准分辨率下可用的分桶尺寸列表 (宽, 高)。"""
    res = max(256, int(resolution or 1024))
    if res == 1024:
        return list(_BASE_BUCKETS_1024)
    scale = res / 1024.0
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for w, h in _BASE_BUCKETS_1024:
        ww = max(64, int(math.floor(w * scale / 64.0 + 0.5)) * 64)
        hh = max(64, int(math.floor(h * scale / 64.0 + 0.5)) * 64)
        if (ww, hh) not in seen:
            out.append((ww, hh))
            seen.add((ww, hh))
    return out


def image_dimensions(path: str | Path) -> tuple[int, int]:
    """读取图片的显示宽高（考虑 EXIF 旋转，不加载整张像素）。"""
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        try:
            exif = im.getexif()
            orient = int(exif.get(274, 1)) if exif else 1
        except Exception:
            orient = 1
    if orient in (5, 6, 7, 8):
        w, h = h, w
    w, h = int(w), int(h)
    if w <= 0 or h <= 0:
        raise ValueError(f"图片尺寸异常：{path}")
    return w, h


def choose_bucket(width: int, height: int, resolution: int = 1024) -> tuple[int, int]:
    """按原图宽高比选择最接近的分桶，保持方向与画面比例。"""
    if width <= 0 or height <= 0:
        res = int(resolution or 1024)
        return res, res
    ar = float(width) / float(height)
    buckets = bucket_shapes(resolution)
    return min(
        buckets,
        key=lambda s: (abs(math.log((s[0] / s[1]) / ar)), s[0] * s[1], s[0], s[1]),
    )


def bucket_for_image(path: str | Path, resolution: int = 1024) -> tuple[int, int]:
    """读取图片宽高并选出所属分桶；读取失败时退回方形，交给后续预处理报错。"""
    res = int(resolution or 1024)
    try:
        w, h = image_dimensions(path)
    except Exception:
        return res, res
    return choose_bucket(w, h, res)


def read_lora_info(path: str | Path) -> dict:
    """读取本程序导出的 kohya 格式 LoRA 元数据（不导入 torch，界面进程可安全调用）。

    返回 rank、alpha、arch（sdxl / sd15 / 空字符串）以及权重模块对数。
    """
    p = Path(str(path or "").strip().strip('"'))
    if not p.is_file():
        raise ValueError("找不到所选的 LoRA 文件。")
    if p.suffix.lower() != ".safetensors":
        raise ValueError("仅支持 .safetensors 格式的 LoRA 文件。")
    from safetensors import safe_open

    try:
        with safe_open(str(p), framework="numpy", device="cpu") as f:
            keys = list(f.keys())
            meta = dict(f.metadata() or {})
            down_keys = [k for k in keys if k.endswith(".lora_down.weight")]
            up_keys = [k for k in keys if k.endswith(".lora_up.weight")]
            down_bases = {k[: -len(".lora_down.weight")] for k in down_keys}
            up_bases = {k[: -len(".lora_up.weight")] for k in up_keys}
            if not down_bases or not up_bases:
                raise ValueError("文件里没有找到 lora_down / lora_up 权重，不是本程序支持的 LoRA。")
            if down_bases != up_bases:
                raise ValueError("LoRA 的 lora_down / lora_up 权重不成对，文件可能已损坏。")
            if not any(b.startswith("lora_unet_") for b in down_bases):
                raise ValueError("不是本程序导出的 UNet LoRA（缺少 lora_unet_ 权重）。")

            rank = 0
            try:
                rank = int(str(meta.get("ss_network_dim", "")).strip())
            except Exception:
                rank = 0
            if rank <= 0:
                shapes = {int(f.get_slice(k).get_shape()[0]) for k in down_keys[:16]}
                shapes.discard(0)
                if len(shapes) == 1:
                    rank = shapes.pop()
            if rank <= 0:
                raise ValueError("无法识别 LoRA 的 Rank（lora_down 权重形状异常）。")

            alpha = 0.0
            try:
                alpha = float(str(meta.get("ss_network_alpha", "")).strip())
            except Exception:
                alpha = 0.0
            if alpha <= 0.0:
                alpha_keys = [k for k in keys if k.endswith(".alpha")]
                if alpha_keys:
                    try:
                        arr = f.get_tensor(alpha_keys[0])
                        alpha = float(arr.reshape(-1)[0].item())
                    except Exception:
                        alpha = 0.0
            if alpha <= 0.0:
                alpha = float(rank)

            arch = ""
            arch_text = " ".join(
                str(meta.get(k, "") or "").lower()
                for k in ("modelspec.architecture", "ss_base_model_version")
            )
            if "xl" in arch_text:
                arch = "sdxl"
            elif "stable-diffusion-v1" in arch_text or "sd_v1" in arch_text or "sd1" in arch_text:
                arch = "sd15"
            title = str(meta.get("modelspec.title", "") or "")
            return {
                "path": str(p),
                "rank": int(rank),
                "alpha": float(alpha),
                "arch": arch,
                "pairs": len(down_bases),
                "title": title,
            }
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"无法读取 LoRA 文件：{exc}") from exc


def _read_model_keys(model_path: str | Path) -> list[str]:
    path = Path(model_path)
    if path.suffix.lower() == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            return list(f.keys())
    import torch

    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("state_dict"), dict):
        ckpt = ckpt["state_dict"]
    if not isinstance(ckpt, dict):
        raise ValueError("无法解析底模文件")
    keys = list(ckpt.keys())
    del ckpt
    return keys


def detect_arch(model_path: str | Path) -> str:
    """返回 'sdxl' 或 'sd15'；识别不了时抛出 ValueError。"""
    path = Path(model_path or "")
    if not path.exists():
        raise FileNotFoundError(f"找不到底模：{path}")
    if path.is_dir():
        mi = path / "model_index.json"
        unet_cfg = path / "unet" / "config.json"
        if mi.is_file():
            try:
                info = json.loads(mi.read_text(encoding="utf-8"))
                cls = str(info.get("_class_name", ""))
                if "StableDiffusionXL" in cls:
                    return "sdxl"
                if "StableDiffusion" in cls:
                    if unet_cfg.is_file():
                        cfg = json.loads(unet_cfg.read_text(encoding="utf-8"))
                        if int(cfg.get("cross_attention_dim", 768) or 768) >= 2048 or cfg.get("addition_embed_type"):
                            return "sdxl"
                    return "sd15"
            except Exception:
                pass
        if unet_cfg.is_file():
            cfg = json.loads(unet_cfg.read_text(encoding="utf-8"))
            if int(cfg.get("cross_attention_dim", 768) or 768) >= 2048 or cfg.get("addition_embed_type"):
                return "sdxl"
            return "sd15"
        raise ValueError("这个文件夹里没有可用的 diffusers 模型（缺少 model_index.json / unet）")

    keys = _read_model_keys(path)
    if not keys:
        raise ValueError("底模文件是空的")
    for k in keys:
        if (
            k.startswith(("conditioner.embedders.1", "text_encoder_2.", "model.diffusion_model.label_emb.0.0", "label_emb.0.0"))
            or "add_embedding.linear_1" in k
        ):
            return "sdxl"
    for k in keys:
        if (
            k.startswith(("model.diffusion_model.", "cond_stage_model.", "first_stage_model.", "input_blocks.", "down_blocks."))
            or k in ("conv_in.weight", "time_embed.0.weight")
        ):
            return "sd15"
    raise ValueError("无法识别这个底模：目前支持 SDXL 与 SD 1.5 的 .safetensors / .ckpt 或 diffusers 文件夹")


def scan_dataset(dataset_dir: str | Path, trigger: str = "", class_word: str = "") -> list[dict]:
    root = Path(dataset_dir or "")
    if not root.is_dir():
        return []
    items: list[dict] = []
    for cur_dir, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "cache", "_cache"))
        for fn in sorted(files):
            if fn.startswith("."):
                continue
            ext = os.path.splitext(fn)[1].lower()
            if ext not in IMAGE_EXTS:
                continue
            full = Path(cur_dir) / fn
            rel = os.path.relpath(full, root).replace("\\", "/")
            cap_path = full.with_suffix(".txt")
            has_caption = cap_path.is_file()
            raw = ""
            if has_caption:
                try:
                    raw = cap_path.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    raw = ""
            items.append(
                {
                    "path": str(full),
                    "rel": rel,
                    "caption_file": str(cap_path) if has_caption else "",
                    "has_caption": has_caption,
                    "raw_caption": normalize_caption(raw),
                    "caption": compose_caption(raw, trigger, class_word),
                }
            )
    items.sort(key=lambda x: x["rel"].lower())
    return items