# -*- coding: utf-8 -*-
"""Lora 训练器 · 训练工作进程

在独立子进程中运行，负责：
  · 扫描图片与同名 .txt 标注，生成最终训练文本
  · 使用 VAE / CLIP 预计算潜变量和文本向量并缓存
  · 给 UNet 注意力层注入 LoRA，执行标准扩散噪声预测训练
  · 导出 kohya 格式 safetensors（兼容 ComfyUI / WebUI / diffusers / 猫娘生成器）
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import traceback
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path


from common import (
    APP_NAME,
    APP_VERSION,
    app_root,
    bucket_for_image,
    compose_caption,
    detect_arch,
    normalize_caption,
    now_text,
    open_rgb,
    read_lora_info,
    resources_dir,
    safe_filename,
    scan_dataset,
    write_json_atomic,
)

PREP_VERSION = 5
TARGET_MODULES = ["to_q", "to_k", "to_v", "to_out.0"]
LORA_MARKER = ".lora_down.weight"
LORA_UP_MARKER = ".lora_up.weight"


# ---------------------------------------------------------------------------
# 事件与日志
# ---------------------------------------------------------------------------
class Events:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "events.jsonl"
        self.path.write_text("", encoding="utf-8")
        for stale in ("error.log",):
            try:
                (self.run_dir / stale).unlink()
            except OSError:
                pass

    def emit(self, typ: str, **data) -> None:
        payload = {"type": typ, "ts": time.time()}
        payload.update(data)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            f.flush()

    def log(self, level: str, text: str) -> None:
        line = f"[{now_text()}] {text}"
        try:
            print(line, flush=True)
        except Exception:
            pass
        self.emit("log", level=level, text=text)


class StopRequested(Exception):
    pass


def _read_control(run_dir: Path) -> dict:
    p = run_dir / "control.json"
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def check_control(run_dir: Path, events: Events | None = None) -> None:
    ctrl = _read_control(run_dir)
    if ctrl.get("stop"):
        raise StopRequested()
    if not ctrl.get("pause"):
        return
    if events is not None:
        events.emit("status", stage="paused", text="训练已暂停")
        events.log("warn", "训练已暂停，点击「继续训练」恢复。")
    while True:
        time.sleep(0.3)
        ctrl = _read_control(run_dir)
        if ctrl.get("stop"):
            raise StopRequested()
        if not ctrl.get("pause"):
            if events is not None:
                events.emit("status", stage="running", text="正在训练")
                events.log("info", "继续训练。")
            return


def friendly_error(exc: BaseException) -> str:
    msg = str(exc) or exc.__class__.__name__
    low = msg.lower()
    if "out of memory" in low or "alloc" in low and "memory" in low:
        return "显存不足：请把批大小设为 1、开启「低显存模式」，或降低分辨率后重试。"
    if isinstance(exc, FileNotFoundError):
        return f"找不到文件：{msg}"
    if "no such file" in low or "couldn't find" in low:
        return f"缺少文件：{msg}"
    if "nan" in low or "infinite" in low:
        return f"训练数值异常：{msg}"
    if "unsupported" in low or "not implemented" in low or "does not have a device" in low:
        return f"显卡算子不支持：{msg}。请尝试降低分辨率或更新显卡驱动。"
    return msg


# ---------------------------------------------------------------------------
# 模型加载与 DirectML 兼容补丁
# ---------------------------------------------------------------------------
def _patch_dml_norms(torch, module):
    """把 GroupNorm / LayerNorm 换成基础算子实现。

    torch-directml 0.2.5 在 fp16 下对 256 个归一化层的原生反向传播会触发崩溃，
    用 mean / rsqrt 等基础算子改写后，前向结果等价且反向完全可导。
    """

    class DMLGroupNorm(torch.nn.Module):
        def __init__(self, old):
            super().__init__()
            self.num_groups = old.num_groups
            self.num_channels = old.num_channels
            self.eps = old.eps
            self.affine = old.affine
            self.weight = old.weight
            self.bias = old.bias

        def forward(self, x):
            n, c = x.shape[0], x.shape[1]
            xf = x.reshape(n, self.num_groups, -1)
            mean = xf.mean(dim=-1, keepdim=True)
            xc = xf - mean
            var = (xc * xc).mean(dim=-1, keepdim=True)
            xn = xc * torch.rsqrt(var + self.eps)
            y = xn.reshape(n, c, *x.shape[2:])
            if self.weight is not None:
                shp = (1, c) + (1,) * (x.dim() - 2)
                y = y * self.weight.reshape(shp) + self.bias.reshape(shp)
            return y

    class DMLLayerNorm(torch.nn.Module):
        def __init__(self, old):
            super().__init__()
            self.normalized_shape = tuple(old.normalized_shape)
            self.eps = old.eps
            self.weight = old.weight
            self.bias = old.bias

        def forward(self, x):
            dims = tuple(range(-len(self.normalized_shape), 0))
            mean = x.mean(dim=dims, keepdim=True)
            xc = x - mean
            var = (xc * xc).mean(dim=dims, keepdim=True)
            y = xc * torch.rsqrt(var + self.eps)
            if self.weight is not None:
                y = y * self.weight + self.bias
            return y

    def walk(mod):
        count = 0
        for name, child in list(mod.named_children()):
            tn = type(child).__name__
            if tn == "GroupNorm":
                setattr(mod, name, DMLGroupNorm(child))
                count += 1
            elif tn == "LayerNorm":
                setattr(mod, name, DMLLayerNorm(child))
                count += 1
            else:
                count += walk(child)
        return count

    return walk(module)


def load_pipeline(model_path: str, arch: str, dtype):
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

    res = resources_dir()
    cfg_dir = res / ("sdxl_config" if arch == "sdxl" else "sd15_config")
    pipe_cls = StableDiffusionXLPipeline if arch == "sdxl" else StableDiffusionPipeline
    extra = {}
    if arch == "sd15":
        extra.update(safety_checker=None, requires_safety_checker=False)

    if os.path.isdir(model_path):
        kw = dict(torch_dtype=dtype, local_files_only=True, **extra)
        try:
            return pipe_cls.from_pretrained(model_path, **kw)
        except Exception as first:
            try:
                return pipe_cls.from_pretrained(model_path, variant="fp16", **kw)
            except Exception:
                raise first

    if not cfg_dir.is_dir():
        raise FileNotFoundError(f"缺少内置模型配置：{cfg_dir}")
    kw = dict(config=str(cfg_dir), torch_dtype=dtype, local_files_only=True, **extra)
    try:
        return pipe_cls.from_single_file(model_path, **kw)
    except TypeError:
        kw.pop("safety_checker", None)
        kw.pop("requires_safety_checker", None)
        return pipe_cls.from_single_file(model_path, **kw)


def _resolve_device():
    import torch

    try:
        import torch_directml

        if torch_directml.is_available():
            dml = torch_directml.device()
            name = str(torch_directml.device_name(0)).replace("\x00", "").strip()
            return "dml", dml, name
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            return "cuda", torch.device("cuda"), torch.cuda.get_device_name(0)
    except Exception:
        pass
    raise RuntimeError("没有检测到可用的显卡加速后端（DirectML / CUDA）")


def _move_for_cache(pipe, arch: str, device):
    """把预处理需要的 VAE / 文本编码器搬到设备上；VAE 始终用 fp32 防止溢出成 NaN。"""
    import torch

    vae = pipe.vae.float().to(device).eval()
    if arch == "sdxl":
        te1 = pipe.text_encoder.to(device).eval()
        te2 = pipe.text_encoder_2.to(device).eval()
        tok1, tok2 = pipe.tokenizer, pipe.tokenizer_2
        return vae, (te1, te2), (tok1, tok2)
    te = pipe.text_encoder.to(device).eval()
    tok = pipe.tokenizer
    return vae, (te,), (tok,)


def _encode_caption(arch: str, encoders, tokenizers, caption: str, device):
    import torch

    with torch.no_grad():
        if arch == "sdxl":
            te1, te2 = encoders
            tok1, tok2 = tokenizers
            e1 = tok1(caption, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
            e2 = tok2(caption, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
            ids1 = e1.input_ids.to(device)
            ids2 = e2.input_ids.to(device)
            o1 = te1(ids1, output_hidden_states=True)
            o2 = te2(ids2, output_hidden_states=True)
            pe = torch.cat([o1.hidden_states[-2], o2.hidden_states[-2]], dim=-1)
            pooled = o2[0]
            pe = pe.detach().to("cpu", dtype=torch.float16).contiguous()
            pooled = pooled.detach().to("cpu", dtype=torch.float16).contiguous()
            return pe, pooled
        (te,) = encoders
        (tok,) = tokenizers
        enc = tok(caption, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        out = te(enc.input_ids.to(device), output_hidden_states=True)
        pe = out.hidden_states[-2].detach().to("cpu", dtype=torch.float16).contiguous()
        return pe, None


def _image_to_tensor(path: str | Path, bucket, device):
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    if isinstance(bucket, int):
        bw = bh = int(bucket)
    else:
        bw, bh = int(bucket[0]), int(bucket[1])
    im = open_rgb(path)
    # 分桶尺寸与原图宽高比一致，这里只做极小幅度的边缘裁切，不再统一裁成正方形。
    im = ImageOps.fit(im, (bw, bh), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return x.to(device, dtype=torch.float32)


def _model_signature(model_path: str) -> str:
    p = Path(model_path)
    try:
        if p.is_dir():
            total = 0
            newest = 0
            count = 0
            for cur, _dirs, files in os.walk(p):
                for fn in files:
                    try:
                        st = os.stat(os.path.join(cur, fn))
                        total += st.st_size
                        newest = max(newest, int(st.st_mtime_ns))
                        count += 1
                    except OSError:
                        pass
            raw = f"dir|{p.resolve()}|{count}|{total}|{newest}"
        else:
            st = p.stat()
            raw = f"file|{p.resolve()}|{st.st_size}|{st.st_mtime_ns}"
    except OSError:
        raw = str(p)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _cache_plan(cfg: dict, arch: str, items: list[dict]):
    resolution = int(cfg["resolution"])
    model_sig = _model_signature(cfg["model_path"])
    cache_dir = Path(cfg["app_data"]) / "cache" / f"v{PREP_VERSION}_{arch}_{resolution}_{model_sig}"
    item_dir = cache_dir / "items"
    item_dir.mkdir(parents=True, exist_ok=True)
    planned = []
    for idx, it in enumerate(items):
        try:
            st = os.stat(it["path"])
            stat_sig = f"{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            stat_sig = "-"
        bw, bh = bucket_for_image(it["path"], resolution)
        raw = f"v{PREP_VERSION}|bucket|{it['rel']}|{stat_sig}|{it['caption']}|{arch}|{resolution}|{bw}x{bh}"
        key = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]
        planned.append(
            {
                **it,
                "idx": idx,
                "key": key,
                "cache_file": str(item_dir / f"{key}.pt"),
                "bucket_w": int(bw),
                "bucket_h": int(bh),
            }
        )
    return planned, cache_dir


# ---------------------------------------------------------------------------
# 预处理、训练、导出
# ---------------------------------------------------------------------------
def _preprocess(cfg: dict, arch: str, planned: list[dict], device, dev_kind: str, events: Events):
    import torch

    missing = [p for p in planned if not os.path.isfile(p["cache_file"])]
    cached_count = len(planned) - len(missing)
    t0 = time.time()
    if not missing:
        events.emit("status", stage="preprocess", text="读取训练缓存")
        events.log("info", f"复用训练缓存：{cached_count} 张图片的潜变量与文本向量已就绪。")
        return {"encoded": 0, "reused": cached_count, "seconds": 0.0}

    events.emit("status", stage="preprocess", text="预处理图片")
    events.log(
        "info",
        f"开始预处理：共 {len(planned)} 张，需要编码 {len(missing)} 张，复用缓存 {cached_count} 张。",
    )
    events.log("info", "正在加载 VAE 与文本编码器…")
    dtype = torch.float16 if dev_kind in ("dml", "cuda") else torch.float32
    pipe = load_pipeline(cfg["model_path"], arch, dtype)
    vae, encoders, tokenizers = _move_for_cache(pipe, arch, device)
    del pipe
    gc.collect()

    resolution = int(cfg["resolution"])
    scaling = float(vae.config.scaling_factor)
    text_cache: dict[str, tuple] = {}
    encoded = 0
    try:
        for i, item in enumerate(missing, 1):
            check_control(Path(cfg["run_dir"]), events)
            events.emit(
                "prep",
                done=i - 1,
                total=len(missing),
                text=f"正在编码图片 {i}/{len(missing)}：{item['rel']}",
            )
            bw = int(item.get("bucket_w") or resolution)
            bh = int(item.get("bucket_h") or resolution)
            x = _image_to_tensor(item["path"], (bw, bh), device)
            with torch.no_grad():
                latent = vae.encode(x).latent_dist.mode() * scaling
            latent_cpu = latent.detach().to("cpu", dtype=torch.float16).contiguous()
            del x, latent
            if not bool(torch.isfinite(latent_cpu.float()).all()):
                raise RuntimeError(
                    f"图片「{item['rel']}」编码后出现 NaN。请确认它是正常图片，或尝试降低分辨率后重试。"
                )

            cap = item["caption"]
            if cap not in text_cache:
                text_cache[cap] = _encode_caption(arch, encoders, tokenizers, cap, device)
            pe, pooled = text_cache[cap]
            payload = {
                "latent": latent_cpu,
                "prompt_embeds": pe,
                "pooled": pooled,
                "caption": cap,
                "rel": item["rel"],
                "bucket_w": bw,
                "bucket_h": bh,
            }
            tmp = item["cache_file"] + ".tmp"
            torch.save(payload, tmp)
            os.replace(tmp, item["cache_file"])
            encoded += 1
            events.emit(
                "prep",
                done=i,
                total=len(missing),
                text=f"已编码 {i}/{len(missing)}：{item['rel']}",
            )
            events.log(
                "info",
                f"已编码 {i}/{len(missing)}：{item['rel']}  ·  {bw}×{bh}  ·  {cap or '（空标注）'}",
            )
    finally:
        del vae, encoders, tokenizers
        gc.collect()
        if dev_kind == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    secs = time.time() - t0
    events.emit("prep", done=len(missing), total=len(missing), text="图片预处理完成")
    events.log("info", f"预处理完成：编码 {encoded} 张，复用 {cached_count} 张，用时 {secs:.1f} 秒。")
    return {"encoded": encoded, "reused": cached_count, "seconds": secs}


def _load_samples(planned: list[dict], arch: str, device, events: Events):
    import torch

    samples = []
    for item in planned:
        payload = torch.load(item["cache_file"], map_location="cpu", weights_only=True)
        # 潜变量留在 CPU，每步按需处理随机翻转后再搬到设备：
        # 一方面省显存，另一方面避开 torch-directml 上 flip 会触发的原生崩溃。
        latent = payload["latent"].squeeze(0).to(dtype=torch.float16).contiguous()
        pe = payload["prompt_embeds"].squeeze(0).to(device=device, dtype=torch.float16)
        pooled = payload.get("pooled")
        if arch == "sdxl":
            if pooled is None:
                raise RuntimeError("SDXL 缓存缺少 pooled 文本向量，请清理缓存后重试。")
            pooled = pooled.reshape(-1).to(device=device, dtype=torch.float16)
        bw = int(payload.get("bucket_w") or 0)
        bh = int(payload.get("bucket_h") or 0)
        if not bw or not bh:
            bw = int(latent.shape[-1]) * 8
            bh = int(latent.shape[-2]) * 8
        samples.append(
            {
                "latent": latent,
                "prompt_embeds": pe,
                "pooled": pooled,
                "caption": payload.get("caption", item["caption"]),
                "rel": item["rel"],
                "bucket_w": bw,
                "bucket_h": bh,
            }
        )
    return samples


def _bucket_chunks(samples: list[dict], order: list[int], batch_size: int) -> list[list[int]]:
    """把随机打乱后的样本索引按桶分组，保证每个前向批次内图片尺寸一致。"""
    bs = max(1, int(batch_size))
    by_bucket: dict[tuple[int, int], list[int]] = {}
    for idx in order:
        s = samples[idx]
        key = (int(s.get("bucket_w") or 0), int(s.get("bucket_h") or 0))
        by_bucket.setdefault(key, []).append(idx)
    chunks: list[list[int]] = []
    for idxs in by_bucket.values():
        for i in range(0, len(idxs), bs):
            chunks.append(idxs[i : i + bs])
    return chunks


def _kohya_lora_parts(peft_key: str) -> tuple[str, str] | None:
    """把 PEFT 状态键映射为 kohya 权重基名和对应后缀（lora_down / lora_up）。"""
    k = str(peft_key)
    for prefix in ("base_model.model.", "base_model."):
        if k.startswith(prefix):
            k = k[len(prefix):]
    if k.startswith("unet."):
        k = k[len("unet."):]
    if k.endswith(".lora_A.weight"):
        mod = k[: -len(".lora_A.weight")]
        return "lora_unet_" + mod.replace(".", "_"), LORA_MARKER
    if k.endswith(".lora_B.weight"):
        mod = k[: -len(".lora_B.weight")]
        return "lora_unet_" + mod.replace(".", "_"), LORA_UP_MARKER
    return None


def _load_existing_lora(model, resume_path: str | Path, arch: str, rank: int, alpha: float, info: dict | None = None) -> dict:
    """把已经训练好的 kohya 格式 LoRA 权重载入当前 PEFT 模型，用于在此基础上继续训练。"""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    path = Path(resume_path)
    info = info or read_lora_info(path)
    if info.get("arch") and info["arch"] != arch:
        other = "SDXL" if info["arch"] == "sdxl" else "SD 1.5"
        cur = "SDXL" if arch == "sdxl" else "SD 1.5"
        raise RuntimeError(f"所选 LoRA 是 {other} 架构，当前底模是 {cur} 架构，无法继续训练。")
    if int(info["rank"]) != int(rank):
        raise RuntimeError(
            f"所选 LoRA 的 Rank 为 {info['rank']}，当前训练参数 Rank 为 {int(rank)}。"
            "请重新点击「继续训练」自动同步后再试。"
        )
    if abs(float(info["alpha"]) - float(alpha)) > max(1e-4, abs(float(alpha)) * 1e-4):
        raise RuntimeError(
            f"所选 LoRA 的 Alpha 为 {float(info['alpha']):g}，当前训练参数 Alpha 为 {float(alpha):g}。"
            "请重新点击「继续训练」自动同步后再试。"
        )

    tensors = load_file(str(path), device="cpu")
    state = get_peft_model_state_dict(model)
    new_state = {}
    missing: list[str] = []
    mismatched: list[str] = []
    expected_bases: set[str] = set()
    for peft_key, ref in state.items():
        parts = _kohya_lora_parts(peft_key)
        if parts is None:
            continue
        base, marker = parts
        expected_bases.add(base)
        file_key = base + marker
        tensor = tensors.get(file_key)
        if tensor is None:
            missing.append(file_key)
            continue
        if tuple(tensor.shape) != tuple(ref.shape):
            mismatched.append(f"{file_key}（文件 {tuple(tensor.shape)}，模型 {tuple(ref.shape)}）")
            continue
        new_state[peft_key] = tensor.to(device=ref.device, dtype=ref.dtype).contiguous()

    if missing or mismatched:
        reasons = []
        if missing:
            reasons.append(f"缺少 {len(missing)} 个权重（如 {missing[0]}）")
        if mismatched:
            reasons.append(f"{len(mismatched)} 个权重形状不匹配（如 {mismatched[0]}）")
        raise RuntimeError(
            "无法载入已有 LoRA："
            + "；".join(reasons)
            + "。请确认该文件由本程序训练导出，并且 Rank / Alpha 与所选文件一致。"
        )

    file_bases = {k[: -len(LORA_MARKER)] for k in tensors if k.endswith(LORA_MARKER)}
    extra = sorted(file_bases - expected_bases)
    if extra:
        raise RuntimeError(
            f"所选 LoRA 包含本程序不支持的模块（共 {len(extra)} 个，如 {extra[0]}），无法完整继续训练。"
            "请选择本程序 outputs 文件夹中训练出来的 LoRA。"
        )
    if not new_state:
        raise RuntimeError("所选 LoRA 里没有可载入的权重。")

    result = set_peft_model_state_dict(model, new_state, adapter_name="default")
    # load_state_dict(strict=False) 会把冻结的底模权重也列为 missing，这里只检查 LoRA 权重
    miss_after = [k for k in (getattr(result, "missing_keys", None) or []) if "lora_" in str(k)]
    unexp_after = list(getattr(result, "unexpected_keys", None) or [])
    if miss_after or unexp_after:
        raise RuntimeError(
            f"载入已有 LoRA 失败：缺失 {len(miss_after)} 个 LoRA 权重，未匹配 {len(unexp_after)} 个权重。"
        )
    return info


def export_lora_kohya(model, out_path: str | Path, cfg: dict, arch: str, extra: dict | None = None) -> str:
    """把 PEFT LoRA 转成 kohya_ss 命名并保存为 safetensors。"""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    rank = int(cfg["rank"])
    alpha = float(cfg["alpha"])
    state = get_peft_model_state_dict(model)
    tensors: dict[str, torch.Tensor] = {}
    skipped = 0
    for key, val in state.items():
        parts = _kohya_lora_parts(key)
        if parts is not None:
            base, marker = parts
            tensors[base + marker] = val.detach().to("cpu", dtype=torch.float32).contiguous()
        else:
            skipped += 1
    if not tensors:
        raise RuntimeError("没有可导出的 LoRA 权重")

    for name in list(tensors.keys()):
        if name.endswith(LORA_MARKER):
            base = name[: -len(LORA_MARKER)]
            if base + LORA_UP_MARKER not in tensors:
                raise RuntimeError(f"LoRA 权重成对检查失败：缺少 {base}{LORA_UP_MARKER}")
            tensors[base + ".alpha"] = torch.tensor(alpha, dtype=torch.float32)

    extra = extra or {}
    trigger = normalize_caption(cfg.get("trigger", ""))
    base_name = safe_filename(cfg.get("output_name") or "my_lora")
    meta = {
        "modelspec.sai_model_spec": "1.0.0",
        "modelspec.architecture": "stable-diffusion-xl-v1-base/lora" if arch == "sdxl" else "stable-diffusion-v1/lora",
        "modelspec.implementation": "pt",
        "modelspec.title": base_name,
        "modelspec.trigger_phrase": trigger,
        "modelspec.description": "Trained locally with Lora训练器",
        "modelspec.date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "modelspec.license": "unknown",
        "ss_network_module": "networks.lora",
        "ss_network_dim": str(rank),
        "ss_network_alpha": f"{alpha:g}",
        "ss_base_model_version": "sdxl_base_v1-0" if arch == "sdxl" else "sd_v1",
        "ss_sd_model_name": os.path.basename(os.path.normpath(str(cfg.get("model_path", "")))),
        "ss_num_train_images": str(extra.get("num_images", 0)),
        "ss_epoch": str(extra.get("epoch", 0)),
        "ss_learning_rate": str(cfg.get("lr", "")),
        "ss_resolution": f"({int(cfg['resolution'])}, {int(cfg['resolution'])})",
        "ss_tag_frequency": json.dumps(extra.get("tag_freq", {}), ensure_ascii=False),
        "ss_training_finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if extra.get("resume_lora"):
        meta["ss_resumed_from"] = os.path.basename(str(extra["resume_lora"]))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    save_file(tensors, str(tmp), metadata=meta)
    os.replace(tmp, out_path)
    return str(out_path)


def _tag_frequency(captions: list[str]) -> dict:
    freq: dict[str, int] = {}
    for cap in captions:
        for tok in [t.strip() for t in (cap or "").split(",") if t.strip()]:
            freq[tok] = freq.get(tok, 0) + 1
    return {"dataset": dict(sorted(freq.items(), key=lambda kv: (-kv[1], kv[0].lower())))}


def _friendly_torch_exception(exc: BaseException) -> BaseException:
    """把底层偶发的编码异常翻译成能看懂的报错。"""
    if isinstance(exc, UnicodeDecodeError):
        return RuntimeError("DirectML 底层算子执行失败（编码异常）。请尝试降低分辨率或关闭随机翻转后重试。")
    return exc


def _resolve_arch(cfg: dict) -> str:
    want = str(cfg.get("model_arch") or "auto").strip().lower()
    if want in ("sdxl", "sd15"):
        return want
    return detect_arch(cfg["model_path"])


def train(config: dict, events: Events) -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*not currently supported on the DML backend.*")
    warnings.filterwarnings("ignore", message=".*UserWarning.*")
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    run_dir = Path(config["run_dir"])
    events.emit("status", stage="preparing", text="准备训练…")
    torch.manual_seed(int(config.get("seed", 42)) if int(config.get("seed", 42)) >= 0 else random.randint(0, 2**31 - 1))
    random.seed(int(config.get("seed", 42)) if int(config.get("seed", 42)) >= 0 else None)
    try:
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
    except Exception:
        pass

    dev_kind, device, dev_name = _resolve_device()
    arch = _resolve_arch(config)
    arch_label = "SDXL" if arch == "sdxl" else "SD 1.5"
    backend = "DirectML" if dev_kind == "dml" else ("CUDA" if dev_kind == "cuda" else "CPU")
    events.log("info", f"{APP_NAME} v{APP_VERSION} · 设备：{dev_name}（{backend}）")
    events.log("info", f"底模架构：{arch_label} · 底模：{os.path.basename(os.path.normpath(config['model_path']))}")

    resume_lora = str(config.get("resume_lora") or "").strip()
    resume_info = None
    if resume_lora:
        if not os.path.isfile(resume_lora):
            raise RuntimeError(f"找不到要继续训练的 LoRA 文件：{resume_lora}")
        resume_info = read_lora_info(resume_lora)
        if resume_info.get("arch") and resume_info["arch"] != arch:
            other_label = "SDXL" if resume_info["arch"] == "sdxl" else "SD 1.5"
            raise RuntimeError(f"所选 LoRA 是 {other_label} 架构，当前底模是 {arch_label} 架构，无法继续训练。")
        want_rank = int(config["rank"])
        want_alpha = float(config["alpha"])
        if int(resume_info["rank"]) != want_rank:
            raise RuntimeError(
                f"所选 LoRA 的 Rank 为 {resume_info['rank']}，当前训练参数 Rank 为 {want_rank}。"
                "请重新点击「继续训练」自动同步后再试。"
            )
        if abs(float(resume_info["alpha"]) - want_alpha) > max(1e-4, abs(want_alpha) * 1e-4):
            raise RuntimeError(
                f"所选 LoRA 的 Alpha 为 {float(resume_info['alpha']):g}，当前训练参数 Alpha 为 {want_alpha:g}。"
                "请重新点击「继续训练」自动同步后再试。"
            )
        events.log(
            "info",
            f"继续训练：已选择已有 LoRA {os.path.basename(resume_lora)}"
            f"（Rank {resume_info['rank']} / Alpha {float(resume_info['alpha']):g}，共 {resume_info['pairs']} 个模块）。",
        )

    # ---- 数据集扫描 ------------------------------------------------------
    items = scan_dataset(config["dataset_dir"], config.get("trigger", ""), config.get("class_word", ""))
    if not items:
        raise RuntimeError("训练集文件夹里没有找到图片（支持 png / jpg / jpeg / webp / bmp）。")
    n = len(items)
    with_txt = sum(1 for x in items if x["has_caption"])
    events.log("info", f"训练集：{n} 张图片，其中 {with_txt} 张带同名 .txt 标注。")
    for it in items:
        events.log("info", f"  · {it['rel']}  →  {it['caption'] or '（空标注）'}")
    if any(not x["caption"] for x in items):
        events.log("warn", "有图片的最终标注为空：建议填写触发词，或为图片添加同名 .txt 标注。")

    # ---- 预处理缓存 ------------------------------------------------------
    planned, cache_dir = _cache_plan(config, arch, items)
    resolution = int(config["resolution"])
    bucket_plan_counts = Counter((p["bucket_w"], p["bucket_h"]) for p in planned)
    events.log(
        "info",
        f"分桶策略：按原图宽高比自动选择最接近的桶（基准 {resolution}，共 {len(bucket_plan_counts)} 个桶）；"
        "仅做极小幅度的边缘裁切，不改动 pictures 原图。",
    )
    for (bw, bh), cnt in sorted(
        bucket_plan_counts.items(), key=lambda kv: (-kv[1], -kv[0][0] * kv[0][1], kv[0][0])
    ):
        events.log("info", f"  · {bw}×{bh} 桶：{cnt} 张")
    prep_stats = _preprocess(config, arch, planned, device, dev_kind, events)
    check_control(run_dir, events)

    # ---- 加载 UNet 并注入 LoRA ------------------------------------------
    events.emit("status", stage="loading", text="加载训练模型")
    events.log("info", f"正在加载训练模型（{arch_label} · fp16 · {backend}）…")
    t_load = time.time()
    dtype = torch.float16 if dev_kind in ("dml", "cuda") else torch.float32
    pipe = load_pipeline(config["model_path"], arch, dtype)
    sched_cfg = dict(pipe.scheduler.config)
    unet = pipe.unet.to(dtype=dtype)
    del pipe
    gc.collect()

    norm_count = 0
    if dev_kind == "dml":
        norm_count = _patch_dml_norms(torch, unet)
    rank = int(config["rank"])
    alpha = float(config["alpha"])
    lcfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=TARGET_MODULES,
        init_lora_weights=True,
    )
    unet = get_peft_model(unet, lcfg)
    if resume_lora and resume_info is not None:
        events.log("info", f"正在载入已有 LoRA 权重：{os.path.basename(resume_lora)} …")
        _load_existing_lora(unet, resume_lora, arch, rank, alpha, resume_info)
        events.log(
            "ok",
            f"已在已有 LoRA 基础上继续训练：已载入 {resume_info['pairs']} 个模块"
            f"（Rank {resume_info['rank']} / Alpha {float(resume_info['alpha']):g}），不会从零重训。",
        )
    if config.get("low_vram", True):
        unet.enable_gradient_checkpointing()
    unet.to(device)
    unet.train()
    # 注意：DirectML 的 .to(device) 会重建 Parameter 对象，必须在迁移设备之后再收集可训练参数，
    # 否则优化器拿到的是旧的 CPU 参数引用，训练多步后 LoRA 权重仍不会变化。
    trainable = [(n_, p) for n_, p in unet.named_parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for _, p in trainable)
    total_count = sum(p.numel() for p in unet.parameters())
    events.log(
        "info",
        f"LoRA 已注入 UNet 注意力层：rank={rank}，alpha={alpha:g}，可训练参数 {trainable_count:,} / {total_count:,}"
        f"（{trainable_count / max(1, total_count) * 100:.2f}%）",
    )
    if dev_kind == "dml":
        events.log("info", f"DirectML 兼容补丁：已替换 {norm_count} 个归一化层。")
    if config.get("low_vram", True):
        events.log("info", "已开启低显存模式（梯度检查点）。")
    events.log("info", f"模型加载完成，用时 {time.time() - t_load:.1f} 秒。")

    # ---- 训练准备 --------------------------------------------------------
    samples = _load_samples(planned, arch, device, events)
    batch_size = max(1, int(config.get("batch_size", 1)))
    grad_accum = max(1, int(config.get("grad_accum", 1)))
    epochs = max(1, int(config["epochs"]))
    lr = float(config["lr"])
    save_every = int(config.get("save_every", 0) or 0)
    flip = bool(config.get("flip", True))
    seed = int(config.get("seed", 42))
    if seed < 0:
        seed = random.randint(0, 2**31 - 1)

    bucket_counts = Counter((int(s["bucket_w"]), int(s["bucket_h"])) for s in samples)
    chunks_per_epoch = sum(math.ceil(cnt / batch_size) for cnt in bucket_counts.values())
    steps_per_epoch = math.ceil(chunks_per_epoch / grad_accum)
    total_steps = steps_per_epoch * epochs
    bucket_summary = [
        {"width": bw, "height": bh, "images": cnt}
        for (bw, bh), cnt in sorted(
            bucket_counts.items(), key=lambda kv: (-kv[1], -kv[0][0] * kv[0][1], kv[0][0])
        )
    ]
    events.emit(
        "plan",
        total_steps=total_steps,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        images=n,
        arch=arch,
        arch_label=arch_label,
        resolution=resolution,
        buckets=bucket_summary,
        rank=rank,
        alpha=alpha,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        device=dev_name,
        backend=backend,
        resume_lora=resume_lora,
        cached_encoded=prep_stats["encoded"],
        cached_reused=prep_stats["reused"],
    )

    samples_per_step = batch_size * grad_accum
    effective_batch = samples_per_step
    events.log(
        "info",
        f"训练计划：{n} 张图 × {epochs} 轮 · 分桶基准 {resolution}（{len(bucket_counts)} 个桶） · "
        f"批大小 {batch_size} × 累积 {grad_accum}"
        f"（等效批 {effective_batch}）· 共 {total_steps} 步 · 学习率 {lr:g}",
    )

    opt = torch.optim.AdamW(
        [p for _, p in trainable],
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        foreach=False,
    )
    warmup = max(1, int(total_steps * 0.05)) if total_steps > 10 else 0

    def lr_lambda(step_idx: int) -> float:
        if warmup and step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        span = max(1, total_steps - warmup)
        prog = min(1.0, max(0.0, (step_idx - warmup) / float(span)))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    from diffusers import DDPMScheduler

    ddpm = DDPMScheduler.from_config(sched_cfg)
    alphas_cumprod = ddpm.alphas_cumprod.detach().float().cpu()
    sqrt_alpha = alphas_cumprod.sqrt()
    sqrt_one_minus = (1.0 - alphas_cumprod).sqrt()
    num_train_timesteps = len(alphas_cumprod)

    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)
    py_rng = random.Random(seed)
    loss_scale = 64.0 if dev_kind in ("dml", "cuda") else 1.0
    tag_freq = _tag_frequency([s["caption"] for s in samples])
    extra_meta = {
        "num_images": n,
        "tag_freq": tag_freq,
        "resume_lora": os.path.basename(resume_lora) if resume_lora else "",
    }

    step = 0
    loss_ema = None
    loss_running = 0.0
    t_start = time.time()
    latest_lr = lr
    events.emit("status", stage="running", text="正在训练")
    events.log("info", "开始训练。")

    def build_batch(chunk, gen):
        lat_list, enc_list, pool_list = [], [], []
        first = samples[chunk[0]]
        bw = int(first.get("bucket_w") or resolution)
        bh = int(first.get("bucket_h") or resolution)
        for idx in chunk:
            s = samples[idx]
            if int(s.get("bucket_w") or resolution) != bw or int(s.get("bucket_h") or resolution) != bh:
                raise RuntimeError("分桶批处理异常：同一批图片的尺寸不一致。")
            lat = s["latent"]
            if flip and py_rng.random() < 0.5:
                lat = torch.flip(lat, dims=[-1])
            lat_list.append(lat)
            enc_list.append(s["prompt_embeds"])
            if arch == "sdxl":
                pool_list.append(s["pooled"])
        lat_cpu = torch.stack(lat_list, dim=0).to(torch.float32).contiguous()
        b = lat_cpu.shape[0]
        encs = torch.stack(enc_list, dim=0).to(device=device, dtype=torch.float16).contiguous()
        pooled = (
            torch.stack(pool_list, dim=0).to(device=device, dtype=torch.float16).contiguous()
            if arch == "sdxl"
            else None
        )
        noise_cpu = torch.randn(lat_cpu.shape, generator=gen, dtype=torch.float32)
        t_cpu = torch.randint(0, num_train_timesteps, (b,), generator=gen, dtype=torch.int64)
        a = sqrt_alpha[t_cpu].view(b, 1, 1, 1)
        s_ = sqrt_one_minus[t_cpu].view(b, 1, 1, 1)
        noisy_cpu = (a * lat_cpu + s_ * noise_cpu).clamp(-8.0, 8.0).to(torch.float16)
        noise = noise_cpu.to(device)
        noisy = noisy_cpu.to(device)
        timesteps = t_cpu.to(device)
        return noisy, timesteps, noise, encs, pooled, b, bw, bh

    def forward_step(noisy, timesteps, encs, pooled, b, bw, bh):
        kw = {"encoder_hidden_states": encs}
        if arch == "sdxl":
            # SDXL time_ids 顺序为 (原高, 原宽, 裁切顶, 裁切左, 目标高, 目标宽)，按各自分桶尺寸填写
            time_ids = torch.tensor(
                [[bh, bw, 0, 0, bh, bw]] * b,
                dtype=torch.float16,
                device=device,
            )
            kw["added_cond_kwargs"] = {"text_embeds": pooled, "time_ids": time_ids}
        return unet(noisy, timesteps, **kw).sample

    stopped = False
    try:
        for epoch in range(epochs):
            order = torch.randperm(n, generator=rng).tolist()
            chunks = _bucket_chunks(samples, order, batch_size)
            py_rng.shuffle(chunks)
            if len(chunks) != chunks_per_epoch:
                raise RuntimeError(f"分桶批次数异常：预期 {chunks_per_epoch}，实际 {len(chunks)}。")
            for ep_step in range(steps_per_epoch):
                check_control(run_dir, events)
                opt.zero_grad(set_to_none=True)
                group = chunks[ep_step * grad_accum : (ep_step + 1) * grad_accum]
                step_losses = []
                for chunk in group:
                    noisy, timesteps, noise, encs, pooled, b, bw, bh = build_batch(chunk, rng)
                    out = forward_step(noisy, timesteps, encs, pooled, b, bw, bh)
                    loss = F.mse_loss(out.float(), noise.float())
                    if not bool(torch.isfinite(loss.detach()).item()):
                        raise RuntimeError("Loss 变成 NaN，训练已中止。请降低学习率（如 5e-5）后重试。")
                    step_losses.append(float(loss.detach().cpu().item()))
                    (loss * (loss_scale / float(len(group)))).backward()

                # 还原 loss scale 并手动做梯度裁剪（DirectML 对 clip_grad_norm_ 支持不完整）
                total_sq = None
                for _, p in trainable:
                    if p.grad is not None:
                        p.grad = p.grad / loss_scale
                        sq = (p.grad.float() * p.grad.float()).sum()
                        total_sq = sq if total_sq is None else total_sq + sq
                if total_sq is not None:
                    norm_val = float(torch.sqrt(total_sq).detach().cpu().item())
                    if norm_val > 1.0 and math.isfinite(norm_val):
                        coef = 1.0 / (norm_val + 1e-6)
                        for _, p in trainable:
                            if p.grad is not None:
                                p.grad = p.grad * coef
                opt.step()
                sched.step()

                step += 1
                raw_loss = sum(step_losses) / max(1, len(step_losses))
                loss_running += raw_loss
                loss_ema = raw_loss if loss_ema is None else (0.9 * loss_ema + 0.1 * raw_loss)
                avg_loss = loss_running / step
                latest_lr = float(opt.param_groups[0]["lr"])
                elapsed = time.time() - t_start
                eta = elapsed / max(1, step) * max(0, total_steps - step)
                events.emit(
                    "progress",
                    step=step,
                    total_steps=total_steps,
                    epoch=epoch + 1,
                    epochs=epochs,
                    step_in_epoch=ep_step + 1,
                    steps_per_epoch=steps_per_epoch,
                    loss=raw_loss,
                    loss_ema=loss_ema,
                    avg_loss=avg_loss,
                    lr=latest_lr,
                    elapsed=elapsed,
                    eta=eta,
                    sec_per_step=elapsed / max(1, step),
                )
                events.log(
                    "step",
                    f"Epoch {epoch + 1}/{epochs} · Step {step}/{total_steps} · loss {raw_loss:.4f} · "
                    f"lr {latest_lr:.2e} · {elapsed / max(1, step):.2f}s/步",
                )

                if save_every > 0 and ep_step == steps_per_epoch - 1 and epoch + 1 < epochs and (epoch + 1) % save_every == 0:
                    events.emit("status", stage="saving", text="保存阶段 LoRA")
                    ckpt_path = run_dir / "checkpoints" / f"{safe_filename(config.get('output_name'))}_epoch_{epoch + 1:04d}.safetensors"
                    t_save = time.time()
                    export_lora_kohya(unet, ckpt_path, config, arch, {**extra_meta, "epoch": epoch + 1})
                    events.emit("artifact", kind="checkpoint", path=str(ckpt_path), epoch=epoch + 1, size=os.path.getsize(ckpt_path))
                    events.log("ok", f"已保存阶段 LoRA：{ckpt_path.name}（{os.path.getsize(ckpt_path) / 1e6:.1f} MB，{time.time() - t_save:.1f} 秒）")
                    events.emit("status", stage="running", text="正在训练")
    except StopRequested:
        stopped = True
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise _friendly_torch_exception(exc)

    if stopped:
        if step > 0:
            events.emit("status", stage="saving", text="保存中断前的 LoRA")
            try:
                part_path = run_dir / f"{safe_filename(config.get('output_name'))}_interrupted.safetensors"
                export_lora_kohya(unet, part_path, config, arch, {**extra_meta, "epoch": step / max(1, steps_per_epoch)})
                events.emit("artifact", kind="interrupted", path=str(part_path), size=os.path.getsize(part_path))
                events.log("warn", f"训练已停止，已保存中断前的 LoRA：{part_path.name}")
                events.emit("stopped", artifact=str(part_path), step=step, total_steps=total_steps)
            except Exception as exc:
                events.log("err", f"保存中断 LoRA 失败：{exc}")
                events.emit("stopped", message="训练已停止")
        else:
            events.emit("stopped", step=0, total_steps=total_steps)
        return

    # ---- 最终导出 --------------------------------------------------------
    events.emit("status", stage="saving", text="导出最终 LoRA")
    t_save = time.time()
    out_name = safe_filename(config.get("output_name") or "my_lora")
    final_path = run_dir / f"{out_name}.safetensors"
    export_lora_kohya(unet, final_path, config, arch, {**extra_meta, "epoch": epochs})
    size = os.path.getsize(final_path)
    elapsed = time.time() - t_start
    info = {
        "app": f"{APP_NAME} v{APP_VERSION}",
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "artifact": str(final_path),
        "artifact_bytes": size,
        "architecture": arch,
        "architecture_label": arch_label,
        "backend": backend,
        "device": dev_name,
        "total_steps": total_steps,
        "completed_steps": step,
        "epochs": epochs,
        "images": n,
        "resolution": resolution,
        "bucketing": True,
        "buckets": bucket_summary,
        "rank": rank,
        "alpha": alpha,
        "continued_from": resume_lora or "",
        "learning_rate": lr,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "elapsed_seconds": round(elapsed, 2),
        "final_loss": raw_loss,
        "average_loss": loss_running / max(1, step),
        "trainable_parameters": trainable_count,
        "cache": {"encoded": prep_stats["encoded"], "reused": prep_stats["reused"], "dir": str(cache_dir)},
        "config": config,
        "captions": [{"image": s["rel"], "caption": s["caption"]} for s in items],
        "checkpoints": sorted(str(p) for p in (run_dir / "checkpoints").glob("*.safetensors")) if (run_dir / "checkpoints").is_dir() else [],
    }
    write_json_atomic(run_dir / "training_info.json", info)
    events.emit("artifact", kind="final", path=str(final_path), size=size)
    events.log("ok", f"LoRA 已导出：{final_path.name}（{size / 1e6:.1f} MB，保存 {time.time() - t_save:.1f} 秒）")
    events.log("ok", f"训练完成：共 {step} 步，用时 {elapsed:.1f} 秒，平均 Loss {loss_running / max(1, step):.4f}。")
    events.emit("status", stage="done", text="训练完成")
    events.emit("done", artifact=str(final_path), run_dir=str(run_dir), elapsed=elapsed, total_steps=total_steps, size=size)


def worker_main(config_path: str) -> int:
    """训练子进程入口。所有输出写入 run_dir，不依赖控制台。"""
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    run_dir = Path(cfg["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)

    sys.stdout = sys.stderr = open(run_dir / "worker_console.log", "w", encoding="utf-8", buffering=1, errors="replace")
    events = Events(run_dir)
    t0 = time.time()
    try:
        train(cfg, events)
        return 0
    except StopRequested:
        events.emit("status", stage="stopped", text="训练已停止")
        events.emit("stopped", message="训练已停止")
        return 0
    except Exception as exc:
        exc = _friendly_torch_exception(exc)
        tb = traceback.format_exc()
        try:
            (run_dir / "error.log").write_text(tb, encoding="utf-8")
        except Exception:
            pass
        msg = friendly_error(exc)
        events.emit("status", stage="error", text="训练出错")
        events.log("err", f"训练出错：{msg}")
        events.emit("error", text=msg, detail=tb[-4000:], elapsed=time.time() - t0)
        return 1
    finally:
        try:
            events.emit("worker_exit")
        except Exception:
            pass


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: trainer.py <config.json>")
        sys.exit(2)
    sys.exit(worker_main(sys.argv[1]))