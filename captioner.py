# -*- coding: utf-8 -*-
"""Lora 训练器 · 本地自动标注

训练器的预处理流程统一使用 WD14 ONNX Tagger（默认 wd-vit-tagger-v3，CPU 推理）
生成英文标签，不再读取图片元数据里的提示词（下方保留的元数据解析函数仅作备用，
预处理流程不调用）。
模型优先使用随程序内置的 models/wd14_tagger 目录；找不到内置模型时，
才会从 HuggingFace 下载到数据目录的 models/wd14_tagger，之后可完全离线复用。
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

from common import normalize_caption, open_rgb

TAGGER_REPO = "SmilingWolf/wd-vit-tagger-v3"
TAGGER_FILES = ("selected_tags.csv", "model.onnx")
GENERAL_THRESHOLD = 0.35
MAX_TAGS = 32

# WD14 输出标签里形如表情符号的标签不做下划线替换
_KAOMOJIS = {
    "0_0", "(o)_(o)", "+_+", "+_-", "._.", "<|>_<|>", "=_=", ">_<", "3_3", "6_9",
    ">_o", "@_@", "^_^", "o_o", "u_u", "x_x", "|_|", "||_||",
}


class CaptionModelError(RuntimeError):
    """WD14 模型下载或加载失败。"""


def bundled_model_dir() -> Path | None:
    """返回随程序内置的 WD14 模型目录（model.onnx + selected_tags.csv），没有则返回 None。"""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "models" / "wd14_tagger")
    candidates.append(Path(__file__).resolve().parent / "models" / "wd14_tagger")
    seen: set[str] = set()
    for folder in candidates:
        try:
            key = str(folder.resolve()).lower()
        except Exception:
            key = str(folder).lower()
        if key in seen:
            continue
        seen.add(key)
        try:
            model_file = folder / "model.onnx"
            tags_file = folder / "selected_tags.csv"
            if (
                model_file.is_file()
                and tags_file.is_file()
                and model_file.stat().st_size > 1024
                and tags_file.stat().st_size > 1024
            ):
                return folder
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# 图片自带提示词解析
# ---------------------------------------------------------------------------
def _decode_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        raw = value.replace(b"\x00", b"")
        for enc in ("utf-8", "utf-16", "latin-1"):
            try:
                return raw.decode(enc)
            except Exception:
                continue
        return raw.decode("utf-8", errors="ignore")
    return str(value)


def clean_prompt_text(text: str) -> str:
    """把 A1111 parameters 或一段提示词整理成单行英文标注，去掉负面提示词和参数行。"""
    text = _decode_text(text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "")
    if not text.strip():
        return ""
    # 截断到 Negative prompt / Steps 之前
    m = re.search(r"(?i)\bnegative\s+prompt\s*[:：]", text)
    if m:
        text = text[: m.start()]
    lines = []
    for line in text.split("\n"):
        low = line.strip().lower()
        if re.match(r"^(steps|sampler|cfg\s*scale|seed|size|model\s*hash|clip\s*skip|schedule\s*type)\s*[:：]", low):
            break
        lines.append(line.strip())
    text = ", ".join(x for x in lines if x)
    text = re.sub(r"\bBREAK\b", ", ", text)
    # 去掉常见权重写法 (tag:1.2)，保留普通括号标签
    text = re.sub(r"\(([^()]+?)\s*:\s*[0-9]*\.?[0-9]+\)", r"\1", text)
    text = text.replace("：", ",")
    text = re.sub(r"(?:\s*,\s*){2,}", ", ", text)
    text = re.sub(r"\s*,\s*", ", ", text)
    return normalize_caption(text)


def _parse_comfy_prompt(text: str) -> str:
    """解析 ComfyUI 的 API 格式 prompt JSON，取正向 CLIPTextEncode 的文本。"""
    try:
        obj = json.loads(text)
    except Exception:
        return ""
    if not isinstance(obj, dict):
        return ""
    positives: list[str] = []
    others: list[str] = []

    def is_negative(title: str) -> bool:
        low = title.lower()
        return any(k in low for k in ("negative", "neg_", "neg ", "负面", "反向", "负向"))

    def walk(node):
        if isinstance(node, dict):
            class_type = str(node.get("class_type") or "").lower()
            if "cliptextencode" in class_type or "textencode" in class_type or "text_encode" in class_type:
                inputs = node.get("inputs") or {}
                raw = inputs.get("text")
                if isinstance(raw, str) and raw.strip():
                    meta = node.get("_meta") or {}
                    title = str(meta.get("title") or "")
                    (others if is_negative(title) else positives).append(raw.strip())
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(obj)
    pool = positives or others
    if not pool:
        return ""
    # 正向提示词通常是最长的一条；"text, watermark" 这类负向短句会被排除
    return clean_prompt_text(max(pool, key=len))


def _parse_metadata_text(text: str) -> str:
    text = _decode_text(text).strip()
    if not text:
        return ""
    if text.startswith("{"):
        comfy = _parse_comfy_prompt(text)
        if comfy:
            return comfy
        # InvokeAI / 其他 JSON：找常见提示词字段
        try:
            obj = json.loads(text)
        except Exception:
            obj = None
        if isinstance(obj, dict):
            for key in ("prompt", "positive_prompt", "positive", "Prompt"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    parsed = _parse_metadata_text(val)
                    if parsed:
                        return parsed
        # 可能是 ComfyUI workflow（UI 格式），不强行解析，交给模型兜底
        return ""
    if "<" in text and ">" in text and "prompt" not in text.lower():
        # 普通 XML / XMP 且不含提示词关键字，跳过
        return ""
    low = text.lower()
    looks_like_params = (
        "negative prompt" in low
        or re.search(r"(?m)^\s*steps\s*[:：]\s*\d+", text) is not None
        or re.search(r"(?i)\bsteps\s*[:：]\s*\d+", text) is not None
    )
    if looks_like_params:
        return clean_prompt_text(text)
    # 普通的文本块：如果是 XMP 之类的 XML，尝试抽取 description 内容
    if "<" in text and ">" in text:
        m = re.search(r"<dc:description[^>]*>(.*?)</dc:description>", text, re.S | re.I)
        if m:
            inner = re.sub(r"<[^>]+>", " ", m.group(1))
            return clean_prompt_text(inner)
        return ""
    # 其余纯文本（例如 Comment / Description）：太短或无意义就忽略
    if len(text) >= 4:
        return clean_prompt_text(text)
    return ""


def _extract_exif_text(im) -> list[str]:
    texts: list[str] = []
    try:
        exif = im.getexif()
    except Exception:
        return texts
    if not exif:
        return texts
    for tag in (270, 37510, 40092):  # ImageDescription / UserComment / XPComment
        try:
            val = exif.get(tag)
        except Exception:
            continue
        if val is None:
            continue
        if tag == 37510 and isinstance(val, bytes):
            raw = val
            if raw[:8] in (b"ASCII\x00\x00\x00", b"UNICODE\x00"):
                raw = raw[8:]
                try:
                    texts.append(raw.decode("utf-16" if raw[:1] == b"\xff" or "\x00" in raw[:4].decode("latin-1") else "utf-8", errors="ignore"))
                    continue
                except Exception:
                    pass
            texts.append(_decode_text(raw))
        else:
            texts.append(_decode_text(val))
    return texts


def extract_prompt_from_image(path: str | Path) -> str:
    """读取图片自带的生成提示词；没有可识别的提示词时返回空字符串。"""
    try:
        from PIL import Image

        with Image.open(path) as im:
            info = dict(im.info)
            exif_texts = _extract_exif_text(im)
    except Exception:
        return ""

    keys_priority = (
        "parameters",
        "Parameters",
        "sd-metadata",
        "prompt",
        "Prompt",
        "Comment",
        "comment",
        "Description",
        "description",
        "invokeai_metadata",
    )
    candidates: list[str] = []
    for key in keys_priority:
        if key in info:
            candidates.append(_decode_text(info.get(key)))
    candidates.extend(exif_texts)
    # 再扫描其余文本块（如 XMP），只保留看起来包含提示词/生成参数的内容
    preferred = {str(k).lower() for k in keys_priority}
    for key, val in info.items():
        if str(key).lower() in preferred:
            continue
        if isinstance(val, (str, bytes)):
            raw = _decode_text(val)
            low = raw.lower()
            if "negative prompt" in low or "steps:" in low or "steps：" in low:
                candidates.append(raw)

    for raw in candidates:
        parsed = _parse_metadata_text(raw)
        if parsed:
            return parsed
    return ""


# ---------------------------------------------------------------------------
# WD14 ONNX Tagger
# ---------------------------------------------------------------------------
class Wd14Tagger:
    def __init__(
        self,
        model_dir: str | Path,
        repo: str | None = None,
        endpoint: str | None = None,
        threshold: float = GENERAL_THRESHOLD,
        max_tags: int = MAX_TAGS,
        status_cb=None,
    ):
        self.model_dir = Path(model_dir)
        self.repo = repo or os.environ.get("LORA_TAGGER_REPO") or TAGGER_REPO
        self.endpoint = (
            endpoint
            or os.environ.get("LORA_TAGGER_ENDPOINT")
            or os.environ.get("HF_ENDPOINT")
            or "https://huggingface.co"
        ).rstrip("/")
        self.threshold = float(threshold)
        self.max_tags = int(max_tags)
        self.status_cb = status_cb
        self.session = None
        self.tag_names: list[str] = []
        self.general_indices: list[int] = []
        self.target_size = 448

    def _status(self, text: str):
        if self.status_cb:
            try:
                self.status_cb(text)
            except Exception:
                pass

    def model_path(self) -> Path:
        return self.model_dir / "model.onnx"

    def tags_path(self) -> Path:
        return self.model_dir / "selected_tags.csv"

    def is_ready(self) -> bool:
        return self.model_path().is_file() and self.tags_path().is_file()

    def _download(self, url: str, dest: Path, filename: str):
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "LoraTrainer/1.0"})
        last_pct = -1
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as fh:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = int(done * 100 / total)
                        if pct >= last_pct + 2 or pct >= 100:
                            last_pct = pct
                            if filename == "model.onnx":
                                self._status(f"首次使用自动标注：正在下载 WD14 模型… {pct}%")
                            else:
                                self._status(f"首次使用自动标注：正在下载标签表… {pct}%")
            if tmp.stat().st_size < 1024:
                raise OSError("下载的文件为空")
            os.replace(tmp, dest)
        except Exception as exc:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            raise CaptionModelError(
                f"下载自动标注模型失败：{exc}\n"
                f"模型地址：{url}\n"
                "请检查网络连接后重试；也可以手动把 model.onnx 和 selected_tags.csv 放到：\n"
                f"{self.model_dir}"
            ) from exc

    def ensure_files(self):
        if self.is_ready():
            return
        self.model_dir.mkdir(parents=True, exist_ok=True)
        for filename in TAGGER_FILES:
            dest = self.model_dir / filename
            if dest.is_file() and dest.stat().st_size > 1024:
                continue
            url = f"{self.endpoint}/{self.repo}/resolve/main/{filename}?download=true"
            self._download(url, dest, filename)

    def load(self):
        if self.session is not None:
            return
        self.ensure_files()
        self._status("正在加载本地自动标注模型…")
        try:
            import onnxruntime as ort
        except Exception as exc:
            raise CaptionModelError(f"缺少 onnxruntime，无法使用自动标注模型：{exc}") from exc
        try:
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
            self.session = ort.InferenceSession(
                str(self.model_path()), sess_options=so, providers=["CPUExecutionProvider"]
            )
            shape = self.session.get_inputs()[0].shape
            if len(shape) >= 2 and isinstance(shape[1], int) and shape[1] > 0:
                self.target_size = int(shape[1])
            names: list[str] = []
            categories: list[int] = []
            with open(self.tags_path(), "r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    name = str(row.get("name") or "")
                    if name in _KAOMOJIS:
                        display = name
                    else:
                        display = name.replace("_", " ")
                    names.append(display)
                    try:
                        categories.append(int(float(row.get("category") or 0)))
                    except Exception:
                        categories.append(0)
            self.tag_names = names
            self.general_indices = [i for i, c in enumerate(categories) if c == 0]
        except CaptionModelError:
            raise
        except Exception as exc:
            self.session = None
            raise CaptionModelError(f"加载自动标注模型失败：{exc}") from exc

    def predict(self, path: str | Path) -> str:
        self.load()
        try:
            import numpy as np
        except Exception as exc:  # pragma: no cover
            raise CaptionModelError(f"缺少 numpy，无法使用自动标注模型：{exc}") from exc
        im = open_rgb(path)
        max_dim = max(im.size)
        pad_left = (max_dim - im.width) // 2
        pad_top = (max_dim - im.height) // 2
        from PIL import Image

        padded = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
        padded.paste(im, (pad_left, pad_top))
        if max_dim != self.target_size:
            padded = padded.resize((self.target_size, self.target_size), Image.Resampling.BICUBIC)
        arr = np.asarray(padded, dtype=np.float32)[:, :, ::-1]  # RGB -> BGR
        arr = np.expand_dims(arr, axis=0)
        input_name = self.session.get_inputs()[0].name
        output_name = self.session.get_outputs()[0].name
        preds = self.session.run([output_name], {input_name: arr})[0][0]
        scored: list[tuple[str, float]] = []
        for idx in self.general_indices:
            if idx >= len(preds) or idx >= len(self.tag_names):
                continue
            score = float(preds[idx])
            if score >= self.threshold:
                name = self.tag_names[idx].strip()
                if name:
                    scored.append((name, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        tags = [name for name, _score in scored[: self.max_tags]]
        return ", ".join(tags)