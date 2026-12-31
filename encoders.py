"""两个实验共用的向量编码器。模型只读取本地权重。"""

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from prepare_models import MODELS, ROOT


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def read_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def load_model(key, device):
    path = ROOT / MODELS[key].split("/")[-1]
    if not (path / "model.safetensors").is_file():
        raise FileNotFoundError(f"缺少模型，请运行 python prepare_models.py --only {key}")
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    import torch
    from transformers import AutoModel, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前 PyTorch 未检测到 CUDA，可选择 --device cpu")
    if device == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, dtype=dtype, local_files_only=True)
    return model.eval().to(device), tokenizer, path


class SigLIP:
    def __init__(self, device="auto", key="base"):
        self.model, self.tokenizer, path = load_model(key, device)
        from transformers import SiglipImageProcessor

        self.processor = SiglipImageProcessor.from_pretrained(path, local_files_only=True)

    def text(self, texts):
        import torch

        vectors = []
        with torch.inference_mode():
            for group in batches(texts, 64):
                tokens = self.tokenizer(
                    [s.lower() for s in group],
                    padding="max_length",
                    max_length=64,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.model.device)
                features = self.model.get_text_features(**tokens)
                vectors.append(features.float().cpu().numpy())
        return normalize(np.concatenate(vectors))

    def images(self, images):
        import torch

        with torch.inference_mode():
            pixels = self.processor(images=images, return_tensors="pt").pixel_values
            features = self.model.get_image_features(
                pixel_values=pixels.to(self.model.device, dtype=self.model.dtype)
            )
        return normalize(features.float().cpu().numpy())


class E5:
    def __init__(self, device="auto"):
        self.model, self.tokenizer, _ = load_model("e5", device)

    def encode(self, texts, *, query=False):
        import torch

        prefix = "query: " if query else "passage: "
        vectors = []
        with torch.inference_mode():
            for group in batches(texts, 32):
                tokens = self.tokenizer(
                    [prefix + text for text in group],
                    padding=True,
                    max_length=512,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.model.device)
                hidden = self.model(**tokens).last_hidden_state.float()
                mask = tokens.attention_mask.unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
                vectors.append(pooled.cpu().numpy())
        return normalize(np.concatenate(vectors))


class QwenEmbedding:
    def __init__(self, device="auto"):
        self.model, self.tokenizer, _ = load_model("qwen", device)
        self.tokenizer.padding_side = "left"

    def encode(self, texts, *, query=False):
        import torch

        prefix = "Instruct: Retrieve academic passages that answer the research question.\nQuery: "
        vectors = []
        with torch.inference_mode():
            for group in batches(texts, 16):
                tokens = self.tokenizer(
                    [prefix + s for s in group] if query else group,
                    padding=True,
                    max_length=512,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.model.device)
                hidden = self.model(**tokens, use_cache=False).last_hidden_state
                vectors.append(hidden[:, -1, :].float().cpu().numpy())
        return normalize(np.concatenate(vectors))
