import os
import hashlib
import math
import numpy as np
from PIL import Image, ImageOps

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# =========================================================
# 1. UTILITAS GAMBAR & PAD-RESIZE (ANTI-DISTORSI BENTUK DAUN)
# =========================================================
def load_rgb_image(image_input) -> Image.Image:
    """Membuka gambar dengan koreksi rotasi EXIF kamera HP."""
    if isinstance(image_input, (str, os.PathLike)):
        with Image.open(image_input) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    elif isinstance(image_input, Image.Image):
        return ImageOps.exif_transpose(image_input).convert("RGB")
    else:
        raise ValueError("Input harus berupa path file (str) atau PIL.Image.Image")


class PadResize:
    """
    Mengubah ukuran gambar ke (size, size) TANPA merusak rasio aspek daun.
    Mencegah daun lonjong (Rhizophora) tertekan menjadi bulat (Sonneratia).
    """
    def __init__(self, size: int = 320):
        self.size = size

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == 0 or h == 0:
            return img.resize((self.size, self.size), Image.Resampling.BICUBIC)

        scale = self.size / max(w, h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = img.resize((new_w, new_h), Image.Resampling.BICUBIC)

        if new_w == self.size and new_h == self.size:
            return resized

        arr = np.asarray(resized, dtype=np.float32)
        border_pixels = np.concatenate([
            arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]
        ], axis=0)
        pad_color = tuple(int(round(c)) for c in border_pixels.mean(axis=0))

        canvas = Image.new("RGB", (self.size, self.size), pad_color)
        offset_x = (self.size - new_w) // 2
        offset_y = (self.size - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y))
        return canvas


def get_transforms(img_size: int = 320):
    """
    Augmentasi Domain-Invariant:
    - Scale 0.38..1.0 + rotasi 180 derajat melatih model mengenali daun
      meski terpotong sebagian, miring/terbalik, atau berada di rumpun banyak daun.
    - ColorJitter kuat + Grayscale + Autocontrast + Sharpness menghilangkan
      ketergantungan model pada pencahayaan/kamera dataset tertentu.
    """
    train_tf = transforms.Compose([
        PadResize(img_size),
        transforms.RandomApply([
            transforms.RandomResizedCrop(img_size, scale=(0.38, 1.0), ratio=(0.75, 1.33))
        ], p=0.80),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=180),
        transforms.ColorJitter(brightness=0.38, contrast=0.38, saturation=0.38, hue=0.07),
        transforms.RandomGrayscale(p=0.10),
        transforms.RandomAutocontrast(p=0.25),
        transforms.RandomAdjustSharpness(sharpness_factor=1.8, p=0.25),
        transforms.RandomPerspective(distortion_scale=0.15, p=0.30),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.4))], p=0.20),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.20, scale=(0.02, 0.15)),
    ])

    eval_tf = transforms.Compose([
        PadResize(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


# =========================================================
# 2. MULTI-HASHING (EXACT SHA-256 + DCT pHash + dHash 8-SIMETRI)
# =========================================================
def _build_dct_matrix(n: int = 32) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    dct = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    dct[0, :] *= 1.0 / np.sqrt(n)
    dct[1:, :] *= np.sqrt(2.0 / n)
    return dct.astype(np.float32)


_DCT_32 = _build_dct_matrix(32)


def compute_pixel_sha256(pil_img: Image.Image) -> str:
    """Hash persis piksel RGB (kebal terhadap perbedaan nama file/metadata)."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    header = f"{arr.shape[0]}x{arr.shape[1]}:".encode("utf-8")
    return hashlib.sha256(header + arr.tobytes()).hexdigest()


def compute_phash(pil_img: Image.Image) -> np.ndarray:
    """64-bit DCT Perceptual Hash (tahan kompresi JPEG, resize, dan perubahan cahaya)."""
    gray = pil_img.convert("L").resize((32, 32), Image.Resampling.BICUBIC)
    pixels = np.asarray(gray, dtype=np.float32)
    dct_2d = _DCT_32 @ pixels @ _DCT_32.T
    low_freq = dct_2d[:8, :8].flatten()
    median_val = np.median(low_freq[1:])
    return (low_freq > median_val).astype(np.uint8)


def compute_dhash(pil_img: Image.Image) -> np.ndarray:
    """64-bit Difference Hash."""
    gray = pil_img.convert("L").resize((9, 8), Image.Resampling.BICUBIC)
    pixels = np.asarray(gray, dtype=np.int16)
    return (pixels[:, 1:] > pixels[:, :-1]).flatten().astype(np.uint8)


def get_8_symmetries(pil_img: Image.Image):
    """Menghasilkan 8 variasi orientasi (4 rotasi x 2 mirror) untuk pencocokan dataset."""
    views = []
    for k in range(4):
        rot = pil_img.rotate(90 * k, expand=True) if k > 0 else pil_img
        views.append(rot)
        views.append(ImageOps.mirror(rot))
    return views


# =========================================================
# 3. ARSITEKTUR MODEL: ConvNeXt-Small + ArcFace + OOD Gate
# =========================================================
class ArcMarginHead(nn.Module):
    """
    Cosine Classifier dengan Additive Angular Margin (ArcFace).
    Memaksa spesies mangrove yang mirip membentuk klaster terpisah.
    """
    def __init__(self, in_features: int, num_classes: int, scale: float = 20.0, margin: float = 0.25):
        super().__init__()
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, emb_norm: torch.Tensor, labels: torch.Tensor = None):
        emb_f32 = emb_norm.float()
        w_norm = F.normalize(self.weight.float(), p=2, dim=1)
        cosine = F.linear(emb_f32, w_norm)

        if labels is None:
            return cosine * self.scale, cosine

        cos_clamped = cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        sine = torch.sqrt((1.0 - cos_clamped.pow(2)).clamp(min=1e-6))
        phi = cos_clamped * self.cos_m - sine * self.sin_m
        phi = torch.where(cos_clamped > self.th, phi, cos_clamped - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        return output * self.scale, cosine


class MangroveProNet(nn.Module):
    def __init__(self, num_classes: int, embed_dim: int = 256, pretrained: bool = True):
        super().__init__()
        weights = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        self.backbone = models.convnext_small(weights=weights)
        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier = nn.Sequential(
            self.backbone.classifier[0],
            self.backbone.classifier[1],
        )

        self.embed_head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(512, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.arc_head = ArcMarginHead(embed_dim, num_classes, scale=20.0, margin=0.25)
        self.ood_gate = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor, labels: torch.Tensor = None):
        feat = self.backbone(x)
        emb_raw = self.embed_head(feat)
        emb_norm = F.normalize(emb_raw.float(), p=2, dim=1)
        logits, cosine = self.arc_head(emb_norm, labels)
        ood_logit = self.ood_gate(emb_norm).squeeze(-1)
        return logits, cosine, emb_norm, ood_logit


# =========================================================
# 4. STATISTIK MAHALANOBIS UNTUK DETEKSI OOD
# =========================================================
def fit_mahalanobis_params(embs: np.ndarray, labels: np.ndarray, num_classes: int, shrinkage: float = 0.15):
    dim = embs.shape[1]
    means = np.zeros((num_classes, dim), dtype=np.float32)
    centered_list = []

    for c in range(num_classes):
        cls_embs = embs[labels == c]
        mu = cls_embs.mean(axis=0)
        means[c] = mu
        centered_list.append(cls_embs - mu)

    centered = np.concatenate(centered_list, axis=0)
    cov = np.cov(centered, rowvar=False)
    if cov.ndim == 0:
        cov = np.eye(dim, dtype=np.float64)

    mean_var = float(np.trace(cov) / dim)
    cov_reg = (1.0 - shrinkage) * cov + (shrinkage * mean_var + 1e-6) * np.eye(dim)
    precision = np.linalg.pinv(cov_reg).astype(np.float32)
    return means, precision


def mahalanobis_distance(emb: np.ndarray, class_mean: np.ndarray, precision: np.ndarray) -> float:
    diff = emb - class_mean
    dist_sq = float(diff @ precision @ diff.T)
    return float(np.sqrt(max(dist_sq, 0.0)))