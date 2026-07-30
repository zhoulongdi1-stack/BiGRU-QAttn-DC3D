from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import run_bigru_dc3dinvnet_ablation as base

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass


FEATURE_NAMES = base.FEATURE_NAMES
DEFAULT_SEED = 20260308
SUPERVISED_MODEL_NAMES = (
    "dct_cnn",
    "one_sided_unet",
    "phresnet_n",
    "cnn3d_ert_segnet",
    "ert_unet",
    "hybrid_vit_cnn",
    "ours_bigru_dc3dinvnet",
)

OPTIMIZED_MODEL_NAMES = (
    "ours_bigru_attnstat",
    "ours_bigru_fourierfilm",
    "ours_bigru_attnstat_fourierfilm",
    "ours_bigru_posattn",
    "ours_bigru_widefilm",
    "ours_bigru_posattn_widefilm",
)

SMOOTH_SCAN_MODEL_NAMES = (
    "ours_bigru_smooth000",
    "ours_bigru_smooth010",
    "ours_bigru_smooth020",
    "ours_bigru_smooth035",
    "ours_bigru_smooth075",
)

CONTRAST_BALANCED_MODEL_NAMES = (
    "ours_bigru_cbal035_a025",
    "ours_bigru_cbal035_a050",
    "ours_bigru_cbal035_a075",
    "ours_bigru_cbal035_a150",
    "ours_bigru_cbal035_a300",
    "ours_bigru_cbal020_a050",
)

QUERY_ATTN_MODEL_NAMES = (
    "ours_bigru_qattn",
    "ours_bigru_qattn_smooth035",
)


@dataclass(frozen=True)
class PaperModelSpec:
    name: str
    label: str
    paper_key: str
    family: str
    seed: int = DEFAULT_SEED
    smooth_lambda: float = 0.05


BASE_SPECS = {
    "dct_cnn": PaperModelSpec(
        "dct_cnn",
        "DCT-CNN",
        "Aleardi et al. 2021",
        "DCT + 1D CNN",
    ),
    "one_sided_unet": PaperModelSpec(
        "one_sided_unet",
        "One-Sided U-Net",
        "Liu et al. one-sided mapping",
        "U-Net",
    ),
    "phresnet_n": PaperModelSpec(
        "phresnet_n",
        "PhResNet-n",
        "Liu et al. 2022",
        "FCNN grouped encoder",
    ),
    "cnn3d_ert_segnet": PaperModelSpec(
        "cnn3d_ert_segnet",
        "CNN-3D-ERT",
        "Vu and Jardani 2021",
        "SegNet",
    ),
    "ert_unet": PaperModelSpec(
        "ert_unet",
        "ERT-UNET",
        "Hiskiawan et al. 2023",
        "ERT-NET U-Net",
    ),
    "hybrid_vit_cnn": PaperModelSpec(
        "hybrid_vit_cnn",
        "HybridViT-CNN",
        "Yin et al. 2025",
        "CNN + ViT",
    ),
    "ours_bigru_dc3dinvnet": PaperModelSpec(
        "ours_bigru_dc3dinvnet",
        "BiGRU-DC3DInvNet (Ours)",
        "This work",
        "BiGRU + FiLM",
    ),
    "ours_bigru_attnstat": PaperModelSpec(
        "ours_bigru_attnstat",
        "BiGRU-DC3DInvNet-AttnStat",
        "This work optimized",
        "BiGRU + attentive-stat pooling + FiLM",
    ),
    "ours_bigru_fourierfilm": PaperModelSpec(
        "ours_bigru_fourierfilm",
        "BiGRU-DC3DInvNet-FourierFiLM",
        "This work optimized",
        "BiGRU + Fourier-coordinate FiLM",
    ),
    "ours_bigru_attnstat_fourierfilm": PaperModelSpec(
        "ours_bigru_attnstat_fourierfilm",
        "BiGRU-DC3DInvNet-AF",
        "This work optimized",
        "BiGRU + attentive-stat pooling + Fourier FiLM",
    ),
    "ours_bigru_posattn": PaperModelSpec(
        "ours_bigru_posattn",
        "BiGRU-DC3DInvNet-PosAttn",
        "This work optimized",
        "BiGRU + positional attentive pooling + FiLM",
    ),
    "ours_bigru_widefilm": PaperModelSpec(
        "ours_bigru_widefilm",
        "BiGRU-DC3DInvNet-WideFiLM",
        "This work optimized",
        "BiGRU + wider FiLM decoder",
    ),
    "ours_bigru_posattn_widefilm": PaperModelSpec(
        "ours_bigru_posattn_widefilm",
        "BiGRU-DC3DInvNet-PA-Wide",
        "This work optimized",
        "BiGRU + positional attentive pooling + wider FiLM",
    ),
    "ours_bigru_smooth000": PaperModelSpec(
        "ours_bigru_smooth000",
        "BiGRU-DC3DInvNet-lambda0.000",
        "This work tuned",
        "BiGRU + FiLM, no smoothness regularization",
        smooth_lambda=0.0,
    ),
    "ours_bigru_smooth010": PaperModelSpec(
        "ours_bigru_smooth010",
        "BiGRU-DC3DInvNet-lambda0.010",
        "This work tuned",
        "BiGRU + FiLM, weak smoothness regularization",
        smooth_lambda=0.01,
    ),
    "ours_bigru_smooth020": PaperModelSpec(
        "ours_bigru_smooth020",
        "BiGRU-DC3DInvNet-lambda0.020",
        "This work tuned",
        "BiGRU + FiLM, weak smoothness regularization",
        smooth_lambda=0.02,
    ),
    "ours_bigru_smooth035": PaperModelSpec(
        "ours_bigru_smooth035",
        "BiGRU-DC3DInvNet-lambda0.035",
        "This work tuned",
        "BiGRU + FiLM, moderate smoothness regularization",
        smooth_lambda=0.035,
    ),
    "ours_bigru_smooth075": PaperModelSpec(
        "ours_bigru_smooth075",
        "BiGRU-DC3DInvNet-lambda0.075",
        "This work tuned",
        "BiGRU + FiLM, stronger smoothness regularization",
        smooth_lambda=0.075,
    ),
    "ours_bigru_cbal035_a025": PaperModelSpec(
        "ours_bigru_cbal035_a025",
        "BiGRU-DC3DInvNet-CBal0.25",
        "This work tuned",
        "BiGRU + FiLM, contrast-balanced loss",
        smooth_lambda=0.035,
    ),
    "ours_bigru_cbal035_a050": PaperModelSpec(
        "ours_bigru_cbal035_a050",
        "BiGRU-DC3DInvNet-CBal0.50",
        "This work tuned",
        "BiGRU + FiLM, contrast-balanced loss",
        smooth_lambda=0.035,
    ),
    "ours_bigru_cbal035_a075": PaperModelSpec(
        "ours_bigru_cbal035_a075",
        "BiGRU-DC3DInvNet-CBal0.75",
        "This work tuned",
        "BiGRU + FiLM, contrast-balanced loss",
        smooth_lambda=0.035,
    ),
    "ours_bigru_cbal035_a150": PaperModelSpec(
        "ours_bigru_cbal035_a150",
        "BiGRU-DC3DInvNet-CBal1.50",
        "This work tuned",
        "BiGRU + FiLM, contrast-balanced loss",
        smooth_lambda=0.035,
    ),
    "ours_bigru_cbal035_a300": PaperModelSpec(
        "ours_bigru_cbal035_a300",
        "BiGRU-DC3DInvNet-CBal3.00",
        "This work tuned",
        "BiGRU + FiLM, contrast-balanced loss",
        smooth_lambda=0.035,
    ),
    "ours_bigru_cbal020_a050": PaperModelSpec(
        "ours_bigru_cbal020_a050",
        "BiGRU-DC3DInvNet-CBal0.50-lambda0.020",
        "This work tuned",
        "BiGRU + FiLM, contrast-balanced loss",
        smooth_lambda=0.02,
    ),
    "ours_bigru_qattn": PaperModelSpec(
        "ours_bigru_qattn",
        "BiGRU-DC3DInvNet-QAttn",
        "This work optimized",
        "BiGRU + coordinate-query attention FiLM",
        smooth_lambda=0.05,
    ),
    "ours_bigru_qattn_smooth035": PaperModelSpec(
        "ours_bigru_qattn_smooth035",
        "BiGRU-DC3DInvNet-QAttn-lambda0.035",
        "This work optimized",
        "BiGRU + coordinate-query attention FiLM",
        smooth_lambda=0.035,
    ),
}


def seed_all(seed: int, deterministic: bool = False):
    base.seed_all_for_ablation(seed, deterministic=deterministic)


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_project_dir(path_value: str | None) -> Path:
    if path_value:
        return Path(path_value).resolve()
    return Path(__file__).resolve().parent


def bootstrap_environment(args):
    project_dir = resolve_project_dir(args.project_dir)
    work_dir = Path(args.work_dir)

    source_notebook = Path(args.source_notebook)
    if not source_notebook.is_absolute():
        source_notebook = project_dir / source_notebook

    fwd_root = Path(args.fwd_root)
    if not fwd_root.is_absolute():
        fwd_root = project_dir / fwd_root

    split_source = Path(args.split_source) if args.split_source else None
    if split_source is not None and not split_source.is_absolute():
        split_source = project_dir / split_source

    base_args = SimpleNamespace(
        project_dir=str(project_dir),
        source_notebook=str(source_notebook),
        fwd_root=str(fwd_root),
        work_dir=str(work_dir),
        split_source=str(split_source) if split_source is not None else None,
        split_seed=int(args.split_seed),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        n_cell_samples=int(args.n_cell_samples),
        cell_chunk_infer=int(args.cell_chunk_infer),
        fit_feature_n_models=int(args.fit_feature_n_models),
        num_workers=int(args.num_workers),
        no_save_predictions=bool(args.no_save_predictions),
        deterministic=bool(args.deterministic),
        train_limit=args.train_limit,
        val_limit=args.val_limit,
        test_limit=args.test_limit,
        arch_version="paper_arch_comparison_20260525",
    )
    base.bootstrap_environment(base_args)

    base.cfg.EPOCHS = int(args.epochs)
    base.cfg.PATIENCE = int(args.patience)
    base.cfg.MIN_DELTA = float(args.min_delta)
    base.cfg.LR = float(args.lr)
    base.cfg.WEIGHT_DECAY = float(args.weight_decay)
    base.cfg.GRAD_CLIP = float(args.grad_clip)
    base.cfg.N_CELL_SAMPLES = int(args.n_cell_samples)
    base.cfg.BATCH_SIZE = int(args.batch_size)
    base.cfg.SMOOTH_LAMBDA = float(args.smooth_lambda)
    base.cfg.ARCH_VERSION = "paper_arch_comparison_20260525"

    for sub in ["runs", "tables", "figures", "predictions", "cache"]:
        (base.WORK_DIR / sub).mkdir(parents=True, exist_ok=True)

    line_order = np.concatenate([np.asarray(x, dtype=np.int64) for x in base.index_list])
    if line_order.size != int(base.lineID.size):
        raise RuntimeError(f"line order size mismatch: {line_order.size} vs {base.lineID.size}")
    globals()["LINE_ORDER"] = line_order.astype(np.int64)
    globals()["N_LINES"] = int(len(base.index_list))
    globals()["N_PER_LINE"] = int(len(base.index_list[0]))
    globals()["DEVICE"] = base.DEVICE
    globals()["PIN_MEMORY"] = base.PIN_MEMORY
    print("[PAPER-ARCH] pseudoimage =", (N_LINES, N_PER_LINE), "| DEVICE =", DEVICE)


def normalize_features(dpred: np.ndarray) -> np.ndarray:
    X = base.build_features_from_dpred(dpred)
    X = (X - base.feat_mean.astype(np.float32)) / base.feat_std.astype(np.float32)
    return X.astype(np.float32)


class PaperArchDataset(Dataset):
    def __init__(self, model_dirs, n_cell_samples: int, seed: int, deterministic: bool):
        self.model_dirs = list(model_dirs)
        self.n_cell_samples = int(n_cell_samples)
        self.seed = int(seed)
        self.deterministic = bool(deterministic)
        self.rng = np.random.default_rng(seed)
        self.train_indices = base.TRAIN_CELL_INDICES.copy()

    def __len__(self):
        return len(self.model_dirs)

    def _pick_cell_indices(self, item_index: int):
        n_pick = min(self.n_cell_samples, self.train_indices.size)
        if self.deterministic:
            rng = np.random.default_rng(self.seed + int(item_index))
            return rng.choice(self.train_indices, size=n_pick, replace=False).astype(np.int64)
        return self.rng.choice(self.train_indices, size=n_pick, replace=False).astype(np.int64)

    def __getitem__(self, item_index):
        model_dir = Path(self.model_dirs[item_index])
        dpred = np.load(model_dir / "dpred_con.npy").astype(np.float32)
        sigma = np.load(model_dir / "conductivity_active.npy").astype(np.float32)
        X = normalize_features(dpred)
        idx = self._pick_cell_indices(item_index)
        y_logsigma = np.log(np.clip(sigma[idx], 1e-12, None)).astype(np.float32)
        xyz = base.cc_scaled[idx]
        return {
            "model_dir": str(model_dir),
            "X": torch.from_numpy(X),
            "cell_idx": torch.from_numpy(idx),
            "cell_xyz": torch.from_numpy(xyz),
            "y": torch.from_numpy(y_logsigma),
        }


def collate_fn(batch):
    return {
        "model_dirs": [b["model_dir"] for b in batch],
        "X": torch.stack([b["X"] for b in batch], dim=0),
        "cell_idx": torch.stack([b["cell_idx"] for b in batch], dim=0),
        "cell_xyz": torch.stack([b["cell_xyz"] for b in batch], dim=0),
        "y": torch.stack([b["y"] for b in batch], dim=0),
    }


def build_loaders(spec: PaperModelSpec):
    train_ds = PaperArchDataset(
        base.train_models,
        n_cell_samples=base.cfg.N_CELL_SAMPLES,
        seed=spec.seed,
        deterministic=False,
    )
    val_ds = PaperArchDataset(
        base.val_models,
        n_cell_samples=base.cfg.N_CELL_SAMPLES,
        seed=spec.seed + 100_000,
        deterministic=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=base.cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=base.cfg.NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=base.cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=base.cfg.NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        collate_fn=collate_fn,
        drop_last=False,
    )
    return train_loader, val_loader


def make_dct_basis(n_input: int, n_coeff: int) -> torch.Tensor:
    n = torch.arange(n_input, dtype=torch.float32)
    k = torch.arange(n_coeff, dtype=torch.float32).unsqueeze(1)
    basis = torch.cos(math.pi / float(n_input) * (n + 0.5).unsqueeze(0) * k)
    basis[0] *= math.sqrt(1.0 / float(n_input))
    if n_coeff > 1:
        basis[1:] *= math.sqrt(2.0 / float(n_input))
    return basis


class DCTCNNEncoder(nn.Module):
    def __init__(self, n_datum: int, in_dim: int = 6, z_dim: int = 128, n_coeff: int = 200, dropout: float = 0.1):
        super().__init__()
        self.n_input = int(n_datum * in_dim)
        self.n_coeff = int(min(n_coeff, self.n_input))
        self.register_buffer("basis", make_dct_basis(self.n_input, self.n_coeff), persistent=False)
        self.conv = nn.Sequential(
            nn.Conv1d(1, 5, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(5),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=1),
            nn.Conv1d(5, 10, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(10),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=1),
            nn.Dropout(dropout),
        )
        self.out = nn.Sequential(
            nn.Flatten(),
            nn.Linear(10 * max(self.n_coeff - 2, 1), 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, z_dim),
            nn.LayerNorm(z_dim),
        )

    def forward(self, X):
        flat = X.flatten(1)
        coeff = torch.matmul(flat, self.basis.t()).unsqueeze(1)
        return self.out(self.conv(coeff))


class LineImageMixin(nn.Module):
    def __init__(self, line_order: np.ndarray):
        super().__init__()
        self.register_buffer("line_order", torch.as_tensor(line_order, dtype=torch.long), persistent=False)

    def to_image(self, X):
        B, _, C = X.shape
        ordered = X.index_select(1, self.line_order)
        return ordered.reshape(B, N_LINES, N_PER_LINE, C).permute(0, 3, 1, 2).contiguous()


class ConvBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


def append_spatial_gradients(img: torch.Tensor) -> torch.Tensor:
    dx = F.pad(img[..., 1:] - img[..., :-1], (0, 1, 0, 0))
    dy = F.pad(img[..., 1:, :] - img[..., :-1, :], (0, 0, 0, 1))
    return torch.cat([img, dx, dy], dim=1)


class UNetFeatureEncoder(LineImageMixin):
    def __init__(
        self,
        line_order: np.ndarray,
        in_dim: int = 6,
        z_dim: int = 128,
        base_ch: int = 24,
        dropout: float = 0.1,
        use_gradients: bool = False,
    ):
        super().__init__(line_order)
        self.use_gradients = bool(use_gradients)
        in_ch = in_dim * (3 if self.use_gradients else 1)
        self.enc1 = ConvBlock2d(in_ch, base_ch, dropout=dropout * 0.5)
        self.enc2 = ConvBlock2d(base_ch, base_ch * 2, dropout=dropout)
        self.bottleneck = ConvBlock2d(base_ch * 2, base_ch * 4, dropout=dropout)
        self.dec2 = ConvBlock2d(base_ch * 4 + base_ch * 2, base_ch * 2, dropout=dropout)
        self.dec1 = ConvBlock2d(base_ch * 2 + base_ch, base_ch, dropout=dropout * 0.5)
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_ch, z_dim),
            nn.LayerNorm(z_dim),
        )

    def forward(self, X):
        x = self.to_image(X)
        if self.use_gradients:
            x = append_spatial_gradients(x)
        e1 = self.enc1(x)
        p1 = F.max_pool2d(e1, kernel_size=(2, 2), stride=(2, 2))
        e2 = self.enc2(p1)
        p2 = F.max_pool2d(e2, kernel_size=(3, 2), stride=(3, 2))
        b = self.bottleneck(p2)
        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return self.proj(d1)


class SegNetFeatureEncoder(LineImageMixin):
    def __init__(self, line_order: np.ndarray, in_dim: int = 6, z_dim: int = 128, base_ch: int = 24, dropout: float = 0.1):
        super().__init__(line_order)
        self.enc1 = ConvBlock2d(in_dim, base_ch, dropout=dropout * 0.5)
        self.enc2 = ConvBlock2d(base_ch, base_ch * 2, dropout=dropout)
        self.enc3 = ConvBlock2d(base_ch * 2, base_ch * 4, dropout=dropout)
        self.pool1 = nn.MaxPool2d((2, 2), stride=(2, 2), return_indices=True)
        self.pool2 = nn.MaxPool2d((3, 2), stride=(3, 2), return_indices=True)
        self.pool3 = nn.MaxPool2d((1, 2), stride=(1, 2), return_indices=True)
        self.unpool3 = nn.MaxUnpool2d((1, 2), stride=(1, 2))
        self.unpool2 = nn.MaxUnpool2d((3, 2), stride=(3, 2))
        self.unpool1 = nn.MaxUnpool2d((2, 2), stride=(2, 2))
        self.dec3 = ConvBlock2d(base_ch * 4, base_ch * 2, dropout=dropout)
        self.dec2 = ConvBlock2d(base_ch * 2, base_ch, dropout=dropout)
        self.dec1 = ConvBlock2d(base_ch, base_ch, dropout=dropout * 0.5)
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(base_ch, z_dim),
            nn.LayerNorm(z_dim),
        )

    def forward(self, X):
        x0 = self.to_image(X)
        e1 = self.enc1(x0)
        s1 = e1.size()
        p1, i1 = self.pool1(e1)
        e2 = self.enc2(p1)
        s2 = e2.size()
        p2, i2 = self.pool2(e2)
        e3 = self.enc3(p2)
        s3 = e3.size()
        p3, i3 = self.pool3(e3)
        d3 = self.unpool3(p3, i3, output_size=s3)
        d3 = self.dec3(d3)
        d2 = self.unpool2(d3, i2, output_size=s2)
        d2 = self.dec2(d2)
        d1 = self.unpool1(d2, i1, output_size=s1)
        d1 = self.dec1(d1)
        return self.proj(d1)


class PhResNetNEncoder(LineImageMixin):
    def __init__(self, line_order: np.ndarray, in_dim: int = 6, z_dim: int = 128, hidden: int = 96, dropout: float = 0.1):
        super().__init__(line_order)
        self.potential_path = nn.Sequential(
            nn.Conv1d(2, hidden // 2, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(hidden // 2),
            nn.GELU(),
            nn.Conv1d(hidden // 2, hidden // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden // 2),
            nn.GELU(),
        )
        self.geometry_path = nn.Sequential(
            nn.Conv1d(max(in_dim - 2, 1), hidden // 2, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(hidden // 2),
            nn.GELU(),
            nn.Conv1d(hidden // 2, hidden // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden // 2),
            nn.GELU(),
        )
        self.line_embedding = nn.Parameter(torch.zeros(1, N_LINES, hidden))
        self.fcnn = nn.Sequential(
            nn.Linear(N_LINES * hidden, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, 192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, z_dim),
            nn.LayerNorm(z_dim),
        )

    def forward(self, X):
        img = self.to_image(X).permute(0, 2, 1, 3).contiguous()
        B, L, C, W = img.shape
        line = img.reshape(B * L, C, W)
        pot = line[:, :2, :]
        geo = line[:, 2:, :] if C > 2 else line[:, :1, :]
        hp = self.potential_path(pot)
        hg = self.geometry_path(geo)
        feat = torch.cat([hp, hg], dim=1).mean(dim=-1).reshape(B, L, -1)
        feat = feat + self.line_embedding[:, :L, :]
        return self.fcnn(feat.flatten(1))


class HybridViTCNNEncoder(LineImageMixin):
    def __init__(
        self,
        line_order: np.ndarray,
        in_dim: int = 6,
        z_dim: int = 128,
        d_model: int = 128,
        dropout: float = 0.1,
        n_layers: int = 2,
        n_heads: int = 4,
    ):
        super().__init__(line_order)
        self.stem = nn.Sequential(
            nn.Conv2d(in_dim, 48, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.Conv2d(48, d_model, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
        self.patch = nn.Conv2d(d_model, d_model, kernel_size=(1, 4), stride=(1, 4))
        n_tokens = N_LINES * (N_PER_LINE // 4)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, z_dim), nn.LayerNorm(z_dim))

    def forward(self, X):
        img = self.to_image(X)
        feat = self.patch(self.stem(img))
        tok = feat.flatten(2).transpose(1, 2)
        if tok.shape[1] == self.pos.shape[1]:
            tok = tok + self.pos
        tok = self.transformer(tok)
        return self.out(tok.mean(dim=1))


class AttnStatBiGRUEncoder(nn.Module):
    """BiGRU encoder with attentive pooling and low-cost global statistics."""

    def __init__(self, in_dim: int = 6, z_dim: int = 128, hidden: int = 128, dropout: float = 0.1, gru_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        out_dim = hidden * 2
        self.attn = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.Tanh(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(out_dim // 2, 1),
        )
        self.pool_proj = nn.Sequential(
            nn.Linear(out_dim * 3, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, z_dim),
        )
        self.stat_proj = nn.Sequential(
            nn.Linear(in_dim * 2, z_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(z_dim, z_dim),
        )
        self.norm = nn.LayerNorm(z_dim)

    def forward(self, X):
        h = self.in_proj(X)
        h, _ = self.gru(h)
        weights = torch.softmax(self.attn(h), dim=1)
        pooled_attn = torch.sum(weights * h, dim=1)
        pooled_mean = h.mean(dim=1)
        pooled_max = h.amax(dim=1)
        stats = torch.cat([X.mean(dim=1), X.std(dim=1, unbiased=False)], dim=-1)
        z = self.pool_proj(torch.cat([pooled_attn, pooled_mean, pooled_max], dim=-1))
        z = z + 0.20 * self.stat_proj(stats)
        return self.norm(z)


class PosAttnBiGRUEncoder(nn.Module):
    """BiGRU encoder with learnable datum-position context and attentive residual pooling."""

    def __init__(
        self,
        n_datum: int,
        in_dim: int = 6,
        z_dim: int = 128,
        hidden: int = 128,
        dropout: float = 0.1,
        gru_layers: int = 2,
    ):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.pos = nn.Parameter(torch.zeros(1, n_datum, hidden))
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        out_dim = hidden * 2
        self.attn = nn.Sequential(
            nn.Linear(out_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.out = nn.Sequential(
            nn.Linear(out_dim * 3, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, z_dim),
        )
        self.norm = nn.LayerNorm(z_dim)

    def forward(self, X):
        h = self.in_proj(X)
        if h.shape[1] == self.pos.shape[1]:
            h = h + self.pos
        h, _ = self.gru(h)
        weights = torch.softmax(self.attn(h), dim=1)
        pooled_attn = torch.sum(weights * h, dim=1)
        pooled_mean = h.mean(dim=1)
        pooled_last = h[:, -1, :]
        return self.norm(self.out(torch.cat([pooled_attn, pooled_mean, pooled_last], dim=-1)))


class QueryAttnBiGRUEncoder(nn.Module):
    """BiGRU encoder that returns both a global survey code and datum-level states."""

    def __init__(self, in_dim: int = 6, z_dim: int = 128, hidden: int = 128, dropout: float = 0.1, gru_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        state_dim = hidden * 2
        self.global_attn = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(state_dim * 3, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, z_dim),
            nn.LayerNorm(z_dim),
        )

    def forward(self, X):
        h = self.in_proj(X)
        h, _ = self.gru(h)
        weights = torch.softmax(self.global_attn(h), dim=1)
        pooled_attn = torch.sum(weights * h, dim=1)
        pooled_mean = h.mean(dim=1)
        pooled_max = h.amax(dim=1)
        z = self.global_proj(torch.cat([pooled_attn, pooled_mean, pooled_max], dim=-1))
        return z, h


class QueryAttnFiLMDecoder(nn.Module):
    """Coordinate-conditioned FiLM decoder with query attention over BiGRU datum states."""

    def __init__(self, z_dim=128, state_dim=256, xyz_dim=3, hidden=256, attn_dim=128, depth=4):
        super().__init__()
        self.xyz_proj = nn.Sequential(nn.Linear(xyz_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.query = nn.Linear(hidden, attn_dim)
        self.key = nn.Linear(state_dim, attn_dim)
        self.value = nn.Linear(state_dim, z_dim)
        self.ctx_norm = nn.LayerNorm(z_dim)
        self.film_g = nn.Sequential(nn.Linear(z_dim * 2, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.film_b = nn.Sequential(nn.Linear(z_dim * 2, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        layers = []
        for _ in range(depth):
            layers.extend([nn.Linear(hidden, hidden), nn.GELU()])
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(hidden, 1)
        self.scale = float(attn_dim) ** -0.5

    def forward(self, encoded, cell_xyz):
        z, states = encoded
        h = self.xyz_proj(cell_xyz)
        q = self.query(h)
        k = self.key(states)
        v = self.value(states)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.scale
        weights = torch.softmax(scores, dim=-1)
        ctx = self.ctx_norm(torch.matmul(weights, v))
        z_expanded = z.unsqueeze(1).expand(-1, cell_xyz.shape[1], -1)
        film_code = torch.cat([z_expanded, ctx], dim=-1)
        g = torch.tanh(self.film_g(film_code))
        b = self.film_b(film_code)
        h = h * (1.0 + 0.5 * g) + b
        h = self.mlp(h)
        return self.out(h).squeeze(-1)


class CommonFiLMDecoder(nn.Module):
    def __init__(self, z_dim=128, xyz_dim=3, hidden=256, depth=4):
        super().__init__()
        self.xyz_proj = nn.Linear(xyz_dim, hidden)
        self.film_g = nn.Sequential(nn.Linear(z_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.film_b = nn.Sequential(nn.Linear(z_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        layers = []
        for _ in range(depth):
            layers.extend([nn.Linear(hidden, hidden), nn.GELU()])
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(hidden, 1)

    def forward(self, z, cell_xyz):
        h = self.xyz_proj(cell_xyz)
        h = h * (1.0 + self.film_g(z).unsqueeze(1)) + self.film_b(z).unsqueeze(1)
        h = self.mlp(h)
        return self.out(h).squeeze(-1)


class FourierFiLMDecoder(nn.Module):
    """Coordinate-conditioned decoder with Fourier features and bounded FiLM gain."""

    def __init__(self, z_dim=128, xyz_dim=3, hidden=256, depth=4, max_freq: int = 8):
        super().__init__()
        freqs = torch.tensor([1, 2, 4, max_freq], dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)
        fourier_dim = xyz_dim * (1 + 2 * int(freqs.numel()))
        self.xyz_proj = nn.Linear(fourier_dim, hidden)
        self.film_g = nn.Sequential(nn.Linear(z_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.film_b = nn.Sequential(nn.Linear(z_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        layers = []
        for _ in range(depth):
            layers.extend([nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden)])
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(hidden, 1)

    def encode_xyz(self, cell_xyz):
        phase = math.pi * cell_xyz.unsqueeze(-2) * self.freqs.view(1, 1, -1, 1)
        fourier = torch.cat([torch.sin(phase), torch.cos(phase)], dim=-2).flatten(-2)
        return torch.cat([cell_xyz, fourier], dim=-1)

    def forward(self, z, cell_xyz):
        h = self.xyz_proj(self.encode_xyz(cell_xyz))
        g = torch.tanh(self.film_g(z)).unsqueeze(1)
        b = self.film_b(z).unsqueeze(1)
        h = h * (1.0 + 0.50 * g) + b
        h = self.mlp(h)
        return self.out(h).squeeze(-1)


class PaperDC3DNet(nn.Module):
    def __init__(self, spec: PaperModelSpec):
        super().__init__()
        z_dim = base.cfg.Z_DIM
        dropout = base.cfg.DROPOUT
        n_datum = int(base.lineID.size)
        in_dim = len(FEATURE_NAMES)
        if spec.name == "dct_cnn":
            enc = DCTCNNEncoder(n_datum=n_datum, in_dim=in_dim, z_dim=z_dim, n_coeff=200, dropout=dropout)
        elif spec.name == "one_sided_unet":
            enc = UNetFeatureEncoder(LINE_ORDER, in_dim=in_dim, z_dim=z_dim, base_ch=24, dropout=dropout, use_gradients=True)
        elif spec.name == "phresnet_n":
            enc = PhResNetNEncoder(LINE_ORDER, in_dim=in_dim, z_dim=z_dim, hidden=96, dropout=dropout)
        elif spec.name == "cnn3d_ert_segnet":
            enc = SegNetFeatureEncoder(LINE_ORDER, in_dim=in_dim, z_dim=z_dim, base_ch=24, dropout=dropout)
        elif spec.name == "ert_unet":
            enc = UNetFeatureEncoder(LINE_ORDER, in_dim=in_dim, z_dim=z_dim, base_ch=32, dropout=dropout, use_gradients=False)
        elif spec.name == "hybrid_vit_cnn":
            enc = HybridViTCNNEncoder(LINE_ORDER, in_dim=in_dim, z_dim=z_dim, d_model=128, dropout=dropout)
        elif spec.name in (
            "ours_bigru_dc3dinvnet",
            "ours_bigru_fourierfilm",
            "ours_bigru_widefilm",
            *SMOOTH_SCAN_MODEL_NAMES,
            *CONTRAST_BALANCED_MODEL_NAMES,
        ):
            enc = base.BiGRUEncoder(in_dim, z_dim, hidden=z_dim, dropout=dropout, bidirectional=True, pooling="mean")
        elif spec.name in ("ours_bigru_attnstat", "ours_bigru_attnstat_fourierfilm"):
            enc = AttnStatBiGRUEncoder(in_dim=in_dim, z_dim=z_dim, hidden=z_dim, dropout=dropout)
        elif spec.name in ("ours_bigru_posattn", "ours_bigru_posattn_widefilm"):
            enc = PosAttnBiGRUEncoder(n_datum=n_datum, in_dim=in_dim, z_dim=z_dim, hidden=z_dim, dropout=dropout)
        elif spec.name in QUERY_ATTN_MODEL_NAMES:
            enc = QueryAttnBiGRUEncoder(in_dim=in_dim, z_dim=z_dim, hidden=z_dim, dropout=dropout)
        else:
            raise KeyError(f"Unknown paper model: {spec.name}")
        self.spec = spec
        self.enc = enc
        if spec.name in ("ours_bigru_fourierfilm", "ours_bigru_attnstat_fourierfilm"):
            self.dec = FourierFiLMDecoder(z_dim=z_dim, xyz_dim=3, hidden=base.cfg.HIDDEN, depth=4)
        elif spec.name in ("ours_bigru_widefilm", "ours_bigru_posattn_widefilm"):
            self.dec = CommonFiLMDecoder(z_dim=z_dim, xyz_dim=3, hidden=320, depth=4)
        elif spec.name in QUERY_ATTN_MODEL_NAMES:
            self.dec = QueryAttnFiLMDecoder(z_dim=z_dim, state_dim=z_dim * 2, xyz_dim=3, hidden=base.cfg.HIDDEN, depth=4)
        else:
            self.dec = CommonFiLMDecoder(z_dim=z_dim, xyz_dim=3, hidden=base.cfg.HIDDEN, depth=4)

    def forward(self, X_datum, cell_xyz):
        z = self.enc(X_datum)
        return self.dec(z, cell_xyz)


def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d, nn.ConvTranspose2d)):
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.xavier_uniform_(module.weight)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.ones_(module.weight)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.zeros_(module.bias)


def make_model(spec: PaperModelSpec) -> PaperDC3DNet:
    model = PaperDC3DNet(spec).to(DEVICE)
    model.apply(init_weights)
    return model


def run_dir_for(spec: PaperModelSpec) -> Path:
    return base.WORK_DIR / "runs" / spec.name / f"seed_{spec.seed}"


def checkpoint_path_for(spec: PaperModelSpec) -> Path:
    return run_dir_for(spec) / "checkpoint_best.pt"


def final_checkpoint_path_for(spec: PaperModelSpec) -> Path:
    return run_dir_for(spec) / "checkpoint_final.pt"


def last_checkpoint_path_for(spec: PaperModelSpec) -> Path:
    return run_dir_for(spec) / "checkpoint_last.pt"


def history_path_for(spec: PaperModelSpec) -> Path:
    return run_dir_for(spec) / "history.json"


def metrics_path_for(spec: PaperModelSpec) -> Path:
    return run_dir_for(spec) / "test_metrics.csv"


def summary_path_for(spec: PaperModelSpec) -> Path:
    return run_dir_for(spec) / "summary.json"


def prediction_root_for(spec: PaperModelSpec) -> Path:
    return base.WORK_DIR / "predictions" / spec.name / f"seed_{spec.seed}"


def contrast_balance_alpha(spec_name: str) -> float:
    if spec_name.endswith("_a025"):
        return 0.25
    if spec_name.endswith("_a050"):
        return 0.50
    if spec_name.endswith("_a075"):
        return 0.75
    if spec_name.endswith("_a150"):
        return 1.50
    if spec_name.endswith("_a300"):
        return 3.00
    return 0.0


def supervised_logsigma_loss(pred: torch.Tensor, y: torch.Tensor, spec: PaperModelSpec) -> torch.Tensor:
    err2 = (pred - y).pow(2)
    alpha = contrast_balance_alpha(spec.name)
    if alpha <= 0.0:
        return err2.mean()
    threshold = float(getattr(base.cfg, "ANOM_LOG_THRESHOLD", 0.25))
    anomaly_mask = torch.abs(y - float(base.LOGSIG_BG)) > threshold
    if not torch.any(anomaly_mask):
        return err2.mean()
    weights = torch.ones_like(err2)
    weights = weights + alpha * anomaly_mask.to(dtype=weights.dtype)
    return torch.sum(err2 * weights) / torch.clamp(torch.sum(weights), min=1.0)


def run_one_epoch(model, loader, optimizer, scaler, spec: PaperModelSpec, train: bool, epoch: int):
    model.train(train)
    running = 0.0
    n_batches = 0
    recent = deque(maxlen=20)
    t0 = time.time()
    use_amp = DEVICE.type == "cuda"
    desc = f"{spec.name}/seed{spec.seed}/" + ("train" if train else "val") + f"/ep{epoch:03d}"
    pbar = tqdm(
        loader,
        desc=desc,
        dynamic_ncols=True,
        leave=False,
        mininterval=base.cfg.TQDM_MININTERVAL,
        disable=os.environ.get("QUIET_TQDM", "0") == "1",
    )
    for batch in pbar:
        X = batch["X"].to(DEVICE, non_blocking=True)
        cell_xyz = batch["cell_xyz"].to(DEVICE, non_blocking=True)
        y = batch["y"].to(DEVICE, non_blocking=True)
        cell_idx = batch["cell_idx"].to(DEVICE, non_blocking=True)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            pred = model(X, cell_xyz)
            loss_main = supervised_logsigma_loss(pred, y, spec)
            loss_smooth = pred.new_tensor(0.0)
            if spec.smooth_lambda > 0 and base.knn_idx is not None:
                loss_smooth = base.smoothness_loss(pred, cell_idx, base.knn_idx)
            loss = loss_main + float(spec.smooth_lambda) * loss_smooth
        if train:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), base.cfg.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
        loss_val = float(loss.detach().cpu())
        running += loss_val
        n_batches += 1
        recent.append(loss_val)
        pbar.set_postfix(loss=f"{loss_val:.4f}", avg20=f"{sum(recent) / len(recent):.4f}")
    return running / max(n_batches, 1), time.time() - t0


def checkpoint_payload(
    model,
    spec: PaperModelSpec,
    history: dict,
    epoch: int,
    best_val: float,
    n_params: int,
    optimizer=None,
    scheduler=None,
    scaler=None,
):
    payload = {
        "model": model.state_dict(),
        "spec": asdict(spec),
        "cfg": asdict(base.cfg),
        "epoch": int(epoch),
        "best_val": float(best_val),
        "history": history,
        "n_params": int(n_params),
        "feat_mean": base.feat_mean,
        "feat_std": base.feat_std,
        "line_order": LINE_ORDER,
        "coord_scale": base.coord_scale,
        "cell_scale": base.cell_scale,
        "data_root": str(base.CURRENT_DATA_ROOT),
        "work_dir": str(base.WORK_DIR),
        "split_path": str(base.WORK_DIR / "split.json"),
        "n_active": int(base.n_active),
        "n_train_cells": int(base.TRAIN_CELL_INDICES.size),
        "nD": int(base.lineID.size),
        "feature_names": list(FEATURE_NAMES),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    return payload


def load_checkpoint_payload(path: Path, map_location=None):
    if map_location is None:
        map_location = DEVICE
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def default_history(spec: PaperModelSpec, n_params: int) -> dict:
    return {
        "variant": spec.name,
        "label": spec.label,
        "paper_key": spec.paper_key,
        "family": spec.family,
        "seed": int(spec.seed),
        "spec": asdict(spec),
        "n_params": n_params,
        "train_loss": [],
        "val_loss": [],
        "lr": [],
        "sec_per_epoch": [],
        "best_val": None,
        "best_epoch": None,
    }


def history_epoch_count(history: dict) -> int:
    return int(len(history.get("val_loss", [])))


def train_single_spec(spec: PaperModelSpec, force: bool = False):
    run_dir = run_dir_for(spec)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_path_for(spec)
    final_ckpt_path = final_checkpoint_path_for(spec)
    last_ckpt_path = last_checkpoint_path_for(spec)
    hist_path = history_path_for(spec)
    if final_ckpt_path.exists() and ckpt_path.exists() and hist_path.exists() and not force:
        print(f"[SKIP TRAIN] existing final checkpoint: {final_ckpt_path}")
        return json.loads(history_path_for(spec).read_text(encoding="utf-8"))
    seed_all(spec.seed, deterministic=base.cfg.DETERMINISTIC_ALGORITHMS)
    model = make_model(spec)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    train_loader, val_loader = build_loaders(spec)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.cfg.LR, weight_decay=base.cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=base.cfg.EPOCHS, eta_min=base.cfg.LR * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))
    history = default_history(spec, n_params)
    best_val = float("inf")
    no_improve = 0
    start_epoch = 0
    resume_path = None
    if not force:
        if last_ckpt_path.exists():
            resume_path = last_ckpt_path
        elif ckpt_path.exists():
            resume_path = ckpt_path
    if resume_path is not None:
        ckpt = load_checkpoint_payload(resume_path, map_location=DEVICE)
        model.load_state_dict(ckpt["model"], strict=True)
        ckpt_history = ckpt.get("history") or {}
        if hist_path.exists():
            disk_history = json.loads(hist_path.read_text(encoding="utf-8"))
            if history_epoch_count(disk_history) >= history_epoch_count(ckpt_history):
                ckpt_history = disk_history
        if ckpt_history:
            history = ckpt_history
        start_epoch = history_epoch_count(history)
        history["n_params"] = n_params
        if history.get("best_val") is not None:
            best_val = float(history["best_val"])
        elif ckpt.get("best_val") is not None:
            best_val = float(ckpt["best_val"])
            history["best_val"] = best_val
        best_epoch = history.get("best_epoch")
        if best_epoch is None and ckpt.get("epoch") is not None:
            best_epoch = int(ckpt["epoch"])
            history["best_epoch"] = best_epoch
        if best_epoch is not None:
            no_improve = max(0, start_epoch - int(best_epoch))
        if ckpt.get("optimizer") is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        else:
            resume_lr = float(history.get("lr", [base.cfg.LR])[-1])
            for group in optimizer.param_groups:
                group["lr"] = resume_lr
            scheduler.last_epoch = start_epoch
            scheduler._last_lr = [resume_lr for _ in optimizer.param_groups]
        if ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        write_json(history, hist_path)
        print(
            f"[RESUME TRAIN] {spec.name}|seed={spec.seed} from {resume_path} "
            f"at epoch {start_epoch}, best={best_val:.5f}, "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )
    if start_epoch >= base.cfg.EPOCHS:
        torch.save(checkpoint_payload(model, spec, history, start_epoch, best_val, n_params), final_ckpt_path)
        write_json(history, hist_path)
        print(f"[SKIP TRAIN] reached requested epochs: {start_epoch}/{base.cfg.EPOCHS}")
        return history
    t_global = time.time()
    print(f"\n[TRAIN] {spec.label} | seed={spec.seed} | params={n_params:,}")
    for epoch in range(start_epoch + 1, base.cfg.EPOCHS + 1):
        tr, tr_sec = run_one_epoch(model, train_loader, optimizer, scaler, spec, train=True, epoch=epoch)
        va, va_sec = run_one_epoch(model, val_loader, optimizer, scaler, spec, train=False, epoch=epoch)
        scheduler.step()
        lr_now = float(optimizer.param_groups[0]["lr"])
        history["train_loss"].append(float(tr))
        history["val_loss"].append(float(va))
        history["lr"].append(lr_now)
        history["sec_per_epoch"].append(float(tr_sec + va_sec))
        improved = (best_val - va) > base.cfg.MIN_DELTA
        if improved:
            best_val = float(va)
            no_improve = 0
            history["best_val"] = best_val
            history["best_epoch"] = int(epoch)
            torch.save(
                checkpoint_payload(model, spec, history, epoch, best_val, n_params, optimizer, scheduler, scaler),
                ckpt_path,
            )
        else:
            no_improve += 1
        torch.save(
            checkpoint_payload(model, spec, history, epoch, best_val, n_params, optimizer, scheduler, scaler),
            last_ckpt_path,
        )
        elapsed = time.time() - t_global
        print(
            f"[{spec.name}|seed={spec.seed}] epoch {epoch:03d}/{base.cfg.EPOCHS} "
            f"train={tr:.5f} val={va:.5f} best={best_val:.5f} "
            f"lr={lr_now:.2e} no_improve={no_improve}/{base.cfg.PATIENCE} elapsed={elapsed / 60:.1f}min"
        )
        write_json(history, history_path_for(spec))
        if no_improve >= base.cfg.PATIENCE:
            print(f"[EARLY STOP] {spec.name}|seed={spec.seed}")
            break
    torch.save(
        checkpoint_payload(
            model,
            spec,
            history,
            len(history["val_loss"]),
            best_val,
            n_params,
            optimizer,
            scheduler,
            scaler,
        ),
        final_ckpt_path,
    )
    write_json(history, history_path_for(spec))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return history


@torch.no_grad()
def predict_one_model(model: PaperDC3DNet, model_dir: Path):
    model_dir = Path(model_dir)
    dpred = np.load(model_dir / "dpred_con.npy").astype(np.float32)
    X = normalize_features(dpred)
    X_t = torch.from_numpy(X).unsqueeze(0).to(DEVICE)
    model.eval()
    z = model.enc(X_t)
    logsig_pred = np.full((base.n_active,), base.LOGSIG_BG, dtype=np.float32)
    decode_indices = base.TRAIN_CELL_INDICES
    for start in range(0, decode_indices.size, base.cfg.CELL_CHUNK_INFER):
        end = min(decode_indices.size, start + base.cfg.CELL_CHUNK_INFER)
        idx = decode_indices[start:end]
        xyz = torch.from_numpy(base.cc_scaled[idx]).unsqueeze(0).to(DEVICE)
        y = model.dec(z, xyz).squeeze(0).detach().cpu().numpy()
        logsig_pred[idx] = y.astype(np.float32)
    sigma_pred = np.exp(logsig_pred).astype(np.float32)
    sigma_pred = np.clip(sigma_pred, base.cfg.SIGMA_CLIP[0], base.cfg.SIGMA_CLIP[1])
    sigma_pred[~base.TRAIN_CELL_MASK] = base.cfg.SIGMA_BG
    logsig_pred[~base.TRAIN_CELL_MASK] = base.LOGSIG_BG
    return logsig_pred, sigma_pred


def add_training_result_metrics(metrics: dict, sigma_true, logsig_pred):
    logs_true_full = np.log(np.clip(np.asarray(sigma_true, dtype=np.float64), 1e-12, None))
    logs_pred_full = np.asarray(logsig_pred, dtype=np.float64)
    logs_true = logs_true_full[base.TRAIN_CELL_MASK]
    logs_pred = logs_pred_full[base.TRAIN_CELL_MASK]
    if np.std(logs_true) > 1e-12 and np.std(logs_pred) > 1e-12:
        corr = float(np.corrcoef(logs_true, logs_pred)[0, 1])
    else:
        corr = float("nan")
    true_anom = np.abs(logs_true - base.LOGSIG_BG) > base.cfg.ANOM_LOG_THRESHOLD
    if np.any(true_anom):
        true_contrast = float(np.mean(np.abs(logs_true[true_anom] - base.LOGSIG_BG)))
        pred_contrast = float(np.mean(np.abs(logs_pred[true_anom] - base.LOGSIG_BG)))
        contrast_recovery = 1.0 - abs(pred_contrast - true_contrast) / max(true_contrast, 1e-12)
        contrast_recovery = float(np.clip(contrast_recovery, -1.0, 1.0))
    else:
        true_contrast = float("nan")
        pred_contrast = float("nan")
        contrast_recovery = float("nan")
    f1 = float(metrics.get("f1_anomaly_roi", float("nan")))
    corr01 = 0.5 * (corr + 1.0) if np.isfinite(corr) else float("nan")
    contrast01 = 0.5 * (contrast_recovery + 1.0) if np.isfinite(contrast_recovery) else float("nan")
    score_terms = [x for x in [f1, corr01, contrast01] if np.isfinite(x)]
    structural_contrast_score = float(np.mean(score_terms)) if score_terms else float("nan")
    metrics.update(
        {
            "pearson_logsigma_roi": corr,
            "true_anomaly_contrast_logsigma": true_contrast,
            "pred_anomaly_contrast_logsigma": pred_contrast,
            "contrast_recovery_score": contrast_recovery,
            "structural_contrast_score": structural_contrast_score,
        }
    )
    return metrics


def load_model(spec: PaperModelSpec):
    try:
        ckpt = torch.load(checkpoint_path_for(spec), map_location=DEVICE, weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path_for(spec), map_location=DEVICE)
    model = make_model(spec)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, ckpt


def evaluate_single_spec(spec: PaperModelSpec, force: bool = False, eval_limit: int | None = None):
    csv_path = metrics_path_for(spec)
    summary_path = summary_path_for(spec)
    if csv_path.exists() and summary_path.exists() and not force:
        print(f"[SKIP EVAL] existing metrics: {csv_path}")
        return json.loads(summary_path.read_text(encoding="utf-8"))
    model, ckpt = load_model(spec)
    pred_root = prediction_root_for(spec)
    pred_root.mkdir(parents=True, exist_ok=True)
    eval_dirs = list(base.test_models)
    if eval_limit is not None:
        eval_dirs = eval_dirs[: int(eval_limit)]
    rows = []
    for model_dir in tqdm(
        eval_dirs,
        desc=f"eval {spec.name}/seed{spec.seed}",
        mininterval=base.cfg.TQDM_MININTERVAL,
        disable=os.environ.get("QUIET_TQDM", "0") == "1",
    ):
        logsig_pred, sigma_pred = predict_one_model(model, Path(model_dir))
        sigma_true = np.load(Path(model_dir) / "conductivity_active.npy").astype(np.float32)
        metrics = base.compute_metrics_roi_extended(sigma_true, logsig_pred, sigma_pred)
        metrics = add_training_result_metrics(metrics, sigma_true, logsig_pred)
        metrics.update(
            {
                "variant": spec.name,
                "label": spec.label,
                "paper_key": spec.paper_key,
                "family": spec.family,
                "seed": int(spec.seed),
                "model_id": Path(model_dir).name,
            }
        )
        rows.append(metrics)
        if base.cfg.SAVE_TEST_PREDICTIONS:
            out_dir = pred_root / Path(model_dir).name
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / "logsig_pred.npy", logsig_pred.astype(np.float32))
            np.save(out_dir / "sigma_pred.npy", sigma_pred.astype(np.float32))
            write_json(metrics, out_dir / "metrics.json")
    write_csv(csv_path, rows)
    summary = summarize_rows(rows, spec, int(ckpt.get("n_params", 0)))
    write_json(summary, summary_path)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def summarize_rows(rows: list[dict], spec: PaperModelSpec, n_params: int):
    metric_keys = [
        "rmse_logsigma_roi",
        "mae_logsigma_roi",
        "rel_l2_sigma_roi",
        "f1_anomaly_roi",
        "iou_anomaly_roi",
        "roughness_logsigma_error_roi",
        "anomaly_volume_abs_rel_error",
        "anomaly_centroid_shift_m",
        "pearson_logsigma_roi",
        "contrast_recovery_score",
        "structural_contrast_score",
    ]

    def nanmean(key):
        vals = [float(r.get(key, float("nan"))) for r in rows]
        return float(np.nanmean(vals)) if len(vals) else float("nan")

    out = {
        "variant": spec.name,
        "label": spec.label,
        "paper_key": spec.paper_key,
        "family": spec.family,
        "seed": int(spec.seed),
        "n_test": int(len(rows)),
        "n_params": int(n_params),
        "spec": asdict(spec),
    }
    for key in metric_keys:
        out[f"mean_{key}"] = nanmean(key)
    return out


def collect_all_outputs(specs: list[PaperModelSpec]):
    metric_rows = []
    summary_rows = []
    for spec in specs:
        mp = metrics_path_for(spec)
        sp = summary_path_for(spec)
        if mp.exists():
            with mp.open("r", newline="", encoding="utf-8") as f:
                metric_rows.extend(list(csv.DictReader(f)))
        if sp.exists():
            summary_rows.append(json.loads(sp.read_text(encoding="utf-8")))
    write_csv(base.WORK_DIR / "tables" / "paper_arch_metrics_long.csv", metric_rows)
    write_csv(base.WORK_DIR / "tables" / "paper_arch_summary.csv", summary_rows)
    write_json(
        {
            "work_dir": str(base.WORK_DIR),
            "data_root": str(base.CURRENT_DATA_ROOT),
            "cfg": asdict(base.cfg),
            "feature_names": list(FEATURE_NAMES),
            "models": [asdict(s) for s in specs],
            "n_metric_rows": len(metric_rows),
            "n_summary_rows": len(summary_rows),
            "line_image_shape": [N_LINES, N_PER_LINE],
            "notes": {
                "convvae_pso": "Configured as a separate optimization baseline; not mixed into supervised loss curves.",
                "adaptation": "Paper backbones are coupled to the common 3D coordinate FiLM decoder for this irregular active-cell task.",
            },
        },
        base.WORK_DIR / "tables" / "paper_arch_manifest.json",
    )
    return metric_rows, summary_rows


def parse_csv_list(value: str | None, default_values) -> list[str]:
    if value is None or not str(value).strip():
        return list(default_values)
    names: list[str] = []
    for raw in str(value).split(","):
        name = raw.strip()
        if not name:
            continue
        if name == "optimized":
            names.extend(OPTIMIZED_MODEL_NAMES)
        elif name == "smooth_scan":
            names.extend(SMOOTH_SCAN_MODEL_NAMES)
        elif name == "contrast_balanced":
            names.extend(CONTRAST_BALANCED_MODEL_NAMES)
        elif name == "query_attn":
            names.extend(QUERY_ATTN_MODEL_NAMES)
        elif name == "ours_family":
            names.extend(("ours_bigru_dc3dinvnet",) + OPTIMIZED_MODEL_NAMES + QUERY_ATTN_MODEL_NAMES)
        elif name == "ours_tuning":
            names.extend(("ours_bigru_dc3dinvnet",) + SMOOTH_SCAN_MODEL_NAMES)
        elif name == "loss_tuning":
            names.extend(("ours_bigru_dc3dinvnet", "ours_bigru_smooth035") + CONTRAST_BALANCED_MODEL_NAMES)
        elif name == "all":
            names.extend(
                SUPERVISED_MODEL_NAMES
                + OPTIMIZED_MODEL_NAMES
                + SMOOTH_SCAN_MODEL_NAMES
                + CONTRAST_BALANCED_MODEL_NAMES
                + QUERY_ATTN_MODEL_NAMES
            )
        else:
            names.append(name)
    deduped: list[str] = []
    seen = set()
    for name in names:
        if name not in seen:
            seen.add(name)
            deduped.append(name)
    return deduped


def make_specs(model_names: list[str], seed: int, smooth_lambda: float) -> list[PaperModelSpec]:
    specs = []
    for name in model_names:
        if name not in BASE_SPECS:
            raise KeyError(f"Unknown model name: {name}. Valid names: {sorted(BASE_SPECS)}")
        base_spec = BASE_SPECS[name]
        spec_smooth_lambda = (
            base_spec.smooth_lambda
            if name in SMOOTH_SCAN_MODEL_NAMES or name in CONTRAST_BALANCED_MODEL_NAMES or name in QUERY_ATTN_MODEL_NAMES
            else float(smooth_lambda)
        )
        specs.append(
            PaperModelSpec(
                name=base_spec.name,
                label=base_spec.label,
                paper_key=base_spec.paper_key,
                family=base_spec.family,
                seed=int(seed),
                smooth_lambda=float(spec_smooth_lambda),
            )
        )
    return specs


def print_spec_table(specs: list[PaperModelSpec]):
    print("\nPaper-derived comparison models:")
    for spec in specs:
        print(
            f"  {spec.name:<24s} seed={spec.seed} label={spec.label:<26s} "
            f"family={spec.family:<18s} lambda={spec.smooth_lambda:.3f}"
        )


def run_specs(specs: list[PaperModelSpec], args):
    summaries = []
    for spec in specs:
        train_single_spec(spec, force=args.force_retrain)
        summary = evaluate_single_spec(spec, force=args.force_reeval, eval_limit=args.eval_limit)
        summaries.append(summary)
        collect_all_outputs(specs)
    return summaries


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Paper-derived ERT architecture comparison on 5000 3D random media")
    parser.add_argument("--project-dir", default=None)
    parser.add_argument("--source-notebook", default="3d_dc_5000_random_medium_roi_benchmark_my_model_gruformer_v4.ipynb")
    parser.add_argument("--fwd-root", default="fwd_dcr_3d_outputs_5000_correct_1to3_anoms")
    parser.add_argument("--work-dir", default="paper_arch_comparison_5000")
    parser.add_argument(
        "--split-source",
        default="dc3dinvnet_six_arch_benchmark_six_arch_logsigma_fusion_20260517_fwd_dcr_3d_outputs_5000_correct_1to3_anoms/split.json",
    )
    parser.add_argument("--mode", choices=["list", "smoke", "full", "custom", "figures"], default="custom")
    parser.add_argument("--models", default=",".join(SUPERVISED_MODEL_NAMES))
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-delta", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--n-cell-samples", type=int, default=8192)
    parser.add_argument("--cell-chunk-infer", type=int, default=65536)
    parser.add_argument("--fit-feature-n-models", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--smooth-lambda", type=float, default=0.05)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--force-reeval", action="store_true")
    parser.add_argument("--no-save-predictions", action="store_true")
    parser.add_argument("--make-figures", action="store_true")
    parser.add_argument("--figure-script", default="make_paper_arch_comparison_figures.py")
    return parser


def run_figure_script(args):
    project_dir = resolve_project_dir(args.project_dir)
    work_dir = Path(args.work_dir)
    if not work_dir.is_absolute():
        work_dir = project_dir / work_dir
    fwd_root = Path(args.fwd_root)
    if not fwd_root.is_absolute():
        fwd_root = project_dir / fwd_root
    fig_script = Path(args.figure_script)
    if not fig_script.is_absolute():
        fig_script = project_dir / fig_script
    subprocess.run(
        [sys.executable, str(fig_script), "--work-dir", str(work_dir), "--fwd-root", str(fwd_root)],
        check=True,
    )


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.mode == "smoke":
        args.models = ",".join(OPTIMIZED_MODEL_NAMES)
        args.epochs = 1
        args.patience = 1
        args.n_cell_samples = 256
        args.train_limit = 2
        args.val_limit = 2
        args.test_limit = 2
        args.eval_limit = 2
        args.work_dir = str(Path(args.work_dir) / "_smoke")
        args.force_retrain = True
        args.force_reeval = True
    elif args.mode == "full":
        args.models = ",".join(SUPERVISED_MODEL_NAMES)

    if args.mode == "figures":
        run_figure_script(args)
        return 0

    model_names = parse_csv_list(args.models, SUPERVISED_MODEL_NAMES)
    specs = make_specs(model_names, seed=int(args.split_seed), smooth_lambda=float(args.smooth_lambda))
    print_spec_table(specs)
    if args.mode == "list":
        return 0

    bootstrap_environment(args)
    run_specs(specs, args)
    if args.make_figures:
        run_figure_script(args)
    print("\n[DONE] paper architecture comparison outputs:", base.WORK_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
