from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import shutil
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


FEATURE_NAMES = (
    "log10_abs_voltage",
    "sign_voltage",
    "pseudo_x",
    "pseudo_y",
    "pseudo_z",
    "lineID_norm",
)

DEFAULT_SEEDS = (20260308, 20260309, 20260310)
CORE_VARIANTS = (
    "full",
    "no_line_id",
    "no_datum_geometry",
    "no_voltage_sign",
    "unigru_param_matched",
    "mlp_mean_encoder",
    "last_state_pooling",
    "concat_decoder_no_film",
    "additive_film_only",
    "no_smoothness",
)
SMOOTHNESS_LAMBDAS = (0.0, 0.01, 0.05, 0.10, 0.20)


@dataclass
class RuntimeCFG:
    FWD_ROOT: str
    SEED: int = 20260308
    TRAIN_FRAC: float = 0.85
    VAL_FRAC: float = 0.10
    REUSE_SPLIT: bool = True
    DETERMINISTIC_ALGORITHMS: bool = False
    EPS_V: float = 1e-20
    FIT_FEATURE_N_MODELS: int = 500
    COORD_SCALE: tuple[float, float, float] = (2000.0, 2000.0, 2000.0)
    CELL_SCALE: tuple[float, float, float] = (2000.0, 2000.0, 2000.0)
    BATCH_SIZE: int = 2
    EPOCHS: int = 80
    LR: float = 2e-4
    WEIGHT_DECAY: float = 1e-4
    GRAD_CLIP: float = 1.0
    PATIENCE: int = 12
    MIN_DELTA: float = 2e-4
    NUM_WORKERS: int = 0
    N_CELL_SAMPLES: int = 8192
    CELL_CHUNK_INFER: int = 65536
    Z_DIM: int = 128
    HIDDEN: int = 256
    DROPOUT: float = 0.10
    USE_SMOOTHNESS: bool = True
    SMOOTH_LAMBDA: float = 0.05
    KNN_K: int = 6
    SIGMA_CLIP: tuple[float, float] = (1e-8, 5.0)
    SIGMA_BG: float = 1.0e-2
    TRAIN_ONLY_RANDOM_MEDIUM_ROI: bool = True
    EQ_X_RANGE: tuple[float, float] = (-1400.0, 1400.0)
    EQ_Y_RANGE: tuple[float, float] = (-1400.0, 1400.0)
    EQ_DEPTH_RANGE: tuple[float, float] = (0.0, 1100.0)
    ANOM_LOG_THRESHOLD: float = 1.0
    SAVE_TEST_PREDICTIONS: bool = True
    SAVE_DPI: int = 600
    TQDM_MININTERVAL: float = 1.0
    ARCH_VERSION: str = "bigru_dc3dinvnet_ablation_20260521"


@dataclass(frozen=True)
class AblationSpec:
    name: str
    label: str
    group: str
    encoder_variant: str
    decoder_variant: str
    feature_mask: tuple[bool, bool, bool, bool, bool, bool]
    smooth_lambda: float
    seed: int


def keep_all() -> tuple[bool, bool, bool, bool, bool, bool]:
    return (True, True, True, True, True, True)


BASE_SPECS: dict[str, AblationSpec] = {
    "full": AblationSpec(
        "full",
        "Full BiGRU-DC3DInvNet",
        "reference",
        "bigru_mean",
        "film",
        keep_all(),
        0.05,
        DEFAULT_SEEDS[0],
    ),
    "no_line_id": AblationSpec(
        "no_line_id",
        "No line ID",
        "input feature",
        "bigru_mean",
        "film",
        (True, True, True, True, True, False),
        0.05,
        DEFAULT_SEEDS[0],
    ),
    "no_datum_geometry": AblationSpec(
        "no_datum_geometry",
        "No datum geometry",
        "input feature",
        "bigru_mean",
        "film",
        (True, True, False, False, False, True),
        0.05,
        DEFAULT_SEEDS[0],
    ),
    "no_voltage_sign": AblationSpec(
        "no_voltage_sign",
        "No voltage sign",
        "input feature",
        "bigru_mean",
        "film",
        (True, False, True, True, True, True),
        0.05,
        DEFAULT_SEEDS[0],
    ),
    "unigru_param_matched": AblationSpec(
        "unigru_param_matched",
        "UniGRU param-matched",
        "encoder",
        "unigru_mean",
        "film",
        keep_all(),
        0.05,
        DEFAULT_SEEDS[0],
    ),
    "mlp_mean_encoder": AblationSpec(
        "mlp_mean_encoder",
        "MLP mean encoder",
        "encoder",
        "mlp_mean",
        "film",
        keep_all(),
        0.05,
        DEFAULT_SEEDS[0],
    ),
    "last_state_pooling": AblationSpec(
        "last_state_pooling",
        "Last-state pooling",
        "pooling",
        "bigru_last",
        "film",
        keep_all(),
        0.05,
        DEFAULT_SEEDS[0],
    ),
    "concat_decoder_no_film": AblationSpec(
        "concat_decoder_no_film",
        "Concat decoder, no FiLM",
        "decoder",
        "bigru_mean",
        "concat",
        keep_all(),
        0.05,
        DEFAULT_SEEDS[0],
    ),
    "additive_film_only": AblationSpec(
        "additive_film_only",
        "Additive FiLM only",
        "decoder",
        "bigru_mean",
        "additive_film",
        keep_all(),
        0.05,
        DEFAULT_SEEDS[0],
    ),
    "no_smoothness": AblationSpec(
        "no_smoothness",
        "No KNN smoothness",
        "regularization",
        "bigru_mean",
        "film",
        keep_all(),
        0.0,
        DEFAULT_SEEDS[0],
    ),
}


def smoothness_spec(lambda_value: float) -> AblationSpec:
    name = "smooth_lambda_" + str(lambda_value).replace(".", "p")
    if math.isclose(lambda_value, 0.0):
        base = BASE_SPECS["no_smoothness"]
        return replace(base, name="smooth_lambda_0p00", label="Smoothness lambda 0.00")
    if math.isclose(lambda_value, 0.05):
        base = BASE_SPECS["full"]
        return replace(base, name="smooth_lambda_0p05", label="Smoothness lambda 0.05")
    return AblationSpec(
        name=name,
        label=f"Smoothness lambda {lambda_value:.2f}",
        group="smoothness sweep",
        encoder_variant="bigru_mean",
        decoder_variant="film",
        feature_mask=keep_all(),
        smooth_lambda=float(lambda_value),
        seed=DEFAULT_SEEDS[0],
    )


def parse_csv_list(value: str | None, default: Iterable[str]) -> list[str]:
    if value is None or str(value).strip() == "":
        return list(default)
    return [x.strip() for x in str(value).split(",") if x.strip()]


def parse_seed_list(value: str | None) -> list[int]:
    if value is None or str(value).strip() == "":
        return list(DEFAULT_SEEDS)
    return [int(x.strip()) for x in str(value).split(",") if x.strip()]


def cleaned_notebook_source(src: str) -> str:
    lines = []
    for line in src.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            continue
        lines.append(line)
    return "\n".join(lines) + "\n"


def exec_notebook_cell(nb: dict, cell_index: int, global_ns: dict):
    src = "".join(nb["cells"][cell_index].get("source", []))
    src = cleaned_notebook_source(src)
    code = compile(src, f"{global_ns['SOURCE_NOTEBOOK']}::cell_{cell_index}", "exec")
    exec(code, global_ns)


def seed_all_for_ablation(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def make_work_dir(project_dir: Path, name: str) -> Path:
    work_dir = Path(name)
    if not work_dir.is_absolute():
        work_dir = project_dir / work_dir
    for sub in [
        "cache",
        "runs",
        "tables",
        "figures",
        "logs",
        "reforward_qc",
        "diagnostics",
    ]:
        (work_dir / sub).mkdir(parents=True, exist_ok=True)
    return work_dir


def _is_subpath(child: Path, parent: Path) -> bool:
    child = Path(child).resolve()
    parent = Path(parent).resolve()
    try:
        child.relative_to(parent)
        return True
    except Exception:
        return False


def assert_model_dirs_belong_to_root(model_dirs, root: Path):
    root = Path(root).resolve()
    bad = []
    for p in model_dirs:
        rp = Path(p).resolve()
        if not _is_subpath(rp, root):
            bad.append(str(rp))
    if bad:
        raise RuntimeError(
            "model_dir does not belong to the current FWD_ROOT.\n"
            f"Current FWD_ROOT = {root}\n"
            f"First bad model dir = {bad[0]}"
        )


def assert_current_state_matches_root():
    current_root = globals().get("CURRENT_DATA_ROOT", None)
    if current_root is None:
        return
    if "models" in globals():
        assert_model_dirs_belong_to_root(globals()["models"], current_root)
    for name in ["train_models", "val_models", "test_models"]:
        if name in globals():
            assert_model_dirs_belong_to_root(globals()[name], current_root)


def maybe_copy_split(work_dir: Path, split_source: Path | None):
    target = work_dir / "split.json"
    if target.exists() or split_source is None:
        return
    if split_source.exists():
        shutil.copy2(split_source, target)
        print("[SPLIT] copied canonical split:", split_source)
    else:
        print("[WARN] split source not found; a new split will be created:", split_source)


def bootstrap_environment(args) -> dict:
    project_dir = Path(args.project_dir).resolve()
    source_notebook = Path(args.source_notebook)
    if not source_notebook.is_absolute():
        source_notebook = project_dir / source_notebook
    if not source_notebook.exists():
        raise FileNotFoundError(f"Source notebook not found: {source_notebook}")

    work_dir = make_work_dir(project_dir, args.work_dir)
    fwd_root = Path(args.fwd_root)
    if not fwd_root.is_absolute():
        fwd_root = project_dir / fwd_root

    global_ns = globals()
    global_ns["SOURCE_NOTEBOOK"] = source_notebook

    nb = json.loads(source_notebook.read_text(encoding="utf-8"))
    exec_notebook_cell(nb, 1, global_ns)

    cfg_local = RuntimeCFG(
        FWD_ROOT=str(fwd_root),
        SEED=int(args.split_seed),
        EPOCHS=int(args.epochs),
        BATCH_SIZE=int(args.batch_size),
        N_CELL_SAMPLES=int(args.n_cell_samples),
        CELL_CHUNK_INFER=int(args.cell_chunk_infer),
        FIT_FEATURE_N_MODELS=int(args.fit_feature_n_models),
        NUM_WORKERS=int(args.num_workers),
        SAVE_TEST_PREDICTIONS=not args.no_save_predictions,
        DETERMINISTIC_ALGORITHMS=bool(args.deterministic),
    )
    cfg_local.REUSE_SPLIT = True
    cfg_local.USE_SMOOTHNESS = True
    cfg_local.ARCH_VERSION = args.arch_version

    global_ns["cfg"] = cfg_local
    for cfg_field in fields(RuntimeCFG):
        global_ns[cfg_field.name] = getattr(cfg_local, cfg_field.name)
    global_ns["FWD_ROOT"] = fwd_root
    global_ns["WORK_DIR"] = work_dir
    global_ns["CURRENT_DATA_ROOT"] = fwd_root.resolve()
    global_ns["LOGSIG_BG"] = float(np.log(cfg_local.SIGMA_BG))
    global_ns["PIN_MEMORY"] = (global_ns["DEVICE"].type == "cuda")

    print("PROJECT_DIR =", project_dir)
    print("SOURCE_NOTEBOOK =", source_notebook)
    print("FWD_ROOT =", fwd_root.resolve())
    print("WORK_DIR =", work_dir.resolve())

    exec_notebook_cell(nb, 3, global_ns)
    exec_notebook_cell(nb, 4, global_ns)
    exec_notebook_cell(nb, 5, global_ns)

    split_source = None
    if args.split_source:
        split_source = Path(args.split_source)
        if not split_source.is_absolute():
            split_source = project_dir / split_source
    maybe_copy_split(work_dir, split_source)
    exec_notebook_cell(nb, 6, global_ns)

    if args.train_limit is not None:
        global_ns["train_models"] = list(global_ns["train_models"])[: int(args.train_limit)]
    if args.val_limit is not None:
        global_ns["val_models"] = list(global_ns["val_models"])[: int(args.val_limit)]
    if args.test_limit is not None:
        global_ns["test_models"] = list(global_ns["test_models"])[: int(args.test_limit)]
    print(
        "[LIMITS] train/val/test =",
        len(global_ns["train_models"]),
        len(global_ns["val_models"]),
        len(global_ns["test_models"]),
    )

    exec_notebook_cell(nb, 7, global_ns)
    build_or_load_knn(global_ns)
    return global_ns


def build_or_load_knn(global_ns: dict):
    cfg_obj = global_ns["cfg"]
    work_dir = global_ns["WORK_DIR"]
    cc_active_fwd = global_ns["cc_active_fwd"]
    knn_path = work_dir / "cache" / f"knn_idx_k{cfg_obj.KNN_K}.npy"
    if knn_path.exists():
        knn_idx = np.load(knn_path).astype(np.int64)
        print("[KNN] loaded:", knn_idx.shape)
    else:
        try:
            from scipy.spatial import cKDTree

            tree = cKDTree(cc_active_fwd)
            _, nn_idx = tree.query(cc_active_fwd, k=cfg_obj.KNN_K + 1)
            knn_idx = nn_idx[:, 1:].astype(np.int64)
            np.save(knn_path, knn_idx)
            print("[KNN] built & saved:", knn_idx.shape)
        except Exception as exc:
            print("[WARN] cannot build KNN; smoothness metrics disabled:", repr(exc))
            knn_idx = None
    global_ns["knn_idx"] = knn_idx


def apply_feature_mask(X: np.ndarray, spec: AblationSpec) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32).copy()
    mask = np.asarray(spec.feature_mask, dtype=bool)
    if mask.size != X.shape[-1]:
        raise ValueError(f"feature_mask length mismatch: {mask.size} vs {X.shape[-1]}")
    X[..., ~mask] = 0.0
    return X


def normalize_features_for_spec(dpred: np.ndarray, spec: AblationSpec) -> np.ndarray:
    X = build_features_from_dpred(dpred)
    X = (X - feat_mean.astype(np.float32)) / feat_std.astype(np.float32)
    return apply_feature_mask(X, spec)


class AblationDataset(Dataset):
    def __init__(
        self,
        model_dirs,
        spec: AblationSpec,
        n_cell_samples: int,
        seed: int,
        deterministic: bool,
    ):
        self.model_dirs = list(model_dirs)
        self.spec = spec
        self.n_cell_samples = int(n_cell_samples)
        self.seed = int(seed)
        self.deterministic = bool(deterministic)
        self.rng = np.random.default_rng(seed)
        self.train_indices = TRAIN_CELL_INDICES.copy()

    def __len__(self):
        return len(self.model_dirs)

    def _pick_cell_indices(self, i: int):
        n_pick = min(self.n_cell_samples, self.train_indices.size)
        if self.deterministic:
            local_rng = np.random.default_rng(self.seed + int(i))
            return local_rng.choice(self.train_indices, size=n_pick, replace=False).astype(np.int64)
        return self.rng.choice(self.train_indices, size=n_pick, replace=False).astype(np.int64)

    def __getitem__(self, i):
        model_dir = Path(self.model_dirs[i])
        dpred = np.load(model_dir / "dpred_con.npy").astype(np.float32)
        sigma = np.load(model_dir / "conductivity_active.npy").astype(np.float32)
        X = normalize_features_for_spec(dpred, self.spec)
        idx = self._pick_cell_indices(i)
        y_logsigma = np.log(np.clip(sigma[idx], 1e-12, None)).astype(np.float32)
        xyz = cc_scaled[idx]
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


class BiGRUEncoder(nn.Module):
    def __init__(
        self,
        in_dim=6,
        z_dim=128,
        hidden=128,
        dropout=0.1,
        bidirectional=True,
        pooling="mean",
        gru_layers=2,
    ):
        super().__init__()
        self.bidirectional = bool(bidirectional)
        self.pooling = pooling
        self.in_proj = nn.Linear(in_dim, hidden)
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        out_dim = hidden * (2 if bidirectional else 1)
        self.out = nn.Sequential(
            nn.Linear(out_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, z_dim),
        )
        self.norm = nn.LayerNorm(z_dim)

    def forward(self, X):
        h = self.in_proj(X)
        h, _ = self.gru(h)
        if self.pooling == "last":
            pooled = h[:, -1, :]
        else:
            pooled = h.mean(dim=1)
        return self.norm(self.out(pooled))


class MeanMLPEncoder(nn.Module):
    def __init__(self, in_dim=6, z_dim=128, hidden=128, dropout=0.1):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, z_dim),
        )
        self.norm = nn.LayerNorm(z_dim)

    def forward(self, X):
        return self.norm(self.phi(X).mean(dim=1))


class FiLMDecoder(nn.Module):
    def __init__(self, z_dim=128, xyz_dim=3, hidden=256, depth=4, mode="film"):
        super().__init__()
        self.mode = mode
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
        if self.mode == "film":
            g = self.film_g(z).unsqueeze(1)
            b = self.film_b(z).unsqueeze(1)
            h = h * (1.0 + g) + b
        elif self.mode == "additive_film":
            b = self.film_b(z).unsqueeze(1)
            h = h + b
        else:
            raise ValueError(f"Unknown FiLM mode: {self.mode}")
        h = self.mlp(h)
        return self.out(h).squeeze(-1)


class ConcatDecoder(nn.Module):
    def __init__(self, z_dim=128, xyz_dim=3, hidden=256, depth=4):
        super().__init__()
        layers = [nn.Linear(z_dim + xyz_dim, hidden), nn.GELU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.GELU()])
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(hidden, 1)

    def forward(self, z, cell_xyz):
        B, S, _ = cell_xyz.shape
        z_expand = z.unsqueeze(1).expand(B, S, z.shape[-1])
        h = torch.cat([cell_xyz, z_expand], dim=-1)
        h = self.mlp(h)
        return self.out(h).squeeze(-1)


class DC3DAblationNet(nn.Module):
    def __init__(self, spec: AblationSpec, z_dim=128, hidden=256, dropout=0.1):
        super().__init__()
        if spec.encoder_variant == "bigru_mean":
            enc = BiGRUEncoder(6, z_dim, hidden=z_dim, dropout=dropout, bidirectional=True, pooling="mean")
        elif spec.encoder_variant == "bigru_last":
            enc = BiGRUEncoder(6, z_dim, hidden=z_dim, dropout=dropout, bidirectional=True, pooling="last")
        elif spec.encoder_variant == "unigru_mean":
            enc = BiGRUEncoder(6, z_dim, hidden=216, dropout=dropout, bidirectional=False, pooling="mean")
        elif spec.encoder_variant == "mlp_mean":
            enc = MeanMLPEncoder(6, z_dim, hidden=z_dim, dropout=dropout)
        else:
            raise ValueError(f"Unknown encoder_variant: {spec.encoder_variant}")

        if spec.decoder_variant == "film":
            dec = FiLMDecoder(z_dim=z_dim, xyz_dim=3, hidden=hidden, depth=4, mode="film")
        elif spec.decoder_variant == "additive_film":
            dec = FiLMDecoder(z_dim=z_dim, xyz_dim=3, hidden=hidden, depth=4, mode="additive_film")
        elif spec.decoder_variant == "concat":
            dec = ConcatDecoder(z_dim=z_dim, xyz_dim=3, hidden=hidden, depth=4)
        else:
            raise ValueError(f"Unknown decoder_variant: {spec.decoder_variant}")

        self.spec = spec
        self.enc = enc
        self.dec = dec

    def forward(self, X_datum, cell_xyz):
        z = self.enc(X_datum)
        return self.dec(z, cell_xyz)


def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def make_bigru_ablation_model(spec: AblationSpec):
    model = DC3DAblationNet(spec, z_dim=cfg.Z_DIM, hidden=cfg.HIDDEN, dropout=cfg.DROPOUT).to(DEVICE)
    model.apply(init_weights)
    return model


def loss_main(pred, y):
    return F.mse_loss(pred, y)


def smoothness_loss(pred_logsig, cell_idx, knn_idx_np):
    if knn_idx_np is None:
        return pred_logsig.new_tensor(0.0)
    device = pred_logsig.device
    knn_full = torch.as_tensor(knn_idx_np, device=device, dtype=torch.long)
    batch_losses = []
    B, S = pred_logsig.shape
    for b in range(B):
        idx_global = cell_idx[b].long()
        global2local = torch.full((knn_full.shape[0],), -1, device=device, dtype=torch.long)
        global2local[idx_global] = torch.arange(S, device=device)
        nbr_global = knn_full[idx_global]
        nbr_local = global2local[nbr_global]
        valid = nbr_local >= 0
        if not torch.any(valid):
            continue
        src = pred_logsig[b].unsqueeze(1).expand_as(nbr_local)[valid]
        dst = pred_logsig[b][nbr_local[valid]]
        batch_losses.append(((src - dst) ** 2).mean())
    if len(batch_losses) == 0:
        return pred_logsig.new_tensor(0.0)
    return torch.stack(batch_losses).mean()


def run_dir_for(spec: AblationSpec) -> Path:
    return WORK_DIR / "runs" / spec.name / f"seed_{spec.seed}"


def checkpoint_path_for(spec: AblationSpec) -> Path:
    return run_dir_for(spec) / "checkpoint_best.pt"


def history_path_for(spec: AblationSpec) -> Path:
    return run_dir_for(spec) / "history.json"


def summary_path_for(spec: AblationSpec) -> Path:
    return run_dir_for(spec) / "summary.json"


def metrics_path_for(spec: AblationSpec) -> Path:
    return run_dir_for(spec) / "test_metrics.csv"


def prediction_root_for(spec: AblationSpec) -> Path:
    return run_dir_for(spec) / "predictions"


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def build_loaders_for_spec(spec: AblationSpec):
    train_ds = AblationDataset(
        train_models,
        spec,
        n_cell_samples=cfg.N_CELL_SAMPLES,
        seed=spec.seed + 101,
        deterministic=False,
    )
    val_ds = AblationDataset(
        val_models,
        spec,
        n_cell_samples=cfg.N_CELL_SAMPLES,
        seed=spec.seed + 202,
        deterministic=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=PIN_MEMORY,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=PIN_MEMORY,
    )
    return train_loader, val_loader


def run_one_epoch(model, loader, optimizer, scaler, spec: AblationSpec, train=True, epoch=0):
    model.train(train)
    running = 0.0
    n_batches = 0
    recent = deque(maxlen=20)
    t0 = time.time()
    use_amp = DEVICE.type == "cuda"
    desc = f"{spec.name}/seed{spec.seed}/" + ("train" if train else "val") + f"/ep{epoch:03d}"
    pbar = tqdm(loader, desc=desc, dynamic_ncols=True, leave=False, mininterval=cfg.TQDM_MININTERVAL)
    for batch in pbar:
        X = batch["X"].to(DEVICE, non_blocking=True)
        cell_xyz = batch["cell_xyz"].to(DEVICE, non_blocking=True)
        y = batch["y"].to(DEVICE, non_blocking=True)
        cell_idx = batch["cell_idx"].to(DEVICE, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            pred = model(X, cell_xyz)
            l_main = loss_main(pred, y)
            l_smooth = pred.new_tensor(0.0)
            if spec.smooth_lambda > 0 and knn_idx is not None:
                l_smooth = smoothness_loss(pred, cell_idx, knn_idx)
            loss = l_main + float(spec.smooth_lambda) * l_smooth

        if train:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

        loss_val = float(loss.detach().cpu().item())
        running += loss_val
        n_batches += 1
        recent.append(loss_val)
        pbar.set_postfix(loss=f"{loss_val:.4f}", avg20=f"{sum(recent) / len(recent):.4f}")

    return running / max(n_batches, 1), time.time() - t0


def train_single_spec(spec: AblationSpec, force: bool = False):
    run_dir = run_dir_for(spec)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_path_for(spec)
    if ckpt_path.exists() and history_path_for(spec).exists() and not force:
        print(f"[SKIP TRAIN] existing checkpoint: {ckpt_path}")
        return json.loads(history_path_for(spec).read_text(encoding="utf-8"))

    seed_all_for_ablation(spec.seed, deterministic=cfg.DETERMINISTIC_ALGORITHMS)
    model = make_bigru_ablation_model(spec)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    train_loader, val_loader = build_loaders_for_spec(spec)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS, eta_min=cfg.LR * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    history = {
        "variant": spec.name,
        "label": spec.label,
        "group": spec.group,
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
    best_val = float("inf")
    no_improve = 0
    t_global = time.time()
    print(f"\n[TRAIN] {spec.name} | seed={spec.seed} | params={n_params:,}")
    for epoch in range(1, cfg.EPOCHS + 1):
        tr, tr_sec = run_one_epoch(model, train_loader, optimizer, scaler, spec, train=True, epoch=epoch)
        va, va_sec = run_one_epoch(model, val_loader, optimizer, scaler, spec, train=False, epoch=epoch)
        scheduler.step()
        lr_now = float(optimizer.param_groups[0]["lr"])
        history["train_loss"].append(float(tr))
        history["val_loss"].append(float(va))
        history["lr"].append(lr_now)
        history["sec_per_epoch"].append(float(tr_sec + va_sec))
        improved = (best_val - va) > cfg.MIN_DELTA
        if improved:
            best_val = float(va)
            no_improve = 0
            history["best_val"] = best_val
            history["best_epoch"] = int(epoch)
            torch.save(
                {
                    "model": model.state_dict(),
                    "spec": asdict(spec),
                    "cfg": asdict(cfg),
                    "epoch": int(epoch),
                    "best_val": best_val,
                    "history": history,
                    "n_params": n_params,
                    "feat_mean": feat_mean,
                    "feat_std": feat_std,
                    "coord_scale": coord_scale,
                    "cell_scale": cell_scale,
                    "data_root": str(CURRENT_DATA_ROOT),
                    "work_dir": str(WORK_DIR),
                    "split_path": str(WORK_DIR / "split.json"),
                    "n_active": int(n_active),
                    "n_train_cells": int(TRAIN_CELL_INDICES.size),
                    "nD": int(survey.nD),
                    "feature_names": list(FEATURE_NAMES),
                },
                ckpt_path,
            )
        else:
            no_improve += 1

        elapsed = time.time() - t_global
        print(
            f"[{spec.name}|seed={spec.seed}] epoch {epoch:03d}/{cfg.EPOCHS} "
            f"train={tr:.5f} val={va:.5f} best={best_val:.5f} "
            f"lr={lr_now:.2e} no_improve={no_improve}/{cfg.PATIENCE} elapsed={elapsed / 60:.1f}min"
        )
        if no_improve >= cfg.PATIENCE:
            print(f"[EARLY STOP] {spec.name}|seed={spec.seed}")
            break

    write_json(history, history_path_for(spec))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return history


@torch.no_grad()
def predict_one_model_for_spec(model: nn.Module, model_dir: Path, spec: AblationSpec):
    model_dir = Path(model_dir)
    dpred = np.load(model_dir / "dpred_con.npy").astype(np.float32)
    X = normalize_features_for_spec(dpred, spec)
    X_t = torch.from_numpy(X).unsqueeze(0).to(DEVICE)
    model.eval()
    z = model.enc(X_t)
    logsig_pred = np.full((n_active,), LOGSIG_BG, dtype=np.float32)
    decode_indices = TRAIN_CELL_INDICES
    for start in range(0, decode_indices.size, cfg.CELL_CHUNK_INFER):
        end = min(decode_indices.size, start + cfg.CELL_CHUNK_INFER)
        idx = decode_indices[start:end]
        xyz = torch.from_numpy(cc_scaled[idx]).unsqueeze(0).to(DEVICE)
        y = model.dec(z, xyz).squeeze(0).detach().cpu().numpy()
        logsig_pred[idx] = y.astype(np.float32)
    sigma_pred = np.exp(logsig_pred).astype(np.float32)
    sigma_pred = np.clip(sigma_pred, cfg.SIGMA_CLIP[0], cfg.SIGMA_CLIP[1])
    sigma_pred[~TRAIN_CELL_MASK] = cfg.SIGMA_BG
    logsig_pred[~TRAIN_CELL_MASK] = LOGSIG_BG
    return logsig_pred, sigma_pred


def roughness_logsigma(logsig: np.ndarray) -> float:
    if knn_idx is None:
        return float("nan")
    arr = np.asarray(logsig, dtype=np.float64)
    roi = np.asarray(TRAIN_CELL_MASK, dtype=bool)
    idx = np.flatnonzero(roi)
    if idx.size == 0:
        return float("nan")
    nbr = knn_idx[idx]
    valid = roi[nbr]
    if not np.any(valid):
        return float("nan")
    src_vals = arr[idx][:, None]
    diffs = src_vals - arr[nbr]
    return float(np.mean((diffs[valid]) ** 2))


def anomaly_centroid_shift(logs_true: np.ndarray, logs_pred: np.ndarray):
    true_anom = np.abs(logs_true - LOGSIG_BG) > cfg.ANOM_LOG_THRESHOLD
    pred_anom = np.abs(logs_pred - LOGSIG_BG) > cfg.ANOM_LOG_THRESHOLD
    coords = cc_active_fwd[TRAIN_CELL_MASK]
    if not np.any(true_anom) or not np.any(pred_anom):
        return float("nan")
    c_true = coords[true_anom].mean(axis=0)
    c_pred = coords[pred_anom].mean(axis=0)
    return float(np.linalg.norm(c_pred - c_true))


def compute_metrics_roi_extended(sigma_true, logsig_pred, sigma_pred):
    logs_true_full = np.log(np.clip(np.asarray(sigma_true, dtype=np.float64), 1e-12, None))
    logs_pred_full = np.asarray(logsig_pred, dtype=np.float64)
    sig_true_full = np.asarray(sigma_true, dtype=np.float64)
    sig_pred_full = np.asarray(sigma_pred, dtype=np.float64)

    logs_true = logs_true_full[TRAIN_CELL_MASK]
    logs_pred = logs_pred_full[TRAIN_CELL_MASK]
    sig_true_roi = sig_true_full[TRAIN_CELL_MASK]
    sig_pred_roi = sig_pred_full[TRAIN_CELL_MASK]
    dlog = logs_pred - logs_true
    dsig = sig_pred_roi - sig_true_roi

    rmse_log = float(np.sqrt(np.mean(dlog**2)))
    mae_log = float(np.mean(np.abs(dlog)))
    rmse_sig = float(np.sqrt(np.mean(dsig**2)))
    mae_sig = float(np.mean(np.abs(dsig)))
    rel_l2 = float(np.linalg.norm(dsig) / max(np.linalg.norm(sig_true_roi), 1e-12))

    true_anom = np.abs(logs_true - LOGSIG_BG) > cfg.ANOM_LOG_THRESHOLD
    pred_anom = np.abs(logs_pred - LOGSIG_BG) > cfg.ANOM_LOG_THRESHOLD
    tp = int(np.sum(true_anom & pred_anom))
    fp = int(np.sum(~true_anom & pred_anom))
    fn = int(np.sum(true_anom & ~pred_anom))
    union = int(np.sum(true_anom | pred_anom))
    iou = float(tp / union) if union > 0 else float("nan")
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    f1 = float(2 * precision * recall / (precision + recall)) if np.isfinite(precision + recall) and (precision + recall) > 0 else float("nan")

    true_count = int(np.sum(true_anom))
    pred_count = int(np.sum(pred_anom))
    volume_rel = float((pred_count - true_count) / max(true_count, 1))

    return {
        "rmse_logsigma_roi": rmse_log,
        "mae_logsigma_roi": mae_log,
        "rmse_sigma_roi": rmse_sig,
        "mae_sigma_roi": mae_sig,
        "rel_l2_sigma_roi": rel_l2,
        "iou_anomaly_roi": iou,
        "precision_anomaly_roi": precision,
        "recall_anomaly_roi": recall,
        "f1_anomaly_roi": f1,
        "roughness_logsigma_true_roi": roughness_logsigma(logs_true_full),
        "roughness_logsigma_pred_roi": roughness_logsigma(logs_pred_full),
        "roughness_logsigma_error_roi": roughness_logsigma(logs_pred_full - logs_true_full),
        "anomaly_volume_true_cells": true_count,
        "anomaly_volume_pred_cells": pred_count,
        "anomaly_volume_rel_error": volume_rel,
        "anomaly_volume_abs_rel_error": abs(volume_rel),
        "anomaly_centroid_shift_m": anomaly_centroid_shift(logs_true, logs_pred),
        "forward_response_rel_l2": float("nan"),
    }


def load_trained_model(spec: AblationSpec):
    try:
        ckpt = torch.load(checkpoint_path_for(spec), map_location=DEVICE, weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path_for(spec), map_location=DEVICE)
    model = make_bigru_ablation_model(spec)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, ckpt


def choose_eval_dirs(limit: int | None = None):
    dirs = list(test_models)
    if limit is not None:
        dirs = dirs[: int(limit)]
    return dirs


def evaluate_single_spec(spec: AblationSpec, force: bool = False, eval_limit: int | None = None):
    csv_path = metrics_path_for(spec)
    summary_path = summary_path_for(spec)
    if csv_path.exists() and summary_path.exists() and not force:
        print(f"[SKIP EVAL] existing metrics: {csv_path}")
        return json.loads(summary_path.read_text(encoding="utf-8"))
    model, ckpt = load_trained_model(spec)
    pred_root = prediction_root_for(spec)
    pred_root.mkdir(parents=True, exist_ok=True)
    rows = []
    eval_dirs = choose_eval_dirs(eval_limit)
    for model_dir in tqdm(eval_dirs, desc=f"eval {spec.name}/seed{spec.seed}", mininterval=cfg.TQDM_MININTERVAL):
        logsig_pred, sigma_pred = predict_one_model_for_spec(model, model_dir, spec)
        sigma_true = np.load(Path(model_dir) / "conductivity_active.npy").astype(np.float32)
        metrics = compute_metrics_roi_extended(sigma_true, logsig_pred, sigma_pred)
        metrics.update(
            {
                "variant": spec.name,
                "label": spec.label,
                "group": spec.group,
                "seed": int(spec.seed),
                "model_id": Path(model_dir).name,
            }
        )
        rows.append(metrics)
        if cfg.SAVE_TEST_PREDICTIONS:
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


def summarize_rows(rows: list[dict], spec: AblationSpec, n_params: int):
    keys = [
        "rmse_logsigma_roi",
        "mae_logsigma_roi",
        "rmse_sigma_roi",
        "mae_sigma_roi",
        "rel_l2_sigma_roi",
        "iou_anomaly_roi",
        "precision_anomaly_roi",
        "recall_anomaly_roi",
        "f1_anomaly_roi",
        "roughness_logsigma_true_roi",
        "roughness_logsigma_pred_roi",
        "roughness_logsigma_error_roi",
        "anomaly_volume_abs_rel_error",
        "anomaly_centroid_shift_m",
        "forward_response_rel_l2",
    ]

    def nanmean(key):
        return float(np.nanmean([r[key] for r in rows]))

    out = {
        "variant": spec.name,
        "label": spec.label,
        "group": spec.group,
        "seed": int(spec.seed),
        "n_test": int(len(rows)),
        "n_params": int(n_params),
        "spec": asdict(spec),
    }
    for key in keys:
        out[f"mean_{key}"] = nanmean(key)
    return out


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(rows) == 0:
        return
    fieldnames = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_all_run_outputs(specs: list[AblationSpec]):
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
    write_csv(WORK_DIR / "tables" / "ablation_metrics_long.csv", metric_rows)
    write_csv(WORK_DIR / "tables" / "ablation_summary_by_seed.csv", summary_rows)
    write_json(
        {
            "work_dir": str(WORK_DIR),
            "data_root": str(CURRENT_DATA_ROOT),
            "cfg": asdict(cfg),
            "feature_names": list(FEATURE_NAMES),
            "variants": [asdict(s) for s in specs],
            "n_metric_rows": len(metric_rows),
            "n_summary_rows": len(summary_rows),
        },
        WORK_DIR / "tables" / "ablation_manifest.json",
    )
    return metric_rows, summary_rows


def make_specs(variant_names: list[str], seeds: list[int], include_sweep: bool) -> list[AblationSpec]:
    specs = []
    for name in variant_names:
        if name not in BASE_SPECS:
            raise KeyError(f"Unknown core variant: {name}")
        for seed in seeds:
            specs.append(replace(BASE_SPECS[name], seed=int(seed)))
    if include_sweep:
        existing = {(s.encoder_variant, s.decoder_variant, s.feature_mask, round(s.smooth_lambda, 8), s.seed) for s in specs}
        for lam in SMOOTHNESS_LAMBDAS:
            base = smoothness_spec(lam)
            for seed in seeds:
                spec = replace(base, seed=int(seed))
                key = (spec.encoder_variant, spec.decoder_variant, spec.feature_mask, round(spec.smooth_lambda, 8), spec.seed)
                if key not in existing:
                    specs.append(spec)
                    existing.add(key)
    return specs


def print_spec_table(specs: list[AblationSpec]):
    print("\nAblation runs:")
    for spec in specs:
        dropped = [name for name, keep in zip(FEATURE_NAMES, spec.feature_mask) if not keep]
        print(
            f"  {spec.name:<28s} seed={spec.seed} group={spec.group:<18s} "
            f"enc={spec.encoder_variant:<14s} dec={spec.decoder_variant:<13s} "
            f"lambda={spec.smooth_lambda:.3f} dropped={dropped or '-'}"
        )


def run_specs(specs: list[AblationSpec], args):
    summaries = []
    for spec in specs:
        history = train_single_spec(spec, force=args.force_retrain)
        summary = evaluate_single_spec(spec, force=args.force_reeval, eval_limit=args.eval_limit)
        summaries.append(summary)
        collect_all_run_outputs(specs)
    return summaries


def build_arg_parser():
    parser = argparse.ArgumentParser(description="BiGRU-DC3DInvNet ablation runner")
    parser.add_argument("--project-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--source-notebook", default="随机介质最新多架构对比.ipynb")
    parser.add_argument("--fwd-root", default="fwd_dcr_3d_outputs_5000_correct_1to3_anoms")
    parser.add_argument("--work-dir", default="paper_bigru_dc3dinvnet_ablation_20260521")
    parser.add_argument(
        "--split-source",
        default="dc3dinvnet_six_arch_benchmark_six_arch_logsigma_fusion_20260517_fwd_dcr_3d_outputs_5000_correct_1to3_anoms/split.json",
    )
    parser.add_argument("--arch-version", default="bigru_dc3dinvnet_ablation_20260521")
    parser.add_argument("--mode", choices=["list", "smoke", "full", "custom", "figures"], default="custom")
    parser.add_argument("--variants", default=",".join(CORE_VARIANTS))
    parser.add_argument("--seeds", default=",".join(str(x) for x in DEFAULT_SEEDS))
    parser.add_argument("--include-smoothness-sweep", action="store_true")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--n-cell-samples", type=int, default=8192)
    parser.add_argument("--cell-chunk-infer", type=int, default=65536)
    parser.add_argument("--fit-feature-n-models", type=int, default=500)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--split-seed", type=int, default=20260308)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--force-reeval", action="store_true")
    parser.add_argument("--no-save-predictions", action="store_true")
    parser.add_argument("--make-figures", action="store_true")
    parser.add_argument("--figure-script", default="make_bigru_ablation_figures.py")
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.mode == "figures":
        project_dir = Path(args.project_dir).resolve()
        work_dir = Path(args.work_dir)
        if not work_dir.is_absolute():
            work_dir = project_dir / work_dir
        fwd_root = Path(args.fwd_root)
        if not fwd_root.is_absolute():
            fwd_root = project_dir / fwd_root
        fig_script = Path(args.figure_script)
        if not fig_script.is_absolute():
            fig_script = project_dir / fig_script
        import subprocess

        subprocess.run(
            [sys.executable, str(fig_script), "--work-dir", str(work_dir), "--fwd-root", str(fwd_root)],
            check=True,
        )
        return 0

    if args.mode == "smoke":
        args.variants = "full,no_smoothness,concat_decoder_no_film"
        args.seeds = str(DEFAULT_SEEDS[0])
        args.include_smoothness_sweep = False
        args.epochs = 1
        args.n_cell_samples = 512
        args.train_limit = 2
        args.val_limit = 2
        args.test_limit = 2
        args.eval_limit = 2
        args.work_dir = str(Path(args.work_dir) / "_smoke")
        args.force_retrain = True
        args.force_reeval = True
    elif args.mode == "full":
        args.variants = ",".join(CORE_VARIANTS)
        args.include_smoothness_sweep = True

    variant_names = parse_csv_list(args.variants, CORE_VARIANTS)
    seeds = parse_seed_list(args.seeds)
    specs = make_specs(variant_names, seeds, include_sweep=args.include_smoothness_sweep)
    print_spec_table(specs)
    if args.mode == "list":
        return 0

    bootstrap_environment(args)
    run_specs(specs, args)
    collect_all_run_outputs(specs)

    if args.make_figures or args.mode == "figures":
        fig_script = Path(args.figure_script)
        if not fig_script.is_absolute():
            fig_script = Path(args.project_dir).resolve() / fig_script
        if fig_script.exists():
            import subprocess

            subprocess.run(
                [sys.executable, str(fig_script), "--work-dir", str(WORK_DIR), "--fwd-root", str(CURRENT_DATA_ROOT)],
                check=True,
            )
        else:
            print("[WARN] figure script not found:", fig_script)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
