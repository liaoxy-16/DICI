"""Self-contained Perturb-seq training and prediction pipeline."""

from __future__ import annotations
import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import PerturbConfig, OUTPUT_ROOT
from models.perturbation import CausalPerturbDAGCVAE

def ensure_dirs(config: PerturbConfig) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.model_dir.mkdir(parents=True, exist_ok=True)

CONTROL_PREFIX = "INTERGENIC"


def is_control_target(target: str) -> bool:
    parts = split_targets(target)
    return len(parts) == 0 or all(part.startswith(CONTROL_PREFIX) for part in parts)


def split_targets(target: str) -> List[str]:
    if target is None or pd.isna(target):
        return []
    return [part.strip() for part in str(target).split("+") if part.strip()]


def load_h5ad(h5ad_path: Path):
    return ad.read_h5ad(h5ad_path)


def normalize_log1p(X: np.ndarray, library_size: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    library = np.asarray(library_size, dtype=np.float32).reshape(-1, 1)
    library = np.maximum(library, 1.0)
    X = X / library * 1e4
    return np.log1p(X).astype(np.float32)


def standardize_train(X: np.ndarray, train_idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = X[train_idx].mean(axis=0, keepdims=True)
    std = X[train_idx].std(axis=0, keepdims=True)
    std = np.maximum(std, 1e-6)
    return ((X - mean) / std).astype(np.float32), mean.squeeze(0), std.squeeze(0)


def select_perturbation_targets(
    metadata: pd.DataFrame,
    min_cells_per_target: int,
) -> List[str]:
    single_targets = []
    for target, count in metadata["target"].value_counts().items():
        parts = split_targets(target)
        if len(parts) == 1 and not parts[0].startswith(CONTROL_PREFIX) and count >= min_cells_per_target:
            single_targets.append(parts[0])
    return sorted(set(single_targets))


def build_perturbation_matrix(metadata: pd.DataFrame, perturb_targets: Sequence[str]) -> np.ndarray:
    target_to_idx = {target: idx for idx, target in enumerate(perturb_targets)}
    P = np.zeros((len(metadata), len(perturb_targets)), dtype=np.float32)
    for row_idx, target in enumerate(metadata["target"].tolist()):
        for part in split_targets(target):
            idx = target_to_idx.get(part)
            if idx is not None:
                P[row_idx, idx] = 1.0
    return P


def select_genes(
    gene_names: Sequence[str],
    gene_metadata: pd.DataFrame,
    metadata: pd.DataFrame,
    perturb_targets: Sequence[str],
    max_genes: int,
) -> List[str]:
    gene_names = np.asarray(gene_names)
    gene_name_set = set(gene_names)
    selected = []
    selected_set = set()
    for gene in perturb_targets:
        if gene in gene_name_set and gene not in selected_set:
            selected.append(gene)
            selected_set.add(gene)

    if "ncells" in gene_metadata.columns:
        ranking = gene_metadata.reindex(gene_names)["ncells"].fillna(0).to_numpy(dtype=float)
    elif "ncounts" in gene_metadata.columns:
        ranking = gene_metadata.reindex(gene_names)["ncounts"].fillna(0).to_numpy(dtype=float)
    else:
        ranking = np.ones(len(gene_names), dtype=float)

    for idx in np.argsort(-ranking):
        gene = str(gene_names[idx])
        if gene.startswith("MT-") or gene.startswith("RPL") or gene.startswith("RPS"):
            continue
        if gene not in selected_set:
            selected.append(gene)
            selected_set.add(gene)
        if len(selected) >= max_genes:
            break

    return selected[:max_genes]


def split_by_targets(
    metadata: pd.DataFrame,
    perturb_targets: Sequence[str],
    seed: int,
    val_ratio: float,
    test_target_ratio: float,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    if test_target_ratio <= 0:
        heldout_targets = set()
    else:
        heldout_count = max(1, int(round(len(perturb_targets) * test_target_ratio)))
        heldout_targets = set(rng.choice(list(perturb_targets), size=heldout_count, replace=False))

    primary_target = []
    for target in metadata["target"].tolist():
        parts = [part for part in split_targets(target) if not part.startswith(CONTROL_PREFIX)]
        primary_target.append(parts[0] if len(parts) == 1 else None)

    primary_target = np.asarray(primary_target, dtype=object)
    is_single = np.asarray(
        [
            len([p for p in split_targets(t) if not p.startswith(CONTROL_PREFIX)]) == 1
            for t in metadata["target"]
        ]
    )
    is_test = is_single & np.isin(primary_target, list(heldout_targets))

    available = np.where(~is_test)[0]
    rng.shuffle(available)
    n_val = max(1, int(round(len(available) * val_ratio)))
    val_idx = available[:n_val]
    train_idx = available[n_val:]
    test_idx = np.where(is_test)[0]

    return {
        "train": np.sort(train_idx),
        "val": np.sort(val_idx),
        "test": np.sort(test_idx),
        "heldout_targets": np.asarray(sorted(heldout_targets), dtype=object),
    }


def split_by_cells_within_conditions(
    metadata: pd.DataFrame,
    perturb_targets: Sequence[str],
    seed: int,
    val_ratio: float,
    test_ratio: float,
) -> Dict[str, np.ndarray]:
    """Split cells inside each condition so every perturbation is seen in train and test."""
    rng = np.random.default_rng(seed)
    condition = []
    for target in metadata["target"].tolist():
        parts = [part for part in split_targets(target) if not part.startswith(CONTROL_PREFIX)]
        if len(parts) == 0:
            condition.append("control")
        elif len(parts) == 1 and parts[0] in perturb_targets:
            condition.append(parts[0])
        else:
            condition.append("other")
    condition = np.asarray(condition, dtype=object)

    train_parts = []
    val_parts = []
    test_parts = []
    for group in ["control"] + list(perturb_targets) + ["other"]:
        idx = np.where(condition == group)[0]
        if len(idx) == 0:
            continue
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_ratio))
        n_val = int(round(len(idx) * val_ratio))
        if group != "other" and len(idx) >= 3:
            n_test = max(1, n_test)
            n_val = max(1, n_val)
        n_test = min(n_test, max(len(idx) - 2, 0))
        n_val = min(n_val, max(len(idx) - n_test - 1, 0))
        test_parts.append(idx[:n_test])
        val_parts.append(idx[n_test : n_test + n_val])
        train_parts.append(idx[n_test + n_val :])

    def concat(parts):
        parts = [part for part in parts if len(part) > 0]
        if not parts:
            return np.asarray([], dtype=int)
        return np.sort(np.concatenate(parts).astype(int))

    return {
        "train": concat(train_parts),
        "val": concat(val_parts),
        "test": concat(test_parts),
        "heldout_targets": np.asarray([], dtype=object),
    }


def make_loaders(
    X: np.ndarray,
    P: np.ndarray,
    split: Dict[str, np.ndarray],
    batch_size: int,
    seed: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    generator = torch.Generator()
    generator.manual_seed(seed)

    def dataset(indices):
        return TensorDataset(
            torch.tensor(X[indices], dtype=torch.float32),
            torch.tensor(P[indices], dtype=torch.float32),
            torch.tensor(indices, dtype=torch.long),
        )

    train_loader = DataLoader(
        dataset(split["train"]),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(dataset(split["val"]), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(dataset(split["test"]), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def prepare_dixit_data(
    config,
    fixed_gene_names: Sequence[str] = None,
    fixed_perturb_targets: Sequence[str] = None,
) -> Dict[str, object]:
    adata = load_h5ad(config.h5ad_path)
    obs_names = list(adata.obs_names)
    gene_names = list(adata.var_names)
    gene_metadata = adata.var.copy()

    if "target" in adata.obs.columns:
        metadata = adata.obs.copy()
    else:
        metadata = pd.read_csv(config.cell_metadata_path, index_col=0).reindex(obs_names)

    metadata = metadata.copy()
    metadata["target"] = metadata["target"].astype(object)
    missing_rows = metadata.index[metadata["target"].isna()].tolist()
    if "perturbation" in metadata.columns:
        is_control_row = metadata["perturbation"].astype(str).str.lower().eq("control")
        metadata.loc[metadata["target"].isna() & is_control_row, "target"] = ""

    if metadata["target"].isna().any():
        missing = metadata.index[metadata["target"].isna()].tolist()[:5]
        raise ValueError(
            "Some cells have missing target labels and are not marked as control: "
            + ", ".join(missing)
        )
    if missing_rows:
        print(f">>> Treating {len(missing_rows)} missing control targets as no-perturbation cells.")

    if fixed_perturb_targets is None:
        perturb_targets = select_perturbation_targets(metadata, config.min_cells_per_target)
    else:
        perturb_targets = list(fixed_perturb_targets)
    P_full = build_perturbation_matrix(metadata, perturb_targets)
    if fixed_gene_names is None:
        selected_genes = select_genes(
            gene_names,
            gene_metadata,
            metadata,
            perturb_targets,
            config.max_genes,
        )
    else:
        selected_genes = list(fixed_gene_names)
    gene_to_col = {gene: idx for idx, gene in enumerate(gene_names)}
    gene_idx = np.asarray([gene_to_col[gene] for gene in selected_genes], dtype=int)
    selected_gene_to_idx = {gene: idx for idx, gene in enumerate(selected_genes)}
    perturb_gene_indices = np.asarray(
        [selected_gene_to_idx.get(target, -1) for target in perturb_targets],
        dtype=int,
    )
    X_selected = adata[:, gene_idx].X
    if sp.issparse(X_selected):
        X_selected = X_selected.toarray()
    library_size = metadata["ncounts"].to_numpy(dtype=np.float32)
    X_selected = normalize_log1p(X_selected, library_size)

    split_mode = getattr(config, "split_mode", "heldout_target")
    if split_mode == "heldout_target":
        split = split_by_targets(
            metadata,
            perturb_targets,
            config.seed,
            config.val_ratio,
            config.test_target_ratio,
        )
    elif split_mode == "seen_cell":
        split = split_by_cells_within_conditions(
            metadata,
            perturb_targets,
            config.seed,
            config.val_ratio,
            getattr(config, "cell_test_ratio", 0.15),
        )
    else:
        raise ValueError("config.split_mode must be 'heldout_target' or 'seen_cell'.")
    X_scaled, mean, std = standardize_train(X_selected, split["train"])

    control_mask = np.asarray([is_control_target(target) for target in metadata["target"]], dtype=bool)
    train_control_idx = np.intersect1d(split["train"], np.where(control_mask)[0])
    val_control_idx = np.intersect1d(split["val"], np.where(control_mask)[0])
    test_control_idx = np.intersect1d(split["test"], np.where(control_mask)[0])
    if len(train_control_idx) == 0:
        raise ValueError("No control/intergenic cells found in training split.")

    return {
        "X": X_scaled,
        "P": P_full,
        "metadata": metadata,
        "gene_names": selected_genes,
        "perturb_targets": perturb_targets,
        "perturb_gene_indices": perturb_gene_indices,
        "split": split,
        "control_mask": control_mask,
        "train_control_idx": train_control_idx,
        "val_control_idx": val_control_idx,
        "test_control_idx": test_control_idx,
        "mean": mean,
        "std": std,
    }

def compute_dag_penalty(A: torch.Tensor) -> torch.Tensor:
    A_sq = A * A
    expm_A = torch.linalg.matrix_exp(A_sq)
    return torch.trace(expm_A) - A.shape[0]


def hsic_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m = x.shape[0]
    if m < 3:
        return x.new_tensor(0.0)
    x = x.reshape(m, -1)
    y = y.reshape(m, -1)

    dist_x = torch.cdist(x, x, p=2).pow(2)
    dist_y = torch.cdist(y, y, p=2).pow(2)
    sigma_x = torch.median(dist_x.detach()) + 1e-5
    sigma_y = torch.median(dist_y.detach()) + 1e-5
    K = torch.exp(-dist_x / (2.0 * sigma_x))
    L = torch.exp(-dist_y / (2.0 * sigma_y))

    H = torch.eye(m, device=x.device) - torch.full((m, m), 1.0 / m, device=x.device)
    return torch.trace(K @ H @ L @ H) / float((m - 1) ** 2)


def kl_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp()) / mu.shape[0]


def sample_feature_keep_mask(x: torch.Tensor, drop_rate: float) -> torch.Tensor:
    if drop_rate <= 0:
        return torch.ones_like(x)
    keep_prob = max(0.0, min(1.0, 1.0 - float(drop_rate)))
    mask = torch.bernoulli(torch.full_like(x, keep_prob))
    empty_rows = mask.sum(dim=1) == 0
    if torch.any(empty_rows):
        random_cols = torch.randint(0, x.shape[1], (int(empty_rows.sum().item()),), device=x.device)
        mask[empty_rows] = 0.0
        mask[empty_rows, random_cols] = 1.0
    return mask


def make_encoder_input(
    x: torch.Tensor,
    target_mask_rate: float,
    encoder_dropout: float,
) -> torch.Tensor:
    x_encode = x * sample_feature_keep_mask(x, target_mask_rate)
    if encoder_dropout > 0:
        x_encode = torch.nn.functional.dropout(x_encode, p=float(encoder_dropout), training=True)
    return x_encode


def make_parent_input(x: torch.Tensor, parent_dropout: float) -> torch.Tensor:
    return x * sample_feature_keep_mask(x, parent_dropout)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_json(data: Dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def to_device(batch, device: torch.device):
    return tuple(x.to(device) for x in batch)


def minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    lo = np.nanmin(values)
    hi = np.nanmax(values)
    if hi <= lo:
        return np.zeros_like(values, dtype=float)
    return (values - lo) / (hi - lo)

@torch.no_grad()
def reconstruction_mse(model, loader, device: torch.device) -> float:
    model.eval()
    total = 0.0
    n = 0
    for x, p, _ in loader:
        x = x.to(device)
        p = p.to(device)
        x_hat, *_ = model.reconstruct(x, p, deterministic=True)
        total += torch.sum((x_hat - x) ** 2).item()
        n += x.numel()
    return total / max(n, 1)


def pearsonr_safe(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def spearmanr_safe(a: np.ndarray, b: np.ndarray) -> float:
    a_rank = pd.Series(np.asarray(a, dtype=float)).rank(method="average").to_numpy()
    b_rank = pd.Series(np.asarray(b, dtype=float)).rank(method="average").to_numpy()
    return pearsonr_safe(a_rank, b_rank)


def cosine_safe(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= 1e-12:
        return np.nan
    return float(np.dot(a, b) / denom)


def r2_safe(pred: np.ndarray, real: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=float)
    real = np.asarray(real, dtype=float)
    denom = np.sum((real - real.mean()) ** 2)
    if denom <= 1e-12:
        return np.nan
    return float(1.0 - np.sum((pred - real) ** 2) / denom)


def sign_accuracy(pred: np.ndarray, real: np.ndarray, mask: np.ndarray = None) -> float:
    pred = np.asarray(pred, dtype=float)
    real = np.asarray(real, dtype=float)
    if mask is None:
        mask = np.ones_like(real, dtype=bool)
    mask = np.asarray(mask, dtype=bool) & (np.abs(real) > 1e-12)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(np.sign(pred[mask]) == np.sign(real[mask])))


@torch.no_grad()
def evaluate_heldout_targets(
    model,
    X: np.ndarray,
    P: np.ndarray,
    metadata: pd.DataFrame,
    control_idx: np.ndarray,
    heldout_targets: Iterable[str],
    perturb_targets: List[str],
    gene_names: List[str],
    device: torch.device,
    max_control_cells: int = 1024,
) -> pd.DataFrame:
    model.eval()
    heldout_targets = list(heldout_targets)
    if len(heldout_targets) == 0:
        return pd.DataFrame(
            columns=[
                "target",
                "n_real_cells",
                "mse_mean_expression",
                "mse_delta",
                "pearson_mean_expression",
                "pearson_delta",
                "top20_delta_overlap",
            ]
        )

    target_to_col = {target: idx for idx, target in enumerate(perturb_targets)}
    control_idx = np.asarray(control_idx)
    if len(control_idx) > max_control_cells:
        control_idx = control_idx[:max_control_cells]

    x_control = torch.tensor(X[control_idx], dtype=torch.float32, device=device)
    control_mean = X[control_idx].mean(axis=0)
    rows = []
    for target in heldout_targets:
        target_col = target_to_col.get(target)
        if target_col is None:
            continue
        real_idx = np.where(metadata["target"].astype(str).to_numpy() == target)[0]
        if len(real_idx) == 0:
            continue
        p = torch.zeros((len(control_idx), len(perturb_targets)), dtype=torch.float32, device=device)
        p[:, target_col] = 1.0
        pred = model.predict_counterfactual(x_control, p, deterministic=True).cpu().numpy()
        pred_mean = pred.mean(axis=0)
        real_mean = X[real_idx].mean(axis=0)
        real_delta = real_mean - control_mean
        pred_delta = pred_mean - control_mean
        rows.append(
            {
                "target": target,
                "n_real_cells": int(len(real_idx)),
                "mse_mean_expression": float(np.mean((pred_mean - real_mean) ** 2)),
                "mse_delta": float(np.mean((pred_delta - real_delta) ** 2)),
                "pearson_mean_expression": pearsonr_safe(pred_mean, real_mean),
                "pearson_delta": pearsonr_safe(pred_delta, real_delta),
                "top20_delta_overlap": topk_overlap(pred_delta, real_delta, k=min(20, len(gene_names))),
            }
        )
    return pd.DataFrame(rows)


def topk_overlap(pred_delta: np.ndarray, real_delta: np.ndarray, k: int) -> float:
    pred_top = set(np.argsort(-np.abs(pred_delta))[:k].tolist())
    real_top = set(np.argsort(-np.abs(real_delta))[:k].tolist())
    return float(len(pred_top & real_top) / max(k, 1))


def evaluate_predicted_perturbation(
    predicted_cells: np.ndarray,
    X: np.ndarray,
    metadata: pd.DataFrame,
    control_idx: np.ndarray,
    target: str,
    gene_names: Sequence[str],
    top_ks: Tuple[int, ...] = (20, 50),
) -> Tuple[Dict[str, float], pd.DataFrame]:
    predicted_cells = np.asarray(predicted_cells, dtype=np.float32)
    if predicted_cells.ndim != 2:
        raise ValueError("predicted_cells must be a 2D matrix: cells x genes.")

    gene_names = list(gene_names)
    if predicted_cells.shape[1] != len(gene_names):
        raise ValueError(
            f"Prediction has {predicted_cells.shape[1]} genes, but gene_names has {len(gene_names)}."
        )

    target_values = metadata["target"].astype(str).to_numpy()
    real_idx = np.where(target_values == str(target))[0]
    if len(real_idx) == 0:
        raise ValueError(f"No real cells found for target {target}.")

    control_idx = np.asarray(control_idx, dtype=int)
    if len(control_idx) == 0:
        raise ValueError("No control cells available for evaluation.")
    control_idx = control_idx[: predicted_cells.shape[0]]

    pred_mean = predicted_cells.mean(axis=0)
    real_mean = X[real_idx].mean(axis=0)
    control_mean = X[control_idx].mean(axis=0)
    pred_delta = pred_mean - control_mean
    real_delta = real_mean - control_mean

    metrics: Dict[str, float] = {
        "target": target,
        "n_pred_cells": int(predicted_cells.shape[0]),
        "n_real_cells": int(len(real_idx)),
        "n_control_cells": int(len(control_idx)),
        "mse_mean_expression": float(np.mean((pred_mean - real_mean) ** 2)),
        "mae_mean_expression": float(np.mean(np.abs(pred_mean - real_mean))),
        "pearson_mean_expression": pearsonr_safe(pred_mean, real_mean),
        "spearman_mean_expression": spearmanr_safe(pred_mean, real_mean),
        "mse_delta": float(np.mean((pred_delta - real_delta) ** 2)),
        "rmse_delta": float(np.sqrt(np.mean((pred_delta - real_delta) ** 2))),
        "mae_delta": float(np.mean(np.abs(pred_delta - real_delta))),
        "pearson_delta": pearsonr_safe(pred_delta, real_delta),
        "spearman_delta": spearmanr_safe(pred_delta, real_delta),
        "cosine_delta": cosine_safe(pred_delta, real_delta),
        "r2_delta": r2_safe(pred_delta, real_delta),
        "sign_accuracy_delta_all_nonzero": sign_accuracy(pred_delta, real_delta),
    }

    for k in top_ks:
        k = min(int(k), len(gene_names))
        real_top_mask = np.zeros(len(gene_names), dtype=bool)
        real_top_mask[np.argsort(-np.abs(real_delta))[:k]] = True
        metrics[f"top{k}_delta_overlap"] = topk_overlap(pred_delta, real_delta, k)
        metrics[f"sign_accuracy_real_top{k}"] = sign_accuracy(pred_delta, real_delta, real_top_mask)

    gene_metrics = pd.DataFrame(
        {
            "gene": gene_names,
            "predicted_mean_expression_scaled": pred_mean,
            "real_mean_expression_scaled": real_mean,
            "control_mean_expression_scaled": control_mean,
            "predicted_delta_scaled": pred_delta,
            "real_delta_scaled": real_delta,
            "delta_error_scaled": pred_delta - real_delta,
            "abs_delta_error_scaled": np.abs(pred_delta - real_delta),
            "abs_real_delta_scaled": np.abs(real_delta),
            "abs_predicted_delta_scaled": np.abs(pred_delta),
            "same_delta_direction": np.sign(pred_delta) == np.sign(real_delta),
        }
    ).sort_values("abs_real_delta_scaled", ascending=False)

    return metrics, gene_metrics


def save_edge_matrix(model, gene_names: List[str], path) -> None:
    A = model.get_edge_gate().detach().cpu().numpy()
    pd.DataFrame(A, index=gene_names, columns=gene_names).to_csv(path)

def group_delta_loss(
    model,
    X_tensor: torch.Tensor,
    train_control_idx: torch.Tensor,
    target_indices,
    available_target_indices: torch.Tensor,
    device: torch.device,
    max_groups: int = 6,
    cells_per_group: int = 128,
) -> torch.Tensor:
    if available_target_indices.numel() == 0:
        return torch.tensor(0.0, device=device)

    selected_count = min(max_groups, int(available_target_indices.numel()))
    selected_pos = torch.randperm(int(available_target_indices.numel()), device=device)[:selected_count]
    selected_targets = available_target_indices[selected_pos]
    losses = []
    for target_idx_tensor in selected_targets:
        target_idx = int(target_idx_tensor.item())
        real_idx = target_indices[target_idx]
        if real_idx.numel() < 5:
            continue
        n_control = min(cells_per_group, int(train_control_idx.numel()))
        n_real = min(cells_per_group, int(real_idx.numel()))
        control_pos = torch.randint(0, int(train_control_idx.numel()), (n_control,), device=device)
        real_pos = torch.randint(0, int(real_idx.numel()), (n_real,), device=device)

        x_control = X_tensor[train_control_idx[control_pos]]
        x_real = X_tensor[real_idx[real_pos]]
        p = torch.zeros((x_control.shape[0], len(target_indices)), dtype=torch.float32, device=device)
        p[:, target_idx] = 1.0

        x_pred = model.counterfactual(x_control, p, deterministic=True)
        pred_delta = x_pred.mean(dim=0) - x_control.mean(dim=0)
        real_delta = x_real.mean(dim=0) - x_control.mean(dim=0)
        losses.append(F.mse_loss(pred_delta, real_delta))

    if not losses:
        return torch.tensor(0.0, device=device)
    return torch.stack(losses).mean()


@torch.no_grad()
def validation_target_delta_metrics(
    model,
    X_all: np.ndarray,
    metadata: pd.DataFrame,
    control_idx: np.ndarray,
    val_idx: np.ndarray,
    perturb_targets,
    device: torch.device,
    max_control_cells: int = 1024,
) -> dict:
    model.eval()
    target_values = metadata["target"].astype(str).to_numpy()
    val_idx_set = set(np.asarray(val_idx).tolist())
    control_idx = np.asarray(control_idx, dtype=int)[:max_control_cells]
    if len(control_idx) == 0:
        return {
            "val_delta_mse": np.nan,
            "val_delta_mae": np.nan,
            "val_delta_r2": np.nan,
            "val_delta_pearson": np.nan,
            "val_delta_top20_overlap": np.nan,
            "n_val_delta_targets": 0,
        }

    x_control = torch.tensor(X_all[control_idx], dtype=torch.float32, device=device)
    control_mean = X_all[control_idx].mean(axis=0)
    mse_values = []
    mae_values = []
    r2_values = []
    pearson_values = []
    top20_values = []

    for target in perturb_targets:
        real_idx = np.where(target_values == str(target))[0]
        real_idx = np.asarray([idx for idx in real_idx if idx in val_idx_set], dtype=int)
        if len(real_idx) < 5:
            continue

        p = torch.zeros((len(control_idx), len(perturb_targets)), dtype=torch.float32, device=device)
        p[:, perturb_targets.index(target)] = 1.0
        pred = model.predict_counterfactual(x_control, p, deterministic=True).cpu().numpy()
        pred_delta = pred.mean(axis=0) - control_mean
        real_delta = X_all[real_idx].mean(axis=0) - control_mean

        mse_values.append(float(np.mean((pred_delta - real_delta) ** 2)))
        mae_values.append(float(np.mean(np.abs(pred_delta - real_delta))))
        r2_values.append(r2_safe(pred_delta, real_delta))
        pearson_values.append(pearsonr_safe(pred_delta, real_delta))
        top20_values.append(topk_overlap(pred_delta, real_delta, k=min(20, X_all.shape[1])))

    return {
        "val_delta_mse": float(np.mean(mse_values)) if mse_values else np.nan,
        "val_delta_mae": float(np.mean(mae_values)) if mae_values else np.nan,
        "val_delta_r2": float(np.nanmean(r2_values)) if r2_values else np.nan,
        "val_delta_pearson": float(np.nanmean(pearson_values)) if pearson_values else np.nan,
        "val_delta_top20_overlap": float(np.mean(top20_values)) if top20_values else np.nan,
        "n_val_delta_targets": int(len(mse_values)),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train causal perturbation DAG-CVAE.")
    parser.add_argument("--split", required=True, choices=["seen", "unseen"])
    parser.add_argument("--max-genes", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--test-target-ratio", type=float, default=None)
    parser.add_argument(
        "--split-mode",
        choices=["heldout_target", "seen_cell"],
        default=None,
        help="heldout_target keeps entire perturbation targets unseen; seen_cell splits cells within every condition.",
    )
    parser.add_argument("--cell-test-ratio", type=float, default=None)
    parser.add_argument("--dag-weight-max", type=float, default=None)
    parser.add_argument("--group-delta-weight", type=float, default=None)
    parser.add_argument("--group-delta-every", type=int, default=None)
    parser.add_argument("--group-delta-max-groups", type=int, default=None)
    parser.add_argument("--group-delta-cells-per-group", type=int, default=None)
    parser.add_argument("--l1-weight-max", type=float, default=None)
    parser.add_argument("--kl-c-weight", type=float, default=None)
    parser.add_argument("--kl-u-weight", type=float, default=None)
    parser.add_argument("--hsic-weight", type=float, default=None)
    parser.add_argument("--u-scale", type=float, default=None)
    parser.add_argument("--perturb-scale", type=float, default=None)
    parser.add_argument("--delta-output-scale", type=float, default=None)
    parser.add_argument("--knockdown-do-value", type=float, default=None)
    parser.add_argument("--parent-dropout", type=float, default=None)
    parser.add_argument("--encoder-dropout", type=float, default=None)
    parser.add_argument("--target-mask-rate", type=float, default=None)
    parser.add_argument("--init-model-path", type=str, default=None)
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        help="Fine-tune only intervention/decoder parameters from an initialized checkpoint.",
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--model-dir", type=str, default=None)
    return parser.parse_args()


def build_config_from_args(args=None) -> PerturbConfig:
    args = parse_args() if args is None else args
    config = PerturbConfig()
    config.split_mode = "seen_cell" if args.split == "seen" else "heldout_target"
    config.output_dir = OUTPUT_ROOT / "perturbation" / args.split
    config.model_dir = config.output_dir / "models"
    if args.max_genes is not None:
        config.max_genes = args.max_genes
    if args.max_epochs is not None:
        config.max_epochs = args.max_epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.lr is not None:
        config.lr = args.lr
    if args.test_target_ratio is not None:
        config.test_target_ratio = args.test_target_ratio
    if args.split_mode is not None:
        config.split_mode = args.split_mode
    if args.cell_test_ratio is not None:
        config.cell_test_ratio = args.cell_test_ratio
    if args.dag_weight_max is not None:
        config.dag_weight_max = args.dag_weight_max
    if args.group_delta_weight is not None:
        config.group_delta_weight = args.group_delta_weight
    if args.group_delta_every is not None:
        config.group_delta_every = args.group_delta_every
    if args.group_delta_max_groups is not None:
        config.group_delta_max_groups = args.group_delta_max_groups
    if args.group_delta_cells_per_group is not None:
        config.group_delta_cells_per_group = args.group_delta_cells_per_group
    if args.l1_weight_max is not None:
        config.l1_weight_max = args.l1_weight_max
    if args.kl_c_weight is not None:
        config.kl_c_weight = args.kl_c_weight
    if args.kl_u_weight is not None:
        config.kl_u_weight = args.kl_u_weight
    if args.hsic_weight is not None:
        config.hsic_weight = args.hsic_weight
    if args.u_scale is not None:
        config.u_scale = args.u_scale
    if args.perturb_scale is not None:
        config.perturb_scale = args.perturb_scale
    if args.delta_output_scale is not None:
        config.delta_output_scale = args.delta_output_scale
    if args.knockdown_do_value is not None:
        config.knockdown_do_value = args.knockdown_do_value
    if args.parent_dropout is not None:
        config.parent_dropout = args.parent_dropout
    if args.encoder_dropout is not None:
        config.encoder_dropout = args.encoder_dropout
    if args.target_mask_rate is not None:
        config.target_mask_rate = args.target_mask_rate
    config.init_model_path = Path(args.init_model_path) if args.init_model_path is not None else None
    config.freeze_encoder = bool(args.freeze_encoder)
    if args.output_dir is not None:
        config.output_dir = Path(args.output_dir)
    if args.model_dir is not None:
        config.model_dir = Path(args.model_dir)
    return config


def train(config: PerturbConfig = None):
    if config is None:
        config = build_config_from_args()
    ensure_dirs(config)
    set_seed(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Using device: {device}")
    print(">>> Preparing Dixit/Regev perturbation data...")
    data = prepare_dixit_data(config)
    X = data["X"]
    P = data["P"]
    metadata = data["metadata"]
    gene_names = data["gene_names"]
    perturb_targets = data["perturb_targets"]
    perturb_gene_indices = data["perturb_gene_indices"]
    split = data["split"]
    train_control_idx = data["train_control_idx"]
    val_control_idx = data["val_control_idx"]
    if len(val_control_idx) == 0:
        val_control_idx = train_control_idx
    X_tensor_for_delta = torch.tensor(X, dtype=torch.float32, device=device)
    train_control_idx_tensor = torch.tensor(train_control_idx, dtype=torch.long, device=device)
    train_idx_set = set(np.asarray(split["train"], dtype=int).tolist())
    target_values = metadata["target"].astype(str).to_numpy()
    train_target_indices = []
    available_target_indices = []
    for target_idx, target in enumerate(perturb_targets):
        real_idx = np.where(target_values == str(target))[0]
        real_idx = np.asarray([idx for idx in real_idx if idx in train_idx_set], dtype=np.int64)
        train_target_indices.append(torch.tensor(real_idx, dtype=torch.long, device=device))
        if len(real_idx) >= 5:
            available_target_indices.append(target_idx)
    available_target_indices = torch.tensor(available_target_indices, dtype=torch.long, device=device)

    train_loader, val_loader, test_loader = make_loaders(
        X,
        P,
        split,
        config.batch_size,
        config.seed,
    )
    del test_loader

    print(f">>> Genes: {len(gene_names)}")
    print(f">>> Perturbation targets: {len(perturb_targets)}")
    print(f">>> Train/Val/Test cells: {len(split['train'])}/{len(split['val'])}/{len(split['test'])}")
    print(f">>> Split mode: {config.split_mode}")
    print(f">>> Held-out targets: {', '.join(split['heldout_targets'].tolist())}")
    print(f">>> DAG weight max: {config.dag_weight_max}")
    print(f">>> Group delta weight: {config.group_delta_weight}")
    print(
        f">>> Group delta schedule: every {config.group_delta_every} batch(es), "
        f"max_groups={config.group_delta_max_groups}, cells_per_group={config.group_delta_cells_per_group}"
    )
    print(f">>> L1 weight max: {config.l1_weight_max}")
    print(f">>> LR: {config.lr}")
    print(f">>> Knockdown do value: {config.knockdown_do_value}")
    print(
        f">>> u_scale: {config.u_scale}; perturb_scale: {config.perturb_scale}; "
        f"delta_output_scale: {config.delta_output_scale}; hsic_weight: {config.hsic_weight}"
    )

    model = CausalPerturbDAGCVAE(
        num_genes=len(gene_names),
        num_perturbations=len(perturb_targets),
        latent_dim_c=config.latent_dim_c,
        latent_dim_u=config.latent_dim_u,
        perturb_dim=config.perturb_dim,
        hidden_dim=config.hidden_dim,
        u_scale=config.u_scale,
        perturb_scale=config.perturb_scale,
        perturb_gene_indices=perturb_gene_indices,
        knockdown_do_value=config.knockdown_do_value,
    ).to(device)
    if getattr(config, "init_model_path", None) is not None:
        init_model_path = Path(config.init_model_path)
        try:
            state_dict = torch.load(init_model_path, map_location=device, weights_only=True)
        except TypeError:
            state_dict = torch.load(init_model_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f">>> Initialized from: {init_model_path}")
    if getattr(config, "freeze_encoder", False):
        for module in [model.enc_c, model.mu_c, model.logvar_c, model.enc_u, model.mu_u, model.logvar_u]:
            for param in module.parameters():
                param.requires_grad = False
        print(">>> Frozen encoder parameters for fine-tuning.")
    optimizer = torch.optim.Adam((param for param in model.parameters() if param.requires_grad), lr=config.lr)

    log_rows = []
    best_score = None
    best_state = None

    for epoch in range(config.max_epochs):
        model.train()
        progress = min(1.0, max(0.0, epoch / max(config.max_epochs // 2, 1)))
        dag_weight = config.dag_weight_max * progress
        l1_weight = config.l1_weight_max * progress

        epoch_loss = 0.0
        epoch_mse = 0.0
        for batch_idx, batch in enumerate(train_loader):
            x, p, _ = to_device(batch, device)
            optimizer.zero_grad()

            x_encode = make_encoder_input(x, config.target_mask_rate, config.encoder_dropout)
            x_parents = make_parent_input(x, config.parent_dropout)
            x_hat, A, mu_c, logvar_c, mu_u, logvar_u, z_c, z_u, _ = model(
                x,
                p,
                x_encode=x_encode,
                x_for_parents=x_parents,
            )

            mse = F.mse_loss(x_hat, x)
            dag_loss = compute_dag_penalty(A) if dag_weight > 0 else x.new_tensor(0.0)
            loss = (
                mse
                + config.kl_c_weight * kl_normal(mu_c, logvar_c)
                + config.kl_u_weight * kl_normal(mu_u, logvar_u)
                + config.hsic_weight * hsic_loss(z_c, z_u)
                + dag_weight * dag_loss
                + l1_weight * torch.norm(A, p=1)
            )

            if (
                config.group_delta_weight > 0
                and config.group_delta_every > 0
                and batch_idx % config.group_delta_every == 0
            ):
                loss = loss + config.group_delta_weight * group_delta_loss(
                    model,
                    X_tensor_for_delta,
                    train_control_idx_tensor,
                    train_target_indices,
                    available_target_indices,
                    device,
                    max_groups=config.group_delta_max_groups,
                    cells_per_group=config.group_delta_cells_per_group,
                )

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_mse += mse.item()

        val_mse = reconstruction_mse(model, val_loader, device)
        val_delta = validation_target_delta_metrics(
            model,
            X,
            metadata,
            val_control_idx,
            split["val"],
            perturb_targets,
            device,
        )
        if config.dag_weight_max > 0:
            dag_penalty = float(compute_dag_penalty(model.get_edge_gate()).detach().cpu())
        else:
            dag_penalty = 0.0
        row = {
            "epoch": epoch + 1,
            "train_loss": epoch_loss / max(len(train_loader), 1),
            "train_mse": epoch_mse / max(len(train_loader), 1),
            "val_mse": val_mse,
            "val_delta_mse": val_delta["val_delta_mse"],
            "val_delta_mae": val_delta["val_delta_mae"],
            "val_delta_r2": val_delta["val_delta_r2"],
            "val_delta_pearson": val_delta["val_delta_pearson"],
            "val_delta_top20_overlap": val_delta["val_delta_top20_overlap"],
            "n_val_delta_targets": val_delta["n_val_delta_targets"],
            "dag_penalty": dag_penalty,
            "edge_l1": float(torch.norm(model.get_edge_gate(), p=1).detach().cpu()),
        }
        log_rows.append(row)
        pd.DataFrame(log_rows).to_csv(config.output_dir / "training_log.csv", index=False)

        score = row["val_delta_mse"] if np.isfinite(row["val_delta_mse"]) else val_mse
        if best_score is None or score < best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, config.model_dir / "best_causal_perturb_dag_cvae.pt")

        if (epoch + 1) % config.log_every == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1:03d}/{config.max_epochs} | "
                f"loss={row['train_loss']:.4f} | train_mse={row['train_mse']:.4f} | "
                f"val_mse={row['val_mse']:.4f} | val_delta_mse={row['val_delta_mse']:.4f} | "
                f"val_delta_r={row['val_delta_pearson']:.4f} | dag={row['dag_penalty']:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    model_path = config.model_dir / "best_causal_perturb_dag_cvae.pt"
    torch.save(model.state_dict(), model_path)
    pd.DataFrame(log_rows).to_csv(config.output_dir / "training_log.csv", index=False)
    save_edge_matrix(model, gene_names, config.output_dir / "edge_score_matrix_gene_to_gene.csv")

    if config.save_heldout_metrics:
        eval_df = evaluate_heldout_targets(
            model,
            X,
            P,
            metadata,
            train_control_idx,
            split["heldout_targets"],
            perturb_targets,
            gene_names,
            device,
        )
        eval_df.to_csv(config.output_dir / "heldout_target_metrics.csv", index=False)

    save_json(
        {
            "gene_names": gene_names,
            "perturb_targets": perturb_targets,
            "perturb_gene_indices": perturb_gene_indices.tolist(),
            "heldout_targets": split["heldout_targets"].tolist(),
            # Store a portable path relative to the run folder so checkpoints remain
            # loadable after cloning the repository to another machine.
            "model_path": Path(os.path.relpath(model_path, config.output_dir)).as_posix(),
            "num_train_cells": int(len(split["train"])),
            "num_val_cells": int(len(split["val"])),
            "num_test_cells": int(len(split["test"])),
            "split_mode": config.split_mode,
            "val_ratio": float(config.val_ratio),
            "test_target_ratio": float(config.test_target_ratio),
            "cell_test_ratio": float(config.cell_test_ratio),
            "dag_weight_max": float(config.dag_weight_max),
            "group_delta_weight": float(config.group_delta_weight),
            "group_delta_every": int(config.group_delta_every),
            "group_delta_max_groups": int(config.group_delta_max_groups),
            "group_delta_cells_per_group": int(config.group_delta_cells_per_group),
            "l1_weight_max": float(config.l1_weight_max),
            "lr": float(config.lr),
            "kl_c_weight": float(config.kl_c_weight),
            "kl_u_weight": float(config.kl_u_weight),
            "hsic_weight": float(config.hsic_weight),
            "u_scale": float(config.u_scale),
            "perturb_scale": float(config.perturb_scale),
            "delta_output_scale": float(config.delta_output_scale),
            "knockdown_do_value": float(config.knockdown_do_value),
            "parent_dropout": float(config.parent_dropout),
            "encoder_dropout": float(config.encoder_dropout),
            "target_mask_rate": float(config.target_mask_rate),
            "init_model_path": str(config.init_model_path) if getattr(config, "init_model_path", None) else None,
            "freeze_encoder": bool(getattr(config, "freeze_encoder", False)),
            "model_selection_metric": "val_delta_mse",
            "mean": data["mean"].tolist(),
            "std": data["std"].tolist(),
        },
        config.output_dir / "run_metadata.json",
    )

    print(f">>> Saved model to {model_path}")
    print(f">>> Saved metrics to {config.output_dir / 'heldout_target_metrics.csv'}")


def main() -> None:
    args = parse_args()
    train(build_config_from_args(args))


if __name__ == "__main__":
    main()
