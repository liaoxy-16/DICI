"""GWAS training entry point: five-fold DualZ-CVAE with the HSIC(mu-only) objective.

The task data preparation, cross-validation, checkpoint schema, and training objective
are kept together here so a clean checkout needs no hidden implementation directory.
"""
from __future__ import annotations

import argparse
import copy
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import GWAS_DATASETS, OUTPUT_ROOT
from models.gwas import CausalDataset, DualZ_CVAE, hsic_loss_calc

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPS = 1e-8


@dataclass
class PreparedSNPData:
    x_tensor: torch.Tensor
    y_tensor: torch.Tensor
    y_se_tensor: torch.Tensor
    feature_names: List[str]
    feature_weights: np.ndarray
    feature_neglog10p: np.ndarray
    feature_stds: np.ndarray
    target_column: str
    target_se_column: str
    target_disease: str
    category: str
    scale_factor: float
    num_rows: int

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _ensure_columns_exist(df: pd.DataFrame, columns: Sequence[str], df_name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        missing_str = ", ".join(missing[:10])
        raise KeyError(f"{df_name} is missing required columns: {missing_str}")

def load_prepared_task_csv(
    data_path: str,
    target_disease: str,
    category: str,
    scale_factor: float,
    min_y_se: float,
    feature_weight_strength: float = 0.35,
    selected_metabolites: Optional[Sequence[str]] = None,
) -> PreparedSNPData:
    """Load the clean CSV produced by export_model_data.py."""
    df = pd.read_csv(data_path)
    target_beta_scaled = f"{target_disease}_beta_scaled"
    target_se_scaled = f"{target_disease}_se_scaled"

    if selected_metabolites is None:
        feature_names = [
            column[: -len("_beta_scaled")]
            for column in df.columns
            if column.endswith("_beta_scaled") and column != target_beta_scaled
        ]
    else:
        feature_names = list(selected_metabolites)

    if not feature_names:
        raise ValueError(f"No metabolite beta_scaled columns were found in {data_path}.")

    x_columns = [f"{metabolite}_beta_scaled" for metabolite in feature_names]
    _ensure_columns_exist(df, x_columns + [target_beta_scaled, target_se_scaled], "Task CSV")

    filled_df = df.copy()
    filled_df[x_columns] = filled_df[x_columns].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    filled_df[target_beta_scaled] = pd.to_numeric(filled_df[target_beta_scaled], errors="coerce").fillna(0.0)
    filled_df[target_se_scaled] = pd.to_numeric(filled_df[target_se_scaled], errors="coerce").fillna(
        min_y_se * scale_factor
    )
    filled_df[target_se_scaled] = filled_df[target_se_scaled].clip(lower=min_y_se * scale_factor)

    x_scaled = filled_df[x_columns].to_numpy(dtype=np.float32)
    y_scaled = filled_df[[target_beta_scaled]].to_numpy(dtype=np.float32)
    y_se_scaled = filled_df[[target_se_scaled]].to_numpy(dtype=np.float32)

    feature_weights = []
    feature_neglog10p = []
    for metabolite in feature_names:
        weight_col = f"{metabolite}_feature_weight"
        neglog_col = f"{metabolite}_neglog10p"
        feature_weights.append(
            float(pd.to_numeric(filled_df[weight_col], errors="coerce").dropna().iloc[0])
            if weight_col in filled_df.columns and not pd.to_numeric(filled_df[weight_col], errors="coerce").dropna().empty
            else 1.0
        )
        feature_neglog10p.append(
            float(pd.to_numeric(filled_df[neglog_col], errors="coerce").dropna().iloc[0])
            if neglog_col in filled_df.columns and not pd.to_numeric(filled_df[neglog_col], errors="coerce").dropna().empty
            else 0.0
        )

    feature_stds = np.std(x_scaled, axis=0, ddof=0).astype(np.float32)

    return PreparedSNPData(
        x_tensor=torch.tensor(x_scaled, dtype=torch.float32),
        y_tensor=torch.tensor(y_scaled, dtype=torch.float32),
        y_se_tensor=torch.tensor(y_se_scaled, dtype=torch.float32),
        feature_names=feature_names,
        feature_weights=np.asarray(feature_weights, dtype=np.float32),
        feature_neglog10p=np.asarray(feature_neglog10p, dtype=np.float32),
        feature_stds=feature_stds,
        target_column=target_beta_scaled,
        target_se_column=target_se_scaled,
        target_disease=target_disease,
        category=category,
        scale_factor=float(scale_factor),
        num_rows=int(x_scaled.shape[0]),
    )

def to_device_tensor(values: np.ndarray, device: str) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, device=device)

def weighted_feature_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    feature_weights: torch.Tensor,
) -> torch.Tensor:
    return ((prediction - target) ** 2 * feature_weights.unsqueeze(0)).mean()

def current_anneal_weights(epoch_idx: int, anneal_epochs: int, hsic_weight_max: float, kl_weight_max: float) -> Tuple[float, float]:
    if anneal_epochs <= 0:
        return hsic_weight_max, kl_weight_max

    progress = min(1.0, float(epoch_idx + 1) / float(anneal_epochs))
    return hsic_weight_max * progress, kl_weight_max * progress

def checkpoint_payload(
    model_state_dict: Dict[str, torch.Tensor],
    config: Dict[str, Any],
    prepared_data: PreparedSNPData,
    fold: int,
    best_epoch: int,
    best_val_core_loss: float,
    train_size: int,
    val_size: int,
) -> Dict[str, Any]:
    cpu_state = {key: value.detach().cpu().clone() for key, value in model_state_dict.items()}
    return {
        "format_version": 2,
        "state_dict": cpu_state,
        "config": copy.deepcopy(config),
        "metadata": {
            "fold": int(fold),
            "best_epoch": int(best_epoch),
            "best_val_core_loss": float(best_val_core_loss),
            "train_size": int(train_size),
            "val_size": int(val_size),
            "feature_names": list(prepared_data.feature_names),
            "feature_weights": prepared_data.feature_weights.tolist(),
            "feature_neglog10p": prepared_data.feature_neglog10p.tolist(),
            "feature_stds": prepared_data.feature_stds.tolist(),
            "target_disease": prepared_data.target_disease,
            "category": prepared_data.category,
            "target_column": prepared_data.target_column,
            "target_se_column": prepared_data.target_se_column,
            "scale_factor": float(prepared_data.scale_factor),
            "num_rows": int(prepared_data.num_rows),
        },
    }

def save_checkpoint(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(payload, path)

def load_checkpoint(path: str, device: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    try:
        loaded = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        loaded = torch.load(path, map_location=device)

    if isinstance(loaded, dict) and "state_dict" in loaded:
        metadata = loaded.get("metadata", {})
        return loaded["state_dict"], {"config": loaded.get("config", {}), "metadata": metadata}

    if isinstance(loaded, dict):
        return loaded, {"config": {}, "metadata": {}}

    raise TypeError(f"Unsupported checkpoint format for '{path}'.")

def fold_weight_from_metadata(metadata: Dict[str, Any]) -> float:
    fold_meta = metadata.get("metadata", {})
    best_val_core_loss = fold_meta.get("best_val_core_loss")
    if best_val_core_loss is None:
        return 1.0

    best_val_core_loss = float(best_val_core_loss)
    if not np.isfinite(best_val_core_loss):
        return 1.0
    return 1.0 / max(best_val_core_loss, 1e-6)

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optimized SNP MR training pipeline.")
    parser.add_argument("--target", choices=["t2d", "amd"], required=True)
    parser.add_argument("--data-path", default=str(Path(__file__).resolve().parents[2] / "data" / "gwas" / "t2d_amino_acids_data.csv"))
    parser.add_argument("--model-save-dir", default="./models_t2d")
    parser.add_argument("--target-disease", default="t2d")
    parser.add_argument("--category", default="Amino_Acids")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--latent-dim-c", type=int, default=2)
    parser.add_argument("--latent-dim-u", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-epochs", type=int, default=800)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--anneal-epochs", type=int, default=200)
    parser.add_argument("--hsic-weight-max", type=float, default=2.0)
    parser.add_argument("--latent-indep-weight-max", type=float, default=0.2)
    parser.add_argument("--kl-weight-max", type=float, default=0.01)
    parser.add_argument("--x-recon-weight", type=float, default=50.0)
    parser.add_argument("--feature-weight-strength", type=float, default=0.35)
    parser.add_argument("--scale-factor", type=float, default=10.0)
    parser.add_argument("--min-y-se", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=20)
    return parser

def train_and_save_kfold(prepared_data: PreparedSNPData, args: argparse.Namespace) -> None:
    target_dir = os.path.join(args.model_save_dir, f"target_{args.target_disease}")
    os.makedirs(target_dir, exist_ok=True)

    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    feature_weights = torch.tensor(prepared_data.feature_weights, dtype=torch.float32, device=DEVICE)

    for fold_index, (train_idx, val_idx) in enumerate(kf.split(prepared_data.x_tensor), start=1):
        model_path = os.path.join(target_dir, f"model_fold_{fold_index}.pt")
        log_path = os.path.join(target_dir, f"training_log_fold_{fold_index}.csv")

        train_dataset = CausalDataset(
            prepared_data.x_tensor[train_idx],
            prepared_data.y_tensor[train_idx],
            prepared_data.y_se_tensor[train_idx],
        )
        val_dataset = CausalDataset(
            prepared_data.x_tensor[val_idx],
            prepared_data.y_tensor[val_idx],
            prepared_data.y_se_tensor[val_idx],
        )

        train_batch_size = min(args.batch_size, len(train_dataset))
        val_batch_size = min(args.batch_size, len(val_dataset))

        train_loader = DataLoader(
            train_dataset,
            batch_size=train_batch_size,
            shuffle=True,
            drop_last=False,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=val_batch_size,
            shuffle=False,
            drop_last=False,
        )

        model = DualZ_CVAE(
            input_dim=prepared_data.x_tensor.shape[1],
            latent_dim_c=args.latent_dim_c,
            latent_dim_u=args.latent_dim_u,
        ).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=12)

        history: List[Dict[str, float]] = []
        best_state = None
        best_epoch = 0
        best_val_core_loss = float("inf")
        patience_counter = 0

        for epoch in range(args.max_epochs):
            train_metrics = train_one_epoch(model, train_loader, optimizer, epoch, args, feature_weights)
            val_metrics = validate(model, val_loader, epoch, args, feature_weights)
            current_core_loss = val_metrics["mse_y"] + args.x_recon_weight * val_metrics["mse_x_weighted"]

            history.append(
                {
                    "epoch": epoch + 1,
                    "train_total": train_metrics["total"],
                    "train_mse_y": train_metrics["mse_y"],
                    "train_mse_x_weighted": train_metrics["mse_x_weighted"],
                    "train_mse_x_raw": train_metrics["mse_x_raw"],
                    "train_latent_indep": train_metrics["latent_indep"],
                    "val_total": val_metrics["total"],
                    "val_mse_y": val_metrics["mse_y"],
                    "val_mse_x_weighted": val_metrics["mse_x_weighted"],
                    "val_mse_x_raw": val_metrics["mse_x_raw"],
                    "val_latent_indep": val_metrics["latent_indep"],
                    "val_core_loss": current_core_loss,
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )

            if (epoch + 1) % args.log_interval == 0 or epoch == 0:
                print(
                    f"Fold {fold_index:02d} Epoch {epoch + 1:03d} | "
                    f"train_total={train_metrics['total']:.4f} "
                    f"val_total={val_metrics['total']:.4f} "
                    f"val_core={current_core_loss:.4f}"
                )

            if epoch >= args.anneal_epochs:
                scheduler.step(current_core_loss)
                if current_core_loss < best_val_core_loss:
                    best_val_core_loss = current_core_loss
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                    best_epoch = epoch + 1
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= args.patience:
                    print(f"Fold {fold_index:02d} early stopped at epoch {epoch + 1}.")
                    break

        if best_state is None:
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = args.max_epochs
            best_val_core_loss = history[-1]["val_core_loss"]

        payload = checkpoint_payload(
            model_state_dict=best_state,
            config=vars(args),
            prepared_data=prepared_data,
            fold=fold_index,
            best_epoch=best_epoch,
            best_val_core_loss=best_val_core_loss,
            train_size=len(train_idx),
            val_size=len(val_idx),
        )
        save_checkpoint(model_path, payload)
        pd.DataFrame(history).to_csv(log_path, index=False)
        print(
            f"Saved fold {fold_index} checkpoint to {model_path} "
            f"(best_epoch={best_epoch}, best_val_core={best_val_core_loss:.4f})."
        )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def latent_independence_weight(epoch_idx: int, args) -> float:
    if args.anneal_epochs <= 0:
        return args.latent_indep_weight_max
    progress = min(1.0, float(epoch_idx + 1) / float(args.anneal_epochs))
    return args.latent_indep_weight_max * progress

def train_one_epoch(model, loader, optimizer, epoch_idx, args, feature_weights) -> Dict[str, float]:
    model.train()
    metrics = {key: 0.0 for key in ["mse_y", "mse_x_weighted", "mse_x_raw", "kl_c", "kl_u", "latent_indep", "total"]}
    _, kl_weight = current_anneal_weights(epoch_idx, args.anneal_epochs, args.hsic_weight_max, args.kl_weight_max)
    latent_weight = latent_independence_weight(epoch_idx, args)
    steps = max(len(loader), 1)
    for x_batch, y_batch, y_se_batch in loader:
        x_batch, y_batch, y_se_batch = x_batch.to(DEVICE), y_batch.to(DEVICE), y_se_batch.to(DEVICE)
        optimizer.zero_grad()
        y_hat, x_hat_c, mu_c, logvar_c, mu_u, logvar_u, _ = model(x_batch, y_batch)
        safe_se_sq = torch.clamp(y_se_batch.pow(2), min=args.min_y_se ** 2)
        mse_y = torch.mean(((y_hat - y_batch) ** 2) / safe_se_sq)
        mse_x_raw = nn.functional.mse_loss(x_hat_c, x_batch)
        mse_x_weighted = weighted_feature_mse(x_hat_c, x_batch, feature_weights)
        kl_c = -0.5 * torch.sum(1 + logvar_c - mu_c.pow(2) - logvar_c.exp()) / x_batch.size(0)
        kl_u = -0.5 * torch.sum(1 + logvar_u - mu_u.pow(2) - logvar_u.exp()) / x_batch.size(0)
        latent_indep = hsic_loss_calc(mu_c, mu_u)
        loss = mse_y + args.x_recon_weight * mse_x_weighted + kl_weight * (kl_c + kl_u) + latent_weight * latent_indep
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        for key, value in {"mse_y": mse_y, "mse_x_weighted": mse_x_weighted, "mse_x_raw": mse_x_raw,
                           "kl_c": kl_c, "kl_u": kl_u, "latent_indep": latent_indep, "total": loss}.items():
            metrics[key] += float(value.detach().item())
    return {key: value / steps for key, value in metrics.items()}

@torch.no_grad()
def validate(model, loader, epoch_idx, args, feature_weights) -> Dict[str, float]:
    model.eval()
    metrics = {key: 0.0 for key in ["mse_y", "mse_x_weighted", "mse_x_raw", "kl_c", "kl_u", "latent_indep", "total"]}
    _, kl_weight = current_anneal_weights(epoch_idx, args.anneal_epochs, args.hsic_weight_max, args.kl_weight_max)
    latent_weight = latent_independence_weight(epoch_idx, args)
    steps = max(len(loader), 1)
    for x_batch, y_batch, y_se_batch in loader:
        x_batch, y_batch, y_se_batch = x_batch.to(DEVICE), y_batch.to(DEVICE), y_se_batch.to(DEVICE)
        y_hat, x_hat_c, mu_c, logvar_c, mu_u, logvar_u, _ = model(x_batch, y_batch)
        safe_se_sq = torch.clamp(y_se_batch.pow(2), min=args.min_y_se ** 2)
        mse_y = torch.mean(((y_hat - y_batch) ** 2) / safe_se_sq)
        mse_x_raw = nn.functional.mse_loss(x_hat_c, x_batch)
        mse_x_weighted = weighted_feature_mse(x_hat_c, x_batch, feature_weights)
        kl_c = -0.5 * torch.sum(1 + logvar_c - mu_c.pow(2) - logvar_c.exp()) / x_batch.size(0)
        kl_u = -0.5 * torch.sum(1 + logvar_u - mu_u.pow(2) - logvar_u.exp()) / x_batch.size(0)
        latent_indep = hsic_loss_calc(mu_c, mu_u)
        loss = mse_y + args.x_recon_weight * mse_x_weighted + kl_weight * (kl_c + kl_u) + latent_weight * latent_indep
        for key, value in {"mse_y": mse_y, "mse_x_weighted": mse_x_weighted, "mse_x_raw": mse_x_raw,
                           "kl_c": kl_c, "kl_u": kl_u, "latent_indep": latent_indep, "total": loss}.items():
            metrics[key] += float(value.detach().item())
    return {key: value / steps for key, value in metrics.items()}


def main() -> None:
    args = build_parser().parse_args()
    task = GWAS_DATASETS[args.target]
    args.data_path = str(task["data_file"])
    args.model_save_dir = str(OUTPUT_ROOT / "gwas" / f"models_{args.target}")
    args.target_disease = args.target
    args.category = "Amino_Acids" if args.target == "t2d" else "Fatty_Acids"
    if not Path(args.data_path).is_file():
        raise FileNotFoundError(f"GWAS input not found: {args.data_path}")
    set_seed(args.seed)
    prepared = load_prepared_task_csv(
        data_path=args.data_path,
        target_disease=args.target_disease,
        category=args.category,
        scale_factor=args.scale_factor,
        min_y_se=args.min_y_se,
        feature_weight_strength=args.feature_weight_strength,
    )
    print(f"Training target={args.target}, category={args.category}, metabolites={len(prepared.feature_names)}, samples={prepared.num_rows}, device={DEVICE}")
    train_and_save_kfold(prepared, args)


if __name__ == "__main__":
    main()
