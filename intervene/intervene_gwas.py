"""Estimate model-internal local GWAS effects using saved cross-validation folds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import GWAS_DATASETS, OUTPUT_ROOT
from data_utils import gwas_input_path, validate_inputs
from models.gwas import DualZ_CVAE
from train.train_gwas import DEVICE, fold_weight_from_metadata, load_checkpoint, load_prepared_task_csv

EPS = 1e-8


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=["t2d", "amd"])
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--latent-dim-c", type=int, default=2)
    parser.add_argument("--latent-dim-u", type=int, default=2)
    parser.add_argument("--num-samples-z", type=int, default=None)
    parser.add_argument("--scale-factor", type=float, default=10.0)
    parser.add_argument("--min-y-se", type=float, default=1e-4)
    parser.add_argument("--feature-weight-strength", type=float, default=0.35)
    parser.add_argument("--delta-ratio", type=float, default=0.5)
    parser.add_argument("--min-delta", type=float, default=0.05)
    return parser


def _load_models(model_dir: Path, target: str, args: argparse.Namespace, data_path: Path):
    disease = target
    target_dir = model_dir / f"target_{disease}"
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {target_dir}. Train this task first.")
    paths = [target_dir / f"model_fold_{fold}.pt" for fold in range(1, args.n_splits + 1)]
    paths = [path for path in paths if path.is_file()]
    if not paths:
        raise FileNotFoundError(f"No fold checkpoints found under {target_dir}.")

    first_state, first_info = load_checkpoint(str(paths[0]), DEVICE)
    first_meta = first_info.get("metadata", {})
    first_config = first_info.get("config", {})
    prepared = load_prepared_task_csv(
        data_path=str(data_path),
        target_disease=first_meta.get("target_disease", disease),
        category=first_meta.get("category", "Amino_Acids" if target == "t2d" else "Fatty_Acids"),
        scale_factor=float(first_meta.get("scale_factor", first_config.get("scale_factor", args.scale_factor))),
        min_y_se=args.min_y_se,
        feature_weight_strength=args.feature_weight_strength,
        selected_metabolites=first_meta.get("feature_names"),
    )
    x_data = prepared.x_tensor.to(DEVICE)
    y_data = prepared.y_tensor.to(DEVICE)
    models = []
    stats_c = []
    stats_u = []
    fold_weights = []
    meta_rows = []
    for path in paths:
        state, info = load_checkpoint(str(path), DEVICE)
        cfg = info.get("config", {})
        model = DualZ_CVAE(
            input_dim=x_data.shape[1],
            latent_dim_c=int(cfg.get("latent_dim_c", args.latent_dim_c)),
            latent_dim_u=int(cfg.get("latent_dim_u", args.latent_dim_u)),
        ).to(DEVICE)
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            mu_c, _ = model.encode_c(x_data, y_data)
            mu_u, _ = model.encode_u(x_data, y_data)
        weight = fold_weight_from_metadata(info)
        models.append(model)
        stats_c.append(mu_c)
        stats_u.append(mu_u)
        fold_weights.append(weight)
        meta_rows.append({
            "fold": int(info.get("metadata", {}).get("fold", len(meta_rows) + 1)),
            "model_path": str(path),
            "fold_weight": weight,
            "best_val_core_loss": info.get("metadata", {}).get("best_val_core_loss", np.nan),
        })
    weights = np.asarray(fold_weights, dtype=np.float64)
    if not np.isfinite(weights).all() or np.all(weights <= 0):
        weights = np.ones(len(models), dtype=np.float64)
    weights = weights / weights.sum()
    return prepared, x_data, models, stats_c, stats_u, weights, meta_rows


@torch.no_grad()
def estimate_local_effect(models, stats_c, stats_u, x_eval, source_index, num_samples, delta, fold_weights):
    n_samples = x_eval.shape[0]
    per_fold = []
    for model, mu_c, mu_u in zip(models, stats_c, stats_u):
        if mu_c.shape[0] == 0:
            raise ValueError("Cannot estimate effects from an empty data set.")
        indices = torch.randint(0, mu_c.shape[0], (n_samples * num_samples,), device=x_eval.device)
        zc, zu = mu_c[indices], mu_u[indices]
        x_plus = x_eval.clone()
        x_minus = x_eval.clone()
        x_plus[:, source_index] += delta
        x_minus[:, source_index] -= delta
        y_plus = model.decode_y(zc, zu, x_plus.repeat_interleave(num_samples, dim=0))
        y_minus = model.decode_y(zc, zu, x_minus.repeat_interleave(num_samples, dim=0))
        slope = (y_plus - y_minus) / (2.0 * delta)
        per_fold.append(float(slope.reshape(n_samples, num_samples, -1).mean(dim=1).mean().item()))
    weights = np.asarray(fold_weights, dtype=np.float64)
    if len(weights) != len(per_fold) or np.all(weights <= 0):
        weights = np.ones(len(per_fold), dtype=np.float64)
    effect = float(np.average(per_fold, weights=weights))
    variance = float(np.average((np.asarray(per_fold) - effect) ** 2, weights=weights))
    return effect, float(np.sqrt(max(variance, 0.0))), per_fold


def main() -> None:
    args = build_parser().parse_args()
    data_path = gwas_input_path(args.target)
    validate_inputs([data_path])
    model_dir = args.model_dir or (OUTPUT_ROOT / "gwas" / f"models_{args.target}")
    output_dir = args.output_dir or (OUTPUT_ROOT / "gwas" / f"inference_{args.target}")
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared, x_eval, models, stats_c, stats_u, fold_weights, fold_meta = _load_models(
        model_dir, args.target, args, data_path
    )
    num_samples = args.num_samples_z if args.num_samples_z is not None else (100 if args.target == "t2d" else 200)
    feature_stds = np.maximum(prepared.feature_stds, args.min_delta)
    summary_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    for source_idx, metabolite in enumerate(prepared.feature_names):
        delta = max(float(feature_stds[source_idx]) * args.delta_ratio, args.min_delta)
        effect, fold_std, per_fold = estimate_local_effect(
            models, stats_c, stats_u, x_eval, source_idx, num_samples, delta, fold_weights
        )
        summary_rows.append({
            "Metabolite": metabolite,
            "Causal_Effect": effect,
            "AbsEffect": abs(effect),
            "FoldStd": fold_std,
            "Stability": abs(effect) / (fold_std + EPS),
            "Delta": delta,
            "MedianNegLog10P": float(prepared.feature_neglog10p[source_idx]),
            "FeatureWeight": float(prepared.feature_weights[source_idx]),
        })
        for fold_index, value in enumerate(per_fold, start=1):
            fold_rows.append({
                "Metabolite": metabolite,
                "Fold": fold_index,
                "Effect": value,
                "FoldWeight": float(fold_weights[fold_index - 1]),
            })

    summary = pd.DataFrame(summary_rows).sort_values("AbsEffect", ascending=False)
    fold_table = pd.DataFrame(fold_rows)
    target = prepared.target_disease
    summary.to_csv(output_dir / f"causal_effects_{target}.csv", index=False)
    fold_table.to_csv(output_dir / f"causal_effects_foldwise_{target}.csv", index=False)
    pd.DataFrame(fold_meta).to_csv(output_dir / f"model_fold_weights_{target}.csv", index=False)
    summary.to_csv(output_dir / f"causal_list_sorted_{target}.csv", index=False)
    print(f"Saved model-internal effects to {output_dir}; no MR comparison or independent evaluation was run.")


if __name__ == "__main__":
    main()
