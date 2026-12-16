"""Generate model-internal Perturb-seq counterfactual predictions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT, PerturbConfig
from data_utils import perturbation_input_paths, validate_inputs
from models.perturbation import CausalPerturbDAGCVAE
from train.train_perturbation import load_json, prepare_dixit_data, set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["seen", "unseen"])
    parser.add_argument("--target", default=None, help="Perturbation target; omitted means all trained targets.")
    parser.add_argument("--all-targets", action="store_true")
    parser.add_argument("--n-control", type=int, default=1024)
    parser.add_argument("--delta-output-scale", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    return parser


def load_state_dict(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


@torch.no_grad()
def predict_target(model, target, perturb_targets, x_control, control_mean, gene_names, output_dir):
    perturb = torch.zeros((x_control.shape[0], len(perturb_targets)), dtype=torch.float32, device=x_control.device)
    perturb[:, perturb_targets.index(target)] = 1.0
    prediction = model.predict_counterfactual(x_control, perturb, deterministic=True).cpu().numpy()
    scale = float(getattr(model, "delta_output_scale", 1.0))
    if abs(scale - 1.0) > 1e-12:
        prediction = control_mean.reshape(1, -1) + scale * (prediction - control_mean.reshape(1, -1))

    mean = prediction.mean(axis=0)
    delta = mean - control_mean
    pd.DataFrame(prediction, columns=gene_names).to_csv(output_dir / f"{target}_predicted_cells.csv", index=False)
    pd.DataFrame({
        "gene": gene_names,
        "predicted_mean_expression_scaled": mean,
        "control_mean_expression_scaled": control_mean,
        "predicted_delta_scaled": delta,
        "abs_predicted_delta_scaled": np.abs(delta),
    }).sort_values("abs_predicted_delta_scaled", ascending=False).to_csv(
        output_dir / f"{target}_predicted_delta_genes.csv", index=False
    )


def main() -> None:
    args = build_parser().parse_args()
    validate_inputs(perturbation_input_paths())
    config = PerturbConfig()
    output_dir = args.output_dir or (OUTPUT_ROOT / "perturbation" / args.split)
    model_dir = args.model_dir or (output_dir / "models")
    metadata_path = output_dir / "run_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Training metadata not found: {metadata_path}. Train this split first.")
    run_meta = load_json(metadata_path)
    stored_model_path = run_meta.get("model_path")
    model_path = Path(stored_model_path) if stored_model_path else Path("best_causal_perturb_dag_cvae.pt")
    if not model_path.is_absolute():
        model_path = metadata_path.parent / model_path
    if not model_path.is_file():
        model_path = model_dir / Path(stored_model_path or "best_causal_perturb_dag_cvae.pt").name
    if not model_path.is_file():
        raise FileNotFoundError(f"Perturb-seq checkpoint not found: {model_path}")

    config.output_dir = output_dir
    config.model_dir = model_dir
    config.split_mode = run_meta.get("split_mode", "seen_cell" if args.split == "seen" else "heldout_target")
    for key in ("val_ratio", "test_target_ratio", "cell_test_ratio", "u_scale", "perturb_scale", "delta_output_scale", "knockdown_do_value"):
        if key in run_meta:
            setattr(config, key, run_meta[key])
    if args.delta_output_scale is not None:
        config.delta_output_scale = args.delta_output_scale

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gene_names = run_meta["gene_names"]
    perturb_targets = run_meta["perturb_targets"]
    data = prepare_dixit_data(config, fixed_gene_names=gene_names, fixed_perturb_targets=perturb_targets)
    if config.split_mode == "seen_cell" and len(data.get("test_control_idx", [])):
        control_pool = data["test_control_idx"]
        control_label = "test control"
    else:
        control_pool = data["train_control_idx"]
        control_label = "training control"
    if len(control_pool) == 0:
        raise ValueError("No control cells are available for counterfactual prediction.")

    if args.target is not None:
        if args.target not in perturb_targets:
            raise ValueError(f"{args.target} is not present in the trained target list.")
        targets = [args.target]
    else:
        targets = list(perturb_targets)

    model = CausalPerturbDAGCVAE(
        num_genes=len(gene_names),
        num_perturbations=len(perturb_targets),
        latent_dim_c=config.latent_dim_c,
        latent_dim_u=config.latent_dim_u,
        perturb_dim=config.perturb_dim,
        hidden_dim=config.hidden_dim,
        u_scale=config.u_scale,
        perturb_scale=config.perturb_scale,
        perturb_gene_indices=run_meta.get("perturb_gene_indices", data["perturb_gene_indices"].tolist()),
        knockdown_do_value=config.knockdown_do_value,
    ).to(device)
    model.load_state_dict(load_state_dict(model_path, device))
    model.delta_output_scale = config.delta_output_scale
    model.eval()

    selected = np.asarray(control_pool[:max(1, args.n_control)], dtype=np.int64)
    X = data["X"]
    x_control = torch.tensor(X[selected], dtype=torch.float32, device=device)
    control_mean = X[selected].mean(axis=0)
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    for target in targets:
        predict_target(model, target, perturb_targets, x_control, control_mean, gene_names, prediction_dir)
        print(f"Saved counterfactual prediction for {target} to {prediction_dir}")
    print(f"Loaded {model_path}; using {len(selected)} {control_label} cells.")


if __name__ == "__main__":
    main()
