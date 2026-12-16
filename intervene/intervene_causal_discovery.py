"""Run model-internal interventions for causal-discovery checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CAUSAL_DATASETS, HELA_TRAINING, IRMA_TRAINING, OUTPUT_ROOT
from data_utils import causal_input_paths, validate_inputs
from models.causal_discovery import build_model, dream4_CausalDAG_CVAE
from train.train_causal_discovery import full_skeleton, load_cigarettes_data, load_dream4_network, make_outcome_skeleton


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True,
                        choices=["fmri", "dream4", "hela", "irma", "cigarettes_sw", "concrete"])
    parser.add_argument("--subdataset", default=None, help="DREAM4 network name, HeLa name, or IRMA switch.")
    parser.add_argument("--repeat", type=int, default=1, help="FMRI repeat number (1-10).")
    parser.add_argument("--source", nargs="+", default=None, help="One or more intervention variables; omit for all pairs.")
    parser.add_argument("--do-value", type=float, default=None,
                        help="Set selected source(s) to this value on the model input scale; compare with factual reconstruction.")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--allow-missing-seeds", action="store_true")
    return parser


def load_state(path: Path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


@torch.no_grad()
def intervention_prediction(model, x_observed, source_indices, do_values):
    zc, zu, *_ = model.encode_latents(x_observed, deterministic=True)
    x_do = x_observed.clone()
    for source_idx, value in zip(source_indices, do_values):
        x_do[:, source_idx] = float(value)
    prediction, _ = model.decode_with_latents(x_do, zc, zu)
    return prediction


def effect_frame(model, x_eval, variables, selected_sources=None, do_value=None):
    source_ids = list(range(len(variables))) if selected_sources is None else selected_sources
    rows = []
    if len(source_ids) > 1 and selected_sources is not None:
        source_name = "+".join(variables[i] for i in source_ids)
        if do_value is None:
            y_plus = intervention_prediction(model, x_eval, source_ids, [1.0] * len(source_ids))
            y_minus = intervention_prediction(model, x_eval, source_ids, [-1.0] * len(source_ids))
            delta = (y_plus - y_minus) * 0.5
            contrast = "joint do(sources=+1) vs joint do(sources=-1)"
        else:
            zc, zu, *_ = model.encode_latents(x_eval, deterministic=True)
            factual, _ = model.decode_with_latents(x_eval, zc, zu)
            intervened = intervention_prediction(model, x_eval, source_ids, [do_value] * len(source_ids))
            delta = intervened - factual
            contrast = f"joint do(sources={float(do_value):g}) vs model factual reconstruction"
        matrix = np.zeros((1, len(variables)), dtype=np.float32)
        rows = []
        for target_idx, target in enumerate(variables):
            if target_idx in source_ids:
                continue
            value = float(delta[:, target_idx].mean().cpu())
            sd = float(delta[:, target_idx].std(unbiased=False).cpu())
            matrix[0, target_idx] = value
            rows.append({"source": source_name, "target": target, "mean_target_change": value,
                         "effect_sd": sd, "contrast": contrast})
        return pd.DataFrame(matrix, index=[source_name], columns=variables), pd.DataFrame(rows)
    matrix = np.zeros((len(variables), len(variables)), dtype=np.float32)
    for source_idx in source_ids:
        if do_value is None:
            y_plus = intervention_prediction(model, x_eval, [source_idx], [1.0])
            y_minus = intervention_prediction(model, x_eval, [source_idx], [-1.0])
            delta = (y_plus - y_minus) * 0.5
            contrast = "do(source=+1) vs do(source=-1)"
        else:
            zc, zu, *_ = model.encode_latents(x_eval, deterministic=True)
            factual, _ = model.decode_with_latents(x_eval, zc, zu)
            intervened = intervention_prediction(model, x_eval, [source_idx], [do_value])
            delta = intervened - factual
            contrast = f"do(source={float(do_value):g}) vs model factual reconstruction"
        for target_idx, target in enumerate(variables):
            if target_idx == source_idx:
                continue
            value = float(delta[:, target_idx].mean().cpu())
            sd = float(delta[:, target_idx].std(unbiased=False).cpu())
            matrix[source_idx, target_idx] = value
            rows.append({"source": variables[source_idx], "target": target,
                         "mean_target_change": value,
                         "effect_sd": sd, "contrast": contrast})
    return pd.DataFrame(matrix, index=variables, columns=variables), pd.DataFrame(rows)


def load_dream4_model(path, metadata, device):
    model = dream4_CausalDAG_CVAE(
        num_vars=len(metadata["variables"]), skeleton_mask=full_skeleton(len(metadata["variables"]), device),
        latent_dim_c=metadata.get("latent_dim_c", 16), latent_dim_u=metadata.get("latent_dim_u", 4),
        hidden_dim=metadata.get("hidden_dim", 64), dropout=metadata.get("dropout", 0.1),
    ).to(device)
    # Training anneals this runtime attribute to temperature_min; it is not a
    # parameter in the state dict, so restore it from the training manifest.
    model.edge_temperature = float(metadata.get("temperature_min", 0.5))
    model.load_state_dict(load_state(path, device))
    model.eval()
    return model


def run_dream4(args, device):
    train_root = CAUSAL_DATASETS["dream4"]["expression_dir"]
    model_root = args.input_dir or OUTPUT_ROOT / "causal_discovery" / "dream4" / "models"
    results_root = args.results_dir or OUTPUT_ROOT / "causal_discovery" / "dream4" / "intervention"
    if not model_root.is_dir():
        raise FileNotFoundError(f"DREAM4 checkpoint directory missing: {model_root}")
    directories = [model_root / args.subdataset] if args.subdataset else sorted(p for p in model_root.iterdir() if p.is_dir())
    for network_dir in directories:
        metadata_path = network_dir / "metadata.json"
        if not metadata_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        variables = metadata["variables"]
        xdf, _ = load_dream4_network(train_root / network_dir.name, standardize=True)
        x_eval = torch.tensor(xdf[variables].values, dtype=torch.float32, device=device)
        seeds = metadata.get("seeds", [])
        matrices = []
        rows = []
        for seed in seeds:
            checkpoint = network_dir / f"model_seed_{seed}.pt"
            if not checkpoint.is_file():
                if args.allow_missing_seeds:
                    continue
                raise FileNotFoundError(f"Missing DREAM4 model: {checkpoint}")
            model = load_dream4_model(checkpoint, metadata, device)
            selected = _resolve_sources(args.source, variables)
            matrix, table = effect_frame(model, x_eval, variables, selected, args.do_value)
            matrices.append(matrix.values)
            table.insert(0, "seed", seed)
            rows.append(table)
        if not matrices:
            raise FileNotFoundError(f"No checkpoints available for {network_dir.name}.")
        out = results_root / network_dir.name
        out.mkdir(parents=True, exist_ok=True)
        mean = np.mean(np.stack(matrices), axis=0)
        pd.DataFrame(mean, index=matrix.index, columns=variables).to_csv(out / "causal_effects_source_to_target.csv")
        pd.concat(rows, ignore_index=True).to_csv(out / "causal_effects_by_seed.csv", index=False)
        print(f"Saved DREAM4 {network_dir.name} intervention results to {out}")


def _resolve_sources(source_names, variables):
    if source_names is None:
        return None
    missing = [name for name in source_names if name not in variables]
    if missing:
        raise ValueError(f"Unknown intervention variable(s): {', '.join(missing)}")
    return [variables.index(name) for name in source_names]


def run_tabular_single(args, device):
    key = args.dataset
    output = OUTPUT_ROOT / "causal_discovery" / key
    model_dir = args.input_dir or output / ("models" if key != "concrete" else "models")
    result_dir = args.results_dir or output / "intervention"
    if key == "cigarettes_sw":
        frame, _, means, stds = load_cigarettes_data(CAUSAL_DATASETS[key]["data_file"])
        names = frame.columns.tolist()
        skeleton_np = make_outcome_skeleton(names, "packs")
        model_paths = sorted(model_dir.glob("cigarettes_packs_income_pc_sparse_seed_*.pt"),
                             key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
        model_kw = {"latent_dim_c": 4, "latent_dim_u": 2, "zc_scale": 0.45, "u_scale": 0.03,
                    "edge_init_mean": -5.0, "edge_init_std": 0.02}
        model_name = "cigarettes_sw"
    else:
        source = CAUSAL_DATASETS["concrete"]["data_file"]
        raw = pd.read_csv(source).apply(pd.to_numeric, errors="raise")
        names = raw.columns.tolist()
        scaler_path = OUTPUT_ROOT / "causal_discovery" / "concrete" / "results" / "data_standardization.csv"
        if scaler_path.is_file():
            scaler = pd.read_csv(scaler_path, index_col=0).reindex(names)
            means, stds = scaler["mean"], scaler["std"].replace(0, 1.0)
        else:
            means, stds = raw.mean(axis=0), raw.std(axis=0, ddof=0).replace(0, 1.0)
        frame = (raw - means) / stds
        skeleton_np = make_outcome_skeleton(names, "Concrete compressive strength")
        model_paths = [model_dir / "concrete_xy_xedges_dag_cvae.pt"] if (model_dir / "concrete_xy_xedges_dag_cvae.pt").is_file() else []
        model_kw = {}
        model_name = "concrete"
    if not model_paths:
        raise FileNotFoundError(f"No {key} checkpoints found in {model_dir}. Train the model first.")
    result_dir.mkdir(parents=True, exist_ok=True)
    x_eval = torch.tensor(frame.values, dtype=torch.float32, device=device)
    skeleton = torch.tensor(skeleton_np, dtype=torch.float32, device=device)
    selected = _resolve_sources(args.source, names)
    matrices, rows = [], []
    for path in model_paths:
        model = build_model(model_name, num_vars=len(names), skeleton_mask=skeleton, **model_kw).to(device)
        model.load_state_dict(load_state(path, device))
        model.eval()
        matrix, table = effect_frame(model, x_eval, names, selected, args.do_value)
        matrices.append(matrix.values)
        table.insert(0, "model", path.stem)
        rows.append(table)
        matrix.to_csv(result_dir / f"causal_effects_{path.stem}_source_to_target.csv")
    mean = np.mean(np.stack(matrices), axis=0)
    mean_df = pd.DataFrame(mean, index=matrix.index, columns=names)
    mean_df.to_csv(result_dir / "causal_effects_source_to_target.csv")
    pd.concat(rows, ignore_index=True).to_csv(result_dir / "causal_effects_by_model.csv", index=False)
    stds = pd.Series(stds, index=names) if not isinstance(stds, pd.Series) else stds
    means = pd.Series(means, index=names) if not isinstance(means, pd.Series) else means
    scale_rows = []
    if selected is not None and len(selected) > 1:
        source_label = "+".join(names[i] for i in selected)
        for target_idx, target_name in enumerate(names):
            if target_idx in selected:
                continue
            effect = mean[0, target_idx]
            scale_rows.append({"source": source_label, "target": target_name,
                               "mean_target_change_input_scale": effect,
                               "target_change_original_units": effect * stds[target_name],
                               "intervention_value_input_scale": args.do_value})
    else:
        for source_idx, source_name in enumerate(names):
            if selected is not None and source_idx not in selected:
                continue
            for target_idx, target_name in enumerate(names):
                if source_idx == target_idx:
                    continue
                effect = mean[source_idx, target_idx]
                row = {"source": source_name, "target": target_name,
                       "mean_target_change_input_scale": effect,
                       "target_mean": means[target_name], "target_std": stds[target_name]}
                if args.do_value is None:
                    row.update({"effect_target_unit_per_source_unit": effect * stds[target_name] / stds[source_idx],
                                "effect_target_unit_per_1sd_source": effect * stds[target_name],
                                "source_mean": means[source_name], "source_std": stds[source_name]})
                else:
                    row["target_change_original_units"] = effect * stds[target_name]
                    row["intervention_value_input_scale"] = args.do_value
                scale_rows.append(row)
    pd.DataFrame(scale_rows).to_csv(result_dir / "causal_effects_original_units.csv", index=False)
    print(f"Saved {key} model-internal intervention results to {result_dir}")


def run_fmri(args, device):
    dataset = args.subdataset or "sim1"
    if dataset not in {"sim1", "sim2"} or args.repeat is None or not 1 <= args.repeat <= 10:
        raise ValueError("FMRI intervention requires --subdataset sim1|sim2 and --repeat 1..10.")
    data_path = CAUSAL_DATASETS["fmri"]["data_dir"] / dataset / "repeats" / f"repeat_{args.repeat:02d}.csv"
    frame = pd.read_csv(data_path)
    std = frame.std(axis=0, ddof=0).replace(0.0, 1.0)
    frame = (frame - frame.mean(axis=0)) / std
    names = frame.columns.tolist()
    model_dir = args.input_dir or (OUTPUT_ROOT / "causal_discovery" / "fmri" / "predictions" / dataset / f"repeat_{args.repeat:02d}" / "dici")
    checkpoint = model_dir / "model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"FMRI checkpoint not found: {checkpoint}. Train this repeat first.")
    manifest_path = model_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    model = build_model("fmri", num_vars=len(names), skeleton_mask=full_skeleton(len(names), device),
                        latent_dim_c=manifest.get("latent_dim_c", 64), latent_dim_u=manifest.get("latent_dim_u", 16),
                        u_scale=manifest.get("u_scale", 0.2), pairwise_competition=False).to(device)
    model.load_state_dict(load_state(checkpoint, device))
    model.eval()
    matrix, table = effect_frame(model, torch.tensor(frame.values, dtype=torch.float32, device=device),
                                 names, _resolve_sources(args.source, names), args.do_value)
    output = args.results_dir or (OUTPUT_ROOT / "causal_discovery" / "fmri" / "intervention" / dataset / f"repeat_{args.repeat:02d}")
    output.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(output / "causal_effects_source_to_target.csv")
    table.to_csv(output / "causal_effects_by_source_target.csv", index=False)
    print(f"Saved FMRI model-internal intervention results to {output}")


def run_hela_irma(args, device):
    key = args.dataset
    if key == "hela":
        name = args.subdataset or "hela_01"
        if name not in CAUSAL_DATASETS["hela"]["subdatasets"]:
            raise ValueError(f"Unknown HeLa subdataset: {name}")
        data_path = CAUSAL_DATASETS["hela"]["data_dir"] / f"{name}.csv"
        frame = pd.read_csv(data_path).apply(pd.to_numeric, errors="raise")
        model_dir = args.input_dir or (OUTPUT_ROOT / "causal_discovery" / "hela" / name / "models")
        score_config = HELA_TRAINING["subdatasets"][name]
        if score_config["score_source"] == "single":
            model_paths = [model_dir / "single_model.pt"]
        else:
            model_paths = sorted(model_dir.glob("ensemble_seed_*.pt"))
        model_kw = {"latent_dim_c": 64, "latent_dim_u": 16, "u_scale": 0.2, "edge_temperature": 1.0}
    else:
        name = args.subdataset or "switch_on"
        if name not in IRMA_TRAINING:
            raise ValueError(f"Unknown IRMA switch: {name}")
        data_path = CAUSAL_DATASETS["irma"]["data_dir"] / f"IRMA_{name}.txt"
        frame = pd.read_csv(data_path, sep="\t").apply(pd.to_numeric, errors="raise")
        sd = frame.std(axis=0, ddof=0).replace(0.0, 1.0)
        frame = (frame - frame.mean(axis=0)) / sd
        model_dir = args.input_dir or (OUTPUT_ROOT / "causal_discovery" / "irma" / name / "models")
        seed = IRMA_TRAINING[name]["seed"]
        model_paths = [model_dir / f"global_dag_cvae_seed_{seed}.pt"]
        model_kw = {"latent_dim_c": 64, "latent_dim_u": 16, "u_scale": IRMA_TRAINING[name]["u_scale"],
                    "edge_temperature": 1.0}
    if not model_paths or any(not path.is_file() for path in model_paths):
        missing = [str(path) for path in model_paths if not path.is_file()]
        raise FileNotFoundError(f"Required checkpoint(s) not found: {missing}. Train the dataset first.")
    names = frame.columns.tolist()
    x_eval = torch.tensor(frame.values, dtype=torch.float32, device=device)
    skeleton = full_skeleton(len(names), device)
    selected = _resolve_sources(args.source, names)
    matrices, rows = [], []
    for checkpoint in model_paths:
        model = build_model(key, num_vars=len(names), skeleton_mask=skeleton, **model_kw).to(device)
        model.load_state_dict(load_state(checkpoint, device))
        model.eval()
        matrix, table = effect_frame(model, x_eval, names, selected, args.do_value)
        matrices.append(matrix.values)
        table.insert(0, "model", checkpoint.stem)
        rows.append(table)
    output = args.results_dir or (OUTPUT_ROOT / "causal_discovery" / key / "intervention" / name)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(np.mean(np.stack(matrices), axis=0), index=matrix.index, columns=names).to_csv(output / "causal_effects_source_to_target.csv")
    pd.concat(rows, ignore_index=True).to_csv(output / "causal_effects_by_model.csv", index=False)
    print(f"Saved {key} model-internal intervention results to {output}")


def main() -> None:
    args = build_parser().parse_args()
    validate_inputs(causal_input_paths(args.dataset, args.subdataset))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dataset == "fmri":
        run_fmri(args, device)
    elif args.dataset in {"hela", "irma"}:
        run_hela_irma(args, device)
    elif args.dataset == "dream4":
        run_dream4(args, device)
    else:
        run_tabular_single(args, device)


if __name__ == "__main__":
    main()
