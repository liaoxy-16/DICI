"""Unified, self-contained training entry point for causal-discovery datasets."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (CAUSAL_DATASETS, CIGARETTES_SW_TRAINING, CONCRETE_TRAINING,
                    DREAM4_TRAINING, FMRI_TRAINING, HELA_TRAINING, IRMA_TRAINING, OUTPUT_ROOT)
from data_utils import causal_input_paths, validate_inputs
from models.causal_discovery import (
    build_model,
    compute_dag_penalty,
    dream4_CausalDAG_CVAE,
    fmri_CausalDAG_CVAE,
)

IRMA_CLI_DEFAULTS = {
    "switch_on": {"epochs": 300, "lambda_dag_max": 0.0, "alpha_l1_max": 0.001, "kl_weight": 0.01,
                  "kl_u_weight": 0.05, "hsic_weight": 1.0, "u_scale": 0.0, "target_mask_rate": 0.20,
                  "parent_reliance_weight": 0.50, "parent_reliance_margin": 0.04,
                  "zc_reliance_weight": 0.08, "zc_reliance_margin": 0.01, "latent_warmup_epochs": 30,
                  "encoder_dropout": 0.20, "parent_dropout": 0.10},
    "switch_off": {"epochs": 50, "lambda_dag_max": 0.0, "alpha_l1_max": 0.005, "kl_weight": 0.01,
                   "kl_u_weight": 0.05, "hsic_weight": 0.1, "u_scale": 0.0, "target_mask_rate": 0.15,
                   "parent_reliance_weight": 0.30, "parent_reliance_margin": 0.03,
                   "zc_reliance_weight": 0.0, "zc_reliance_margin": 0.01, "latent_warmup_epochs": 20,
                   "encoder_dropout": 0.10, "parent_dropout": 0.05},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def hsic(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    n = x.shape[0]
    if n < 2:
        return x.new_tensor(0.0)
    x = x.reshape(n, -1)
    y = y.reshape(n, -1)
    dist_x = torch.cdist(x, x, p=2).pow(2)
    dist_y = torch.cdist(y, y, p=2).pow(2)
    k = torch.exp(-dist_x / (2 * (torch.median(dist_x).detach() + 1e-5)))
    l = torch.exp(-dist_y / (2 * (torch.median(dist_y).detach() + 1e-5)))
    h = torch.eye(n, device=x.device) - torch.ones((n, n), device=x.device) / n
    return torch.trace((k @ h) @ (l @ h)) / ((n - 1) ** 2)


def fmri_independence_penalty(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-covariance penalty used by the locked FMRI experiments."""
    n = x.shape[0]
    if n < 2:
        return x.new_tensor(0.0)
    x = x.reshape(n, -1)
    y = y.reshape(n, -1)
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    cross_cov = x.T @ y / float(n - 1)
    return torch.sum(cross_cov.square())


def make_loaders(data: torch.Tensor, batch_size: int, seed: int, val_ratio: float = 0.2,
                 bootstrap_seed: int | None = None, split_seed: int = 42):
    n = len(data)
    n_val = max(1, int(round(n * val_ratio)))
    split_rng = torch.Generator().manual_seed(split_seed)
    order = torch.randperm(n, generator=split_rng)
    val = order[:n_val]
    train = data[order[n_val:]]
    if bootstrap_seed is not None and len(train):
        bootstrap_rng = torch.Generator().manual_seed(bootstrap_seed)
        train = train[torch.randint(len(train), (len(train),), generator=bootstrap_rng)]
    shuffle_rng = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(TensorDataset(train), batch_size=batch_size, shuffle=True, generator=shuffle_rng)
    val_loader = DataLoader(TensorDataset(data[val]), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, len(train), len(val)


@torch.no_grad()
def evaluate_reconstruction(model, loader, device) -> float:
    model.eval()
    total, count = 0.0, 0
    for (batch,) in loader:
        batch = batch.to(device)
        predicted, *_ = model.reconstruct(batch, deterministic=True)
        total += (predicted - batch).square().sum().item()
        count += batch.numel()
    return total / max(count, 1)


def graph_score_metrics(scores, truth):
    if truth is None:
        return None
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        scores = np.asarray(scores, dtype=float).copy()
        truth = np.asarray(truth, dtype=int).copy()
        np.fill_diagonal(scores, 0.0)
        np.fill_diagonal(truth, 0)
        mask = ~np.eye(scores.shape[0], dtype=bool)
        labels = truth[mask]
        if len(np.unique(labels)) < 2:
            return None
        return {"auroc": float(roc_auc_score(labels, scores[mask])),
                "aupr": float(average_precision_score(labels, scores[mask]))}
    except Exception:
        return None


def full_skeleton(num_vars: int, device):
    skeleton = torch.ones((num_vars, num_vars), dtype=torch.float32, device=device)
    skeleton.fill_diagonal_(0.0)
    return skeleton


def run_fmri(args, device):
    dataset = args.subdataset or "sim1"
    if dataset not in {"sim1", "sim2"}:
        raise ValueError("FMRI --subdataset must be sim1 or sim2.")
    repeat = args.repeat
    if repeat is None or not 1 <= repeat <= 10:
        raise ValueError("FMRI --repeat must be an integer from 1 through 10.")
    settings = FMRI_TRAINING[dataset]
    seed = 2026090800 + repeat
    set_seed(seed)
    source = CAUSAL_DATASETS["fmri"]["data_dir"] / dataset / "repeats" / f"repeat_{repeat:02d}.csv"
    if not source.is_file():
        raise FileNotFoundError(f"FMRI repeat input not found: {source}")
    frame = pd.read_csv(source)
    std = frame.std(axis=0, ddof=0).replace(0.0, 1.0)
    frame = (frame - frame.mean(axis=0)) / std
    names = list(frame.columns)
    x = torch.tensor(frame.to_numpy(dtype=np.float32), dtype=torch.float32)
    epochs = args.epochs or settings["epochs"]
    batch_size = args.batch_size or settings["batch_size"]
    loader = DataLoader(TensorDataset(x), batch_size=min(batch_size, len(x)), shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    model = fmri_CausalDAG_CVAE(
        num_vars=len(names), skeleton_mask=full_skeleton(len(names), device),
        latent_dim_c=settings["latent_dim_c"], latent_dim_u=settings["latent_dim_u"],
        u_scale=settings["u_scale"], pairwise_competition=False,
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=settings["learning_rate"])
    rows = []
    started = time.time()
    for epoch in range(epochs):
        model.train()
        sums = {name: 0.0 for name in ("loss", "mse", "dag", "l1", "parent", "hsic")}
        progress = max(0.0, min(1.0, (epoch - settings["anneal_start_epoch"]) /
                               max(settings["anneal_end_epoch"] - settings["anneal_start_epoch"], 1)))
        latent_scale = max(0.05, min(1.0, (epoch + 1) / settings["latent_warmup_epochs"]))
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            enc = keep_mask(keep_mask(batch, settings["target_mask_rate"]), settings["encoder_dropout"])
            parents = keep_mask(batch, settings["parent_dropout"])
            x_hat, gate, mu_c, logvar_c, mu_u, logvar_u, z_u, z_c = model(
                batch, x_encode=enc, x_for_parents=parents, latent_scale=latent_scale
            )
            mse = F.mse_loss(x_hat, batch)
            kl_c = -0.5 * torch.sum(1 + logvar_c - mu_c.square() - logvar_c.exp()) / len(batch)
            kl_u = -0.5 * torch.sum(1 + logvar_u - mu_u.square() - logvar_u.exp()) / len(batch)
            indep = fmri_independence_penalty(mu_c, mu_u)
            no_parent, _ = model.decode_with_latents(torch.zeros_like(batch), z_c, z_u, latent_scale=latent_scale)
            parent = F.relu(settings["parent_reliance_margin"] + mse - F.mse_loss(no_parent, batch))
            dag = compute_dag_penalty("fmri", gate)
            l1 = torch.norm(gate, p=1)
            loss = (mse + settings["kl_weight"] * kl_c + settings["kl_u_weight"] * kl_u + indep
                    + settings["parent_reliance_weight"] * parent + progress * settings["lambda_dag_max"] * dag
                    + progress * settings["alpha_l1_max"] * l1)
            loss.backward()
            optimizer.step()
            for key, value in {"loss": loss, "mse": mse, "dag": dag, "l1": l1, "parent": parent, "hsic": indep}.items():
                sums[key] += float(value.detach().cpu())
        row = {"epoch": epoch + 1, "latent_scale": latent_scale, "anneal_progress": progress}
        row.update({key: value / max(len(loader), 1) for key, value in sums.items()})
        rows.append(row)
        if (epoch + 1) % settings.get("log_every", 25) == 0 or epoch + 1 == epochs:
            if (epoch + 1) % settings["log_every"] == 0 or epoch + 1 == epochs:
                print(f"{dataset} repeat {repeat}, epoch {epoch + 1}: loss={row['loss']:.6f}, mse={row['mse']:.6f}")
    output = OUTPUT_ROOT / "causal_discovery" / "fmri" / "predictions" / dataset / f"repeat_{repeat:02d}" / "dici"
    output.mkdir(parents=True, exist_ok=True)
    score = model.get_masked_A().detach().cpu().numpy()
    pd.DataFrame(score.T, index=names, columns=names).to_csv(output / "edge_score_matrix_column_to_row.csv")
    pd.DataFrame(rows).to_csv(output / "training_log.csv", index=False)
    torch.save(model.state_dict(), output / "model.pt")
    with (output / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump({"dataset": dataset, "repeat": repeat, "seed": seed, "epochs": epochs,
                   "checkpoint_rule": "fixed_training_budget", "input_file": str(source),
                   "preprocessing": "per-repeat column z-score using population standard deviation",
                   "independence_penalty": "squared cross-covariance of mu_c and mu_u",
                   "latent_dim_c": settings["latent_dim_c"], "latent_dim_u": settings["latent_dim_u"],
                   "u_scale": settings["u_scale"], "learning_rate": settings["learning_rate"],
                   "elapsed_seconds": time.time() - started, "device": str(device)}, handle, indent=2)
    print(f"Saved model, edge score matrix, and logs to {output}")


def clean_dream4_columns(columns):
    return [str(col).strip().strip('"') for col in columns]


def load_dream4_expression(path):
    df = pd.read_csv(path, sep="\t", skip_blank_lines=True)
    df.columns = clean_dream4_columns(df.columns)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    df = df.drop(columns=["Time"], errors="ignore").apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    return df.fillna(df.mean(numeric_only=True)).astype(np.float32)


def load_dream4_network(network_dir, standardize=True):
    data_types = ("knockouts", "knockdowns", "multifactorial", "timeseries")
    frames, used = [], []
    for dtype in data_types:
        found = sorted(network_dir.glob(f"*_{dtype}.tsv"))
        if found:
            frames.append(load_dream4_expression(found[0]))
            used.append(found[0])
    if not frames:
        raise FileNotFoundError(f"No DREAM4 expression files found in {network_dir}")
    cols = list(frames[0].columns)
    merged = pd.concat([frame.reindex(columns=cols) for frame in frames], ignore_index=True)
    if standardize:
        sd = merged.std(axis=0, ddof=0).replace(0, 1.0)
        merged = (merged - merged.mean(axis=0)) / sd
    return merged.astype(np.float32), used


def load_dream4_truth(path, variables):
    truth = np.zeros((len(variables), len(variables)), dtype=np.int64)
    lookup = {name: i for i, name in enumerate(variables)}
    edges = pd.read_csv(path, sep=r"\s+", header=None, names=["source", "target", "edge"], engine="python")
    for source, target, edge in edges.itertuples(index=False, name=None):
        source, target = str(source).strip().strip('"'), str(target).strip().strip('"')
        if int(edge) and source in lookup and target in lookup:
            truth[lookup[source], lookup[target]] = 1
    np.fill_diagonal(truth, 0)
    return truth


def train_dream4_seed(df, truth, args, device, seed):
    set_seed(seed)
    data = torch.tensor(df.values, dtype=torch.float32)
    train_loader, val_loader, _, _ = make_loaders(data, args.batch_size, seed, args.val_ratio, seed)
    model = dream4_CausalDAG_CVAE(
        num_vars=df.shape[1], skeleton_mask=full_skeleton(df.shape[1], device),
        latent_dim_c=args.latent_dim_c, latent_dim_u=args.latent_dim_u, hidden_dim=args.hidden_dim,
        edge_temperature=args.temperature_init, dropout=args.dropout,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    rows, best_state, best_scores, best_val, best_auroc = [], None, None, float("inf"), -float("inf")
    for epoch in range(args.epochs):
        model.train()
        total_mse = 0.0
        progress = max(0.0, min(1.0, (epoch - args.epochs * 0.1) / max(args.epochs * 0.4, 1.0)))
        kl_w = args.kl_max_weight * min(1.0, (epoch + 1) / max(args.epochs * args.kl_warmup_frac, 1))
        temperature = args.temperature_min + 0.5 * (args.temperature_init - args.temperature_min) * (
            1.0 + np.cos(np.pi * min(1.0, epoch / max(args.epochs - 1, 1)))
        )
        model.edge_temperature = temperature
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            x_hat, gate, mu_c, logvar_c, mu_u, logvar_u, _ = model(batch)
            mse = F.mse_loss(x_hat, batch)
            kl_c = -0.5 * torch.sum(1 + logvar_c - mu_c.square() - logvar_c.exp()) / len(batch)
            kl_u = -0.5 * torch.sum(1 + logvar_u - mu_u.square() - logvar_u.exp()) / len(batch)
            independence = hsic(mu_c, mu_u)
            dag = compute_dag_penalty("dream4", gate) if args.lambda_dag_max > 0 else mse.new_tensor(0.0)
            loss = (mse + kl_w * (kl_c + kl_u) + args.hsic_weight * independence
                    + progress * args.lambda_dag_max * dag + args.alpha_l1 * progress * torch.norm(gate, p=1)
                    + args.alpha_l2 * torch.norm(gate, p=2).square())
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total_mse += float(mse.detach().cpu())
        scheduler.step()
        if args.log_every > 0 and ((epoch + 1) % args.log_every == 0 or epoch + 1 == args.epochs):
            val_mse = evaluate_reconstruction(model, val_loader, device)
            scores = model.get_masked_A().detach().cpu().numpy()
            metrics = graph_score_metrics(scores, truth)
            rows.append({"epoch": epoch + 1, "train_mse": total_mse / max(len(train_loader), 1),
                         "val_mse": val_mse, "temperature": temperature, "kl_weight": kl_w,
                         "dag_penalty": float(dag.detach().cpu()) if isinstance(dag, torch.Tensor) else float(dag),
                         **(metrics or {})})
            if args.selection_rule == "oracle_auroc" and metrics and metrics["auroc"] > best_auroc:
                best_auroc, best_val = metrics["auroc"], val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_scores = scores.copy()
            elif args.selection_rule == "val_mse" and val_mse < best_val:
                best_val = val_mse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_scores = scores.copy()
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_scores = model.get_masked_A().detach().cpu().numpy()
        best_val = evaluate_reconstruction(model, val_loader, device)
    return best_state, best_scores, rows, best_val


def run_dream4(args, device):
    training_dir = CAUSAL_DATASETS["dream4"]["expression_dir"]
    gold_dir = CAUSAL_DATASETS["dream4"]["gold_dir"]
    selected = [args.subdataset] if args.subdataset else None
    networks = [training_dir / name for name in selected] if selected else sorted(p for p in training_dir.iterdir() if p.is_dir())
    root = OUTPUT_ROOT / "causal_discovery" / "dream4" / "models"
    seeds = args.seeds or DREAM4_TRAINING["seeds"]
    args.epochs = args.epochs or DREAM4_TRAINING["epochs"]
    args.batch_size = args.batch_size or DREAM4_TRAINING["batch_size"]
    args.lr = DREAM4_TRAINING["learning_rate"] if args.lr is None else args.lr
    args.lambda_dag_max = DREAM4_TRAINING["lambda_dag_max"] if args.lambda_dag_max is None else args.lambda_dag_max
    args.alpha_l1 = DREAM4_TRAINING["alpha_l1"]
    args.alpha_l2 = DREAM4_TRAINING["alpha_l2"]
    args.log_every = args.log_every or DREAM4_TRAINING["log_every"]
    args.val_ratio = DREAM4_TRAINING["val_ratio"]
    args.latent_dim_c = DREAM4_TRAINING["latent_dim_c"]
    args.latent_dim_u = DREAM4_TRAINING["latent_dim_u"]
    args.hidden_dim = DREAM4_TRAINING["hidden_dim"]
    args.dropout = DREAM4_TRAINING["dropout"]
    args.temperature_init = DREAM4_TRAINING["temperature_init"]
    args.temperature_min = DREAM4_TRAINING["temperature_min"]
    args.kl_max_weight = DREAM4_TRAINING["kl_max_weight"]
    args.kl_warmup_frac = DREAM4_TRAINING["kl_warmup_frac"]
    args.hsic_weight = DREAM4_TRAINING["hsic_weight"] if args.hsic_weight is None else args.hsic_weight
    args.grad_clip = DREAM4_TRAINING["grad_clip"]
    args.selection_rule = args.selection_rule or DREAM4_TRAINING["selection_rule"]
    root.mkdir(parents=True, exist_ok=True)
    for net in networks:
        gold_path = gold_dir / f"{net.name}_goldstandard.tsv"
        if not gold_path.is_file():
            print(f"Skipping {net.name}: gold standard missing")
            continue
        df, used_files = load_dream4_network(net, standardize=True)
        variables = df.columns.tolist()
        truth = load_dream4_truth(gold_path, variables)
        out = root / net.name
        out.mkdir(parents=True, exist_ok=True)
        metadata = {"network": net.name, "variables": variables, "n_samples": len(df), "n_genes": len(variables),
                    "n_true_edges": int(truth.sum()), "seeds": seeds, "selection_rule": args.selection_rule,
                    "epochs": args.epochs, "standardize": True, "lambda_dag_max": args.lambda_dag_max,
                    "alpha_l1": args.alpha_l1, "alpha_l2": args.alpha_l2, "latent_dim_c": args.latent_dim_c,
                    "latent_dim_u": args.latent_dim_u, "hidden_dim": args.hidden_dim, "dropout": args.dropout}
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for seed in seeds:
            state, scores, rows, val_mse = train_dream4_seed(df, truth, args, device, seed)
            torch.save(state, out / f"model_seed_{seed}.pt")
            pd.DataFrame(scores, index=variables, columns=variables).to_csv(out / f"edge_scores_seed_{seed}.csv")
            if rows:
                pd.DataFrame(rows).to_csv(out / f"training_log_seed_{seed}.csv", index=False)
            print(f"{net.name} seed {seed}: val_mse={val_mse:.5f}")


def load_tabular(path: Path, standardize: bool = True):
    frame = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".txt" else ",")
    frame = frame.apply(pd.to_numeric, errors="raise")
    if standardize:
        std = frame.std(axis=0, ddof=0).replace(0.0, 1.0)
        frame = (frame - frame.mean(axis=0)) / std
    return frame


def keep_mask(x, drop_rate):
    if drop_rate <= 0:
        return x
    return x * (torch.rand_like(x) >= drop_rate).to(dtype=x.dtype)


def kl_loss(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.square() - logvar.exp()) / mu.size(0)


def training_reliance_loss(model, x, zc, zu, margin, target_idx=None):
    with_parent, _ = model.decode_with_latents(x, zc, zu)
    without_parent, _ = model.decode_with_latents(torch.zeros_like(x), zc, zu)
    if target_idx is None:
        mse_with = F.mse_loss(with_parent, x)
        mse_without = F.mse_loss(without_parent, x)
    else:
        mse_with = F.mse_loss(with_parent[:, target_idx], x[:, target_idx])
        mse_without = F.mse_loss(without_parent[:, target_idx], x[:, target_idx])
    return F.relu(float(margin) + mse_with - mse_without)


def make_seed_loaders(data, seed, batch_size, val_ratio=0.2, bootstrap=True):
    return make_loaders(data, batch_size, seed, val_ratio, seed if bootstrap else None, split_seed=42)


def run_irma(args, device):
    name = args.subdataset or "switch_on"
    if name not in {"switch_on", "switch_off"}:
        raise ValueError("IRMA --subdataset must be switch_on or switch_off.")
    source = CAUSAL_DATASETS["irma"]["data_dir"] / f"IRMA_{name}.txt"
    frame = load_tabular(source, standardize=True)
    truth_df = pd.read_csv(CAUSAL_DATASETS["irma"]["truth_file"], sep="\t", header=None,
                           names=["source", "target", "edge"])
    names = frame.columns.tolist()
    lookup = {value: i for i, value in enumerate(names)}
    truth = np.zeros((len(names), len(names)), dtype=np.int64)
    for source_name, target_name, edge in truth_df.itertuples(index=False, name=None):
        if source_name in lookup and target_name in lookup and int(edge):
            truth[lookup[source_name], lookup[target_name]] = 1
    output = OUTPUT_ROOT / "causal_discovery" / "irma" / name
    model_dir = output / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    setting = IRMA_TRAINING[name]
    seed = args.seed if args.seed is not None else setting["seed"]
    epochs = args.epochs or setting["epochs"]
    values = {"lambda_dag": setting["lambda_dag_max"], "alpha_l1": setting["alpha_l1_max"],
              "kl": setting["kl_weight"], "kl_u": setting["kl_u_weight"], "hsic": setting["hsic_weight"],
              "u_scale": setting["u_scale"], "mask": setting["target_mask_rate"],
              "encoder_dropout": setting["encoder_dropout"], "parent_dropout": setting["parent_dropout"],
              "parent_weight": setting["parent_reliance_weight"], "parent_margin": setting["parent_reliance_margin"],
              "warmup": setting["latent_warmup_epochs"], "zc_weight": setting["zc_reliance_weight"],
              "zc_margin": setting["zc_reliance_margin"]}
    overrides = [("lambda_dag", args.lambda_dag_max), ("alpha_l1", args.alpha_l1_max),
                 ("kl", args.kl_weight), ("kl_u", args.kl_u_weight), ("hsic", args.hsic_weight),
                 ("u_scale", args.u_scale), ("mask", args.target_mask_rate),
                 ("encoder_dropout", args.encoder_dropout), ("parent_dropout", args.parent_dropout),
                 ("parent_weight", args.parent_reliance_weight), ("parent_margin", args.parent_reliance_margin),
                 ("warmup", args.latent_warmup_epochs), ("zc_weight", args.zc_reliance_weight),
                 ("zc_margin", args.zc_reliance_margin)]
    for key, value in overrides:
        if value is not None:
            values[key] = value
    batch_size = args.batch_size or setting["batch_size"]
    learning_rate = args.learning_rate or setting["learning_rate"]
    set_seed(seed)
    data = torch.tensor(frame.values, dtype=torch.float32)
    train_loader, val_loader, n_train, n_val = make_seed_loaders(data, seed, batch_size, bootstrap=True)
    skeleton = full_skeleton(len(names), device)
    model = build_model("irma", num_vars=len(names), skeleton_mask=skeleton, u_scale=values["u_scale"]).to(device)
    model.edge_temperature = args.edge_temperature
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    log_rows = []
    for epoch in range(epochs):
        model.train()
        progress = max(0.0, min(1.0, (epoch - 50) / 100.0))
        latent_scale = min(1.0, (epoch + 1) / max(values["warmup"], 1))
        train_mse = 0.0
        for (batch,) in train_loader:
            batch = batch.to(device)
            x_encode = keep_mask(batch, values["mask"])
            empty_rows = x_encode.abs().sum(dim=1) == 0
            if empty_rows.any():
                fill = torch.randint(0, batch.shape[1], (int(empty_rows.sum().item()),), device=device)
                x_encode[empty_rows, fill] = batch[empty_rows, fill]
            if values["encoder_dropout"] > 0:
                x_encode = F.dropout(x_encode, p=values["encoder_dropout"], training=True)
            optimizer.zero_grad()
            x_hat, gate, mu_c, logvar_c, mu_u, logvar_u, _ = model(
                batch, x_encode=x_encode, latent_scale=latent_scale,
                parent_dropout_rate=values["parent_dropout"],
            )
            mse = F.mse_loss(x_hat, batch)
            klc, klu = kl_loss(mu_c, logvar_c), kl_loss(mu_u, logvar_u)
            independence = hsic(mu_c, mu_u)
            parent_terms, zc_terms = [], []
            for target_idx in range(batch.shape[1]):
                target_encode = batch.clone()
                target_encode[:, target_idx] = 0.0
                if values["encoder_dropout"] > 0:
                    target_encode = F.dropout(target_encode, p=values["encoder_dropout"], training=True)
                zc_target, zu_target, *_ = model.encode_latents(target_encode, deterministic=False)
                zc_target, zu_target = zc_target * latent_scale, zu_target * latent_scale
                if values["parent_weight"] > 0:
                    pred_with, _ = model.decode_with_latents(batch, zc_target, zu_target)
                    pred_without, _ = model.decode_with_latents(torch.zeros_like(batch), zc_target, zu_target)
                    parent_terms.append(F.relu(values["parent_margin"]
                                               + F.mse_loss(pred_with[:, target_idx], batch[:, target_idx])
                                               - F.mse_loss(pred_without[:, target_idx], batch[:, target_idx])))
                if values["zc_weight"] > 0:
                    pred_with, _ = model.decode_with_latents(batch, zc_target, zu_target)
                    pred_without, _ = model.decode_with_latents(batch, torch.zeros_like(zc_target), zu_target)
                    zc_terms.append(F.relu(values["zc_margin"]
                                           + F.mse_loss(pred_with[:, target_idx], batch[:, target_idx])
                                           - F.mse_loss(pred_without[:, target_idx], batch[:, target_idx])))
            parent_loss = torch.stack(parent_terms).mean() if parent_terms else mse.new_tensor(0.0)
            zc_loss = torch.stack(zc_terms).mean() if zc_terms else mse.new_tensor(0.0)
            dag = compute_dag_penalty("irma", gate)
            loss = (mse + values["kl"] * klc + values["kl_u"] * klu + values["hsic"] * independence
                    + progress * values["lambda_dag"] * dag + progress * values["alpha_l1"] * torch.norm(gate, p=1)
                    + values["parent_weight"] * parent_loss + values["zc_weight"] * zc_loss)
            loss.backward()
            optimizer.step()
            train_mse += float(mse.detach().cpu())
        if (epoch + 1) % (args.log_every or 50) == 0 or epoch + 1 == epochs:
            val_mse = evaluate_reconstruction(model, val_loader, device)
            row = {"seed": seed, "epoch": epoch + 1, "train_mse": train_mse / max(len(train_loader), 1),
                   "val_mse": val_mse, "dag_penalty": float(compute_dag_penalty("irma", model.get_masked_A()).detach().cpu()),
                   "latent_scale": latent_scale}
            log_rows.append(row)
            print(f"IRMA {name}, epoch {epoch + 1}/{epochs}: val_mse={val_mse:.5f}")
    scores = model.get_masked_A().detach().cpu().numpy()
    np.fill_diagonal(scores, 0.0)
    torch.save(model.state_dict(), model_dir / f"global_dag_cvae_seed_{seed}.pt")
    pd.DataFrame(scores, index=names, columns=names).to_csv(output / "edge_score_matrix_row_to_column.csv")
    pd.DataFrame(log_rows).to_csv(output / "training_log.csv", index=False)
    print(f"Saved IRMA checkpoint, structure scores and logs to {output} (split {n_train}/{n_val}).")


def load_cigarettes_data(path):
    raw = pd.read_csv(path)
    for col in ("population", "packs", "income", "taxs", "price"):
        if col not in raw:
            raise ValueError(f"Missing required CigarettesSW column: {col}")
        raw[col] = pd.to_numeric(raw[col], errors="raise")
    settings = CIGARETTES_SW_TRAINING
    raw["income_per_capita"] = raw["income"] / raw["population"]
    if "cpi" in raw:
        raw["income_per_capita"] = raw["income_per_capita"] / pd.to_numeric(raw["cpi"], errors="raise").replace(0, pd.NA)
    if settings["log_transform_population"]:
        raw["population"] = np.log1p(raw["population"].clip(lower=0))
    variables = settings["feature_variables"] + [settings["target_variable"]]
    raw = raw[variables].apply(pd.to_numeric, errors="raise")
    std = raw.std(axis=0, ddof=0).replace(0, 1.0)
    means = raw.mean(axis=0)
    return (raw - means) / std, raw, means, std


def make_outcome_skeleton(names, target):
    matrix = np.ones((len(names), len(names)), dtype=np.float32)
    np.fill_diagonal(matrix, 0.0)
    matrix[names.index(target), :] = 0.0
    return matrix


def run_cigarettes(args, device):
    source = CAUSAL_DATASETS["cigarettes_sw"]["data_file"]
    frame, raw, means, stds = load_cigarettes_data(source)
    names = frame.columns.tolist()
    target_idx = names.index("packs")
    skeleton_np = make_outcome_skeleton(names, "packs")
    skeleton = torch.tensor(skeleton_np, dtype=torch.float32, device=device)
    data = torch.tensor(frame.values, dtype=torch.float32)
    settings = CIGARETTES_SW_TRAINING
    seeds = args.seeds or settings["seeds"]
    epochs = args.epochs or settings["epochs"]
    batch_size = args.batch_size or settings["batch_size"]
    output = OUTPUT_ROOT / "causal_discovery" / "cigarettes_sw"
    model_dir, result_dir = output / "models", output / "results"
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(skeleton_np, index=names, columns=names).to_csv(result_dir / "xy_xedges_skeleton_mask.csv")
    scores = []
    for seed in seeds:
        set_seed(seed)
        train_loader, val_loader, _, _ = make_seed_loaders(data, seed, batch_size, bootstrap=True)
        model = build_model("cigarettes_sw", num_vars=len(names), skeleton_mask=skeleton,
                            latent_dim_c=4, latent_dim_u=2, zc_scale=0.45, u_scale=0.03,
                            edge_init_mean=-5.0, edge_init_std=0.02).to(device)
        optimizer = optim.Adam(model.parameters(), lr=2e-3)
        anti = {"target_mask_rate": 0.10, "encoder_dropout": 0.10, "parent_dropout": 0.02,
                "parent_reliance_weight": 1.20, "parent_reliance_margin": 0.08,
                "latent_warmup_epochs": 80}
        logs = []
        for epoch in range(epochs):
            model.train()
            lam = 20.0 * max(0.0, min(1.0, (epoch - 50) / 150.0))
            l1w = 0.20 * max(0.0, min(1.0, (epoch - 50) / 150.0))
            latent_scale = min(1.0, (epoch + 1) / anti["latent_warmup_epochs"])
            total = 0.0
            for (batch,) in train_loader:
                batch = batch.to(device)
                enc = F.dropout(keep_mask(batch, anti["target_mask_rate"]), p=anti["encoder_dropout"], training=True)
                parents = F.dropout(batch, p=anti["parent_dropout"], training=True)
                optimizer.zero_grad()
                x_hat, gate, mu_c, logvar_c, mu_u, logvar_u, z_u, z_c = model(
                    batch, x_encode=enc, x_for_parents=parents, latent_scale=latent_scale, return_latents=True
                )
                mse = F.mse_loss(x_hat, batch)
                ymse = F.mse_loss(x_hat[:, target_idx], batch[:, target_idx])
                klc, klu = kl_loss(mu_c, logvar_c), kl_loss(mu_u, logvar_u)
                independence = hsic(mu_c, mu_u)
                parent_loss = training_reliance_loss(model, batch, z_c, z_u, anti["parent_reliance_margin"], target_idx)
                residual_terms = []
                for child in range(len(names)):
                    signal = parents * gate[:, child].unsqueeze(0)
                    residual = (x_hat[:, child] - batch[:, child]).unsqueeze(1)
                    if torch.sum(torch.abs(signal)).detach().item() > 1e-8:
                        residual_terms.append(hsic(residual, signal))
                residual_indep = torch.stack(residual_terms).mean() if residual_terms else mse.new_tensor(0.0)
                reciprocal = (gate * gate.T).sum() / 2.0
                loss = (mse + 4.0 * ymse + 0.05 * klc + 0.15 * klu + independence
                        + anti["parent_reliance_weight"] * parent_loss + 0.35 * residual_indep
                        + lam * compute_dag_penalty("cigarettes_sw", gate) + l1w * torch.norm(gate, p=1)
                        + 30.0 * reciprocal)
                loss.backward()
                optimizer.step()
                total += float(mse.detach().cpu())
            if (epoch + 1) % (args.log_every or 50) == 0 or epoch + 1 == epochs:
                val_mse = evaluate_reconstruction(model, val_loader, device)
                logs.append({"epoch": epoch + 1, "train_mse": total / max(len(train_loader), 1), "val_mse": val_mse})
        score = (model.get_masked_A().detach().cpu().numpy() * skeleton_np)
        np.fill_diagonal(score, 0.0)
        scores.append(score)
        torch.save(model.state_dict(), model_dir / f"cigarettes_packs_income_pc_sparse_seed_{seed}.pt")
        pd.DataFrame(score, index=names, columns=names).to_csv(result_dir / f"edge_score_matrix_row_to_column_seed_{seed}.csv")
        pd.DataFrame(logs).to_csv(result_dir / f"training_log_seed_{seed}.csv", index=False)
    ensemble = np.mean(np.stack(scores), axis=0)
    np.fill_diagonal(ensemble, 0.0)
    pd.DataFrame(ensemble, index=names, columns=names).to_csv(result_dir / "edge_score_matrix_mean_row_to_column.csv")
    pd.DataFrame({"mean": means, "std": stds}).to_csv(result_dir / "data_standardization.csv")
    print(f"Trained {len(seeds)} CigarettesSW seeds on {len(raw)} rows; results: {result_dir}")


def robust_concrete_forward(model, batch, epoch, switch_on=False):
    config = ({"target_mask_rate": 0.2, "encoder_dropout": 0.2, "parent_dropout": 0.1,
               "parent_reliance_weight": 0.5, "parent_reliance_margin": 0.04, "latent_warmup_epochs": 30,
               "kl_weight": 0.01, "kl_u_weight": 0.05} if switch_on else
              {"target_mask_rate": 0.15, "encoder_dropout": 0.1, "parent_dropout": 0.05,
               "parent_reliance_weight": 0.3, "parent_reliance_margin": 0.03, "latent_warmup_epochs": 20,
               "kl_weight": 0.01, "kl_u_weight": 0.05})
    enc = F.dropout(keep_mask(batch, config["target_mask_rate"]), p=config["encoder_dropout"], training=True)
    parents = keep_mask(batch, config["parent_dropout"])
    latent_scale = min(1.0, (epoch + 1) / max(config["latent_warmup_epochs"], 1))
    zc, zu, muc, lvc, muu, lvu = model.encode_latents(enc)
    zc_eff, zu_eff = zc * latent_scale, zu * latent_scale
    xhat, gate = model.decode_with_latents(parents, zc_eff, zu_eff)
    return {"x_hat": xhat, "masked_A": gate, "mu_c": muc, "logvar_c": lvc, "mu_u": muu,
            "logvar_u": lvu, "z_c_eff": zc_eff, "z_u_eff": zu_eff, "config": config}


def run_concrete(args, device):
    source = CAUSAL_DATASETS["concrete"]["data_file"]
    raw = pd.read_csv(source).apply(pd.to_numeric, errors="raise")
    names = raw.columns.tolist()
    means, stds = raw.mean(axis=0), raw.std(axis=0, ddof=0).replace(0, 1.0)
    frame = (raw - means) / stds
    target_name = "Concrete compressive strength"
    target_idx = names.index(target_name)
    skeleton_np = make_outcome_skeleton(names, target_name)
    skeleton = torch.tensor(skeleton_np, dtype=torch.float32, device=device)
    data = torch.tensor(frame.values, dtype=torch.float32)
    seed = args.seed if args.seed is not None else 42
    set_seed(seed)
    train_loader, val_loader, n_train, n_val = make_seed_loaders(data, seed, args.batch_size or 256,
                                                                  val_ratio=0.2, bootstrap=False)
    model = build_model("concrete", num_vars=len(names), skeleton_mask=skeleton).to(device)
    optimizer = optim.Adam(model.parameters(), lr=5e-3)
    settings = CONCRETE_TRAINING
    epochs = args.epochs or settings["epochs"]
    logs = []
    config = {"target_mask_rate": .15, "encoder_dropout": .1, "parent_dropout": .05,
              "parent_reliance_weight": .3, "parent_reliance_margin": .03,
              "latent_warmup_epochs": 20, "kl_weight": .01, "kl_u_weight": .05}
    for epoch in range(epochs):
        model.train()
        progress = max(0.0, min(1.0, (epoch - 50) / 100.0))
        total_mse = total_y = total_parent = 0.0
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = robust_concrete_forward(model, batch, epoch)
            xhat, gate = out["x_hat"], out["masked_A"]
            mse, ymse = F.mse_loss(xhat, batch), F.mse_loss(xhat[:, target_idx], batch[:, target_idx])
            klc, klu = kl_loss(out["mu_c"], out["logvar_c"]), kl_loss(out["mu_u"], out["logvar_u"])
            parent_loss = training_reliance_loss(model, batch, out["z_c_eff"], out["z_u_eff"], config["parent_reliance_margin"])
            loss = (mse + 5.0 * ymse + config["kl_weight"] * klc + config["kl_u_weight"] * klu
                    + hsic(out["mu_c"], out["mu_u"]) + config["parent_reliance_weight"] * parent_loss
                    + progress * 2.0 * compute_dag_penalty("concrete", gate)
                    + progress * 0.005 * torch.norm(gate, p=1))
            loss.backward()
            optimizer.step()
            total_mse += float(mse.detach().cpu())
            total_y += float(ymse.detach().cpu())
            total_parent += float(parent_loss.detach().cpu())
        if (epoch + 1) % (args.log_every or 50) == 0 or epoch + 1 == epochs:
            val = evaluate_reconstruction(model, val_loader, device)
            logs.append({"epoch": epoch + 1, "train_mse": total_mse / max(len(train_loader), 1),
                         "train_y_mse": total_y / max(len(train_loader), 1),
                         "train_parent": total_parent / max(len(train_loader), 1), "val_mse": val})
    score = model.get_masked_A().detach().cpu().numpy()
    output = OUTPUT_ROOT / "causal_discovery" / "concrete"
    model_dir, result_dir = output / "models", output / "results"
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    score_df = pd.DataFrame(score, index=names, columns=names)
    score_df.to_csv(result_dir / "edge_score_matrix_row_to_column.csv")
    variables_x = [x for x in names if x != target_name]
    score_df.loc[variables_x, target_name].rename("edge_score").sort_values(ascending=False).rename_axis("source").reset_index().assign(target=target_name).to_csv(result_dir / "x_to_y_edge_scores.csv", index=False)
    pd.DataFrame(logs).to_csv(result_dir / "training_log_xy_xedges.csv", index=False)
    torch.save(model.state_dict(), model_dir / "concrete_xy_xedges_dag_cvae.pt")
    pd.DataFrame({"mean": means, "std": stds}).to_csv(result_dir / "data_standardization.csv")
    pd.DataFrame(skeleton_np, index=names, columns=names).to_csv(result_dir / "xy_xedges_skeleton_mask.csv")
    print(f"Saved Concrete checkpoint and results to {output}; train/val={n_train}/{n_val}.")


def run_hela(args, device):
    name = args.subdataset or "hela_01"
    if name not in {f"hela_0{i}" for i in range(1, 6)}:
        raise ValueError("HeLa --subdataset must be hela_01 through hela_05.")
    source = CAUSAL_DATASETS["hela"]["data_dir"] / f"{name}.csv"
    frame = load_tabular(source, standardize=False)
    names = frame.columns.tolist()
    output = OUTPUT_ROOT / "causal_discovery" / "hela" / name
    results, models = output / "results", output / "models"
    results.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    ensemble_seeds = args.seeds or HELA_TRAINING["ensemble_seeds"]
    epochs = args.epochs or HELA_TRAINING["epochs"]
    data = torch.tensor(frame.values, dtype=torch.float32)
    checkpoint_records = []

    def fit(seed, bootstrap, log_name):
        set_seed(seed)
        batch_size = 4 if len(frame) <= 20 else 8 if len(frame) <= 50 else 16 if len(frame) <= 100 else HELA_TRAINING["batch_size"]
        train_loader, val_loader, n_train, n_val = make_seed_loaders(data, seed, batch_size,
                                                            val_ratio=HELA_TRAINING["val_ratio"],
                                                            bootstrap=bootstrap)
        model = build_model("hela", num_vars=len(names), skeleton_mask=full_skeleton(len(names), device),
                            latent_dim_u=16, u_scale=0.2, edge_temperature=1.0).to(device)
        optimizer = optim.Adam(model.parameters(), lr=5e-3)
        best_score, best_state, best_val = None, None, float("inf")
        best_epoch = None
        model_rows = []
        for epoch in range(epochs):
            model.train()
            lam = HELA_TRAINING["lambda_dag_max"] * max(0.0, min(1.0, (epoch - 50) / 100.0))
            alpha = HELA_TRAINING["alpha_l1_max"] * max(0.0, min(1.0, (epoch - 50) / 100.0))
            total = 0.0
            for (batch,) in train_loader:
                batch = batch.to(device)
                shortcut = HELA_TRAINING["shortcut_on"]
                enc = F.dropout(keep_mask(batch, shortcut["target_mask_rate"]), p=shortcut["encoder_dropout"], training=True)
                parents = keep_mask(batch, shortcut["parent_dropout"])
                latent = min(1.0, (epoch + 1) / shortcut["latent_warmup_epochs"])
                optimizer.zero_grad()
                xhat, gate, muc, lvc, muu, lvu, zc_eff, zu_eff = model.reconstruct_with_latents(
                    batch, deterministic=False, x_encode=enc, x_for_parents=parents, latent_scale=latent
                )
                mse = F.mse_loss(xhat, batch)
                with_parent, _ = model.decode_with_latents(batch, zc_eff, zu_eff)
                no_parent, _ = model.decode_with_latents(torch.zeros_like(batch), zc_eff, zu_eff)
                parent = F.relu(shortcut["parent_reliance_margin"] + F.mse_loss(with_parent, batch)
                                - F.mse_loss(no_parent, batch))
                loss = (mse + HELA_TRAINING["kl_weight"] * kl_loss(muc, lvc)
                        + HELA_TRAINING["kl_u_weight"] * kl_loss(muu, lvu) + HELA_TRAINING["hsic_weight"] * hsic(muc, muu)
                        + lam * compute_dag_penalty("hela", gate) + alpha * torch.norm(gate, p=1)
                        + shortcut["parent_reliance_weight"] * parent)
                loss.backward()
                optimizer.step()
                total += float(mse.detach().cpu())
            val = evaluate_reconstruction(model, val_loader, device)
            if not np.isfinite(val):
                raise RuntimeError(f"HeLa {name}, seed {seed}, epoch {epoch + 1}: non-finite validation MSE.")
            if val < best_val:
                best_val = val
                best_epoch = epoch + 1
                best_score = model.get_masked_A().detach().cpu().numpy().copy()
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if (epoch + 1) % (args.log_every or 50) == 0 or epoch + 1 == epochs:
                model_rows.append({"seed": seed, "epoch": epoch + 1, "train_mse": total / max(len(train_loader), 1), "val_mse": val})
        if best_state is None:
            raise RuntimeError(f"HeLa {name}, seed {seed}: no validation-selected checkpoint was produced.")
        torch.save(best_state, models / log_name)
        checkpoint_records.append({
            "model_path": f"models/{log_name}", "seed": seed, "bootstrap": bootstrap,
            "batch_size": batch_size, "num_train_samples": n_train, "num_val_samples": n_val,
            "best_epoch": best_epoch, "best_val_mse": best_val,
        })
        return best_score, model_rows

    # Preserve the historical workflow: one non-bootstrap seed-42 model plus
    # an independent bootstrap ensemble, which also includes seed 42.
    single_score, single_logs = fit(HELA_TRAINING["seed"], False, "single_model.pt")
    pd.DataFrame(single_score, index=names, columns=names).to_csv(results / "single_edge_score_matrix.csv")
    pd.DataFrame(single_logs).to_csv(results / "training_log_single.csv", index=False)
    ensemble_scores, ensemble_logs = [], []
    for seed in list(dict.fromkeys(ensemble_seeds)):
        score, model_logs = fit(seed, True, f"ensemble_seed_{seed}.pt")
        pd.DataFrame(score, index=names, columns=names).to_csv(results / f"ensemble_seed_{seed}_edge_score_matrix.csv")
        ensemble_scores.append(score)
        ensemble_logs.extend(model_logs)
    ensemble = np.mean(np.stack(ensemble_scores), axis=0)
    pd.DataFrame(ensemble, index=names, columns=names).to_csv(results / "ensemble_edge_score_matrix.csv")
    pd.DataFrame(ensemble_logs).to_csv(results / "training_log_ensemble.csv", index=False)

    score_config = HELA_TRAINING["subdatasets"][name]
    score_source = score_config["score_source"]
    base_score = ensemble if score_source == "ensemble" else single_score
    final = ensemble
    if name in {"hela_01", "hela_02"}:
        final = base_score - score_config["score_lambda"] * base_score.T
    elif score_config["score_mode"] == "reverse_minus_forward":
        final = base_score.T - score_config["score_lambda"] * base_score
    elif score_config["score_mode"] == "reverse":
        final = base_score.T
    elif score_config["score_mode"] == "abs":
        final = np.abs(base_score)
    np.fill_diagonal(final, 0.0)
    pd.DataFrame(single_score, index=names, columns=names).to_csv(results / "single_edge_score_matrix.csv")
    pd.DataFrame(ensemble, index=names, columns=names).to_csv(results / "ensemble_edge_score_matrix.csv")
    pd.DataFrame(final, index=names, columns=names).to_csv(results / "final_edge_score_matrix.csv")
    pd.DataFrame(single_logs + ensemble_logs).to_csv(results / "training_log.csv", index=False)
    metadata = {
        "dataset": name, "input_file": str(source), "variables": names,
        "selection_rule": "minimum_validation_reconstruction_mse",
        "truth_used_for_training_or_selection": False,
        "epochs": epochs, "split_seed": 42,
        "preprocessing": "supplied expression values without additional standardization",
        "settings": copy.deepcopy(HELA_TRAINING),
        "ensemble_seeds": list(dict.fromkeys(ensemble_seeds)),
        "model": {"latent_dim_c": 64, "latent_dim_u": 16, "u_scale": 0.2,
                  "edge_temperature": 1.0},
        "optimizer": {"name": "Adam", "learning_rate": 5e-3},
        "score_transformation": dict(score_config), "checkpoints": checkpoint_records,
        "device": str(device),
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved HeLa {name} models and edge scores under {output}.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True,
                        choices=["fmri", "dream4", "hela", "irma", "cigarettes_sw", "concrete"])
    parser.add_argument("--subdataset", default=None,
                        help="FMRI sim1/sim2, DREAM4 network name, HeLa hela_01-hela_05, or IRMA switch_on/switch_off")
    parser.add_argument("--repeat", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--lambda-dag-max", type=float, default=None)
    parser.add_argument("--alpha-l1-max", type=float, default=None)
    parser.add_argument("--alpha-l1", type=float, default=0.01)
    parser.add_argument("--alpha-l2", type=float, default=0.001)
    parser.add_argument("--kl-weight", type=float, default=None)
    parser.add_argument("--kl-u-weight", type=float, default=None)
    parser.add_argument("--hsic-weight", type=float, default=None)
    parser.add_argument("--u-scale", type=float, default=None)
    parser.add_argument("--edge-temperature", type=float, default=1.0)
    parser.add_argument("--target-mask-rate", type=float, default=None)
    parser.add_argument("--encoder-dropout", type=float, default=None)
    parser.add_argument("--parent-dropout", type=float, default=None)
    parser.add_argument("--parent-reliance-weight", type=float, default=None)
    parser.add_argument("--parent-reliance-margin", type=float, default=None)
    parser.add_argument("--zc-reliance-weight", type=float, default=None)
    parser.add_argument("--zc-reliance-margin", type=float, default=None)
    parser.add_argument("--latent-warmup-epochs", type=int, default=None)
    parser.add_argument("--targetwise-parent-reliance", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--temperature-init", type=float, default=5.0)
    parser.add_argument("--temperature-min", type=float, default=0.5)
    parser.add_argument("--kl-max-weight", type=float, default=0.02)
    parser.add_argument("--kl-warmup-frac", type=float, default=0.2)
    parser.add_argument("--latent-dim-c", type=int, default=16)
    parser.add_argument("--latent-dim-u", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--selection-rule", choices=["final", "val_mse", "oracle_auroc"], default="final")
    parser.add_argument("--allow-provisional", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    validate_inputs(causal_input_paths(args.dataset, args.subdataset))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dataset == "fmri":
        run_fmri(args, device)
    elif args.dataset == "dream4":
        run_dream4(args, device)
    elif args.dataset == "hela":
        run_hela(args, device)
    elif args.dataset == "irma":
        run_irma(args, device)
    elif args.dataset == "cigarettes_sw":
        run_cigarettes(args, device)
    elif args.dataset == "concrete":
        run_concrete(args, device)


if __name__ == "__main__":
    main()

