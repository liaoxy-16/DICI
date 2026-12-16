"""Shared paths and locked experiment settings for the DICI project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

CAUSAL_DATASETS = {
    "fmri": {
        "data_dir": DATA_ROOT / "fmri",
        "subdatasets": ("sim1", "sim2"),
        "raw_files": ("sim1/raw.csv", "sim2/raw.csv"),
        "truth_files": ("sim1/truth.csv", "sim2/truth.csv"),
    },
    "dream4": {
        "data_dir": DATA_ROOT / "dream4",
        "subdatasets": tuple(f"insilico_size10_{i}" for i in range(1, 6)),
        "expression_dir": DATA_ROOT / "dream4" / "DREAM4 training data",
        "gold_dir": DATA_ROOT / "dream4" / "DREAM4 gold standards",
    },
    "hela": {
        "data_dir": DATA_ROOT / "hela",
        "subdatasets": tuple(f"hela_0{i}" for i in range(1, 6)),
        "truth_file": DATA_ROOT / "hela" / "hela_truth.csv",
    },
    "irma": {
        "data_dir": DATA_ROOT / "irma",
        "subdatasets": ("switch_on", "switch_off"),
        "truth_file": DATA_ROOT / "irma" / "IRMA_gold.txt",
    },
    "cigarettes_sw": {
        "data_file": DATA_ROOT / "cigarettes_sw" / "CigarettesSW_full.csv",
        "output_dir": OUTPUT_ROOT / "causal_discovery" / "cigarettes_sw",
        "latent_dim_c": 4,
        "latent_dim_u": 2,
        "zc_scale": 0.45,
        "u_scale": 0.03,
        "edge_init_mean": -5.0,
        "edge_init_std": 0.02,
    },
    "concrete": {
        "data_file": DATA_ROOT / "concrete" / "Concrete_Data.csv",
        "output_dir": OUTPUT_ROOT / "causal_discovery" / "concrete",
    },
}

FMRI_TRAINING = {
    "sim1": {
        "epochs": 220, "batch_size": 256, "learning_rate": 0.005,
        "anneal_start_epoch": 50, "anneal_end_epoch": 150, "log_every": 25,
        "lambda_dag_max": 2.0, "alpha_l1_max": 0.005,
        "latent_dim_c": 64, "latent_dim_u": 16, "u_scale": 0.2,
        "kl_weight": 0.01, "kl_u_weight": 0.05,
        "target_mask_rate": 0.2, "encoder_dropout": 0.2,
        "parent_dropout": 0.1, "parent_reliance_weight": 0.5,
        "parent_reliance_margin": 0.04, "latent_warmup_epochs": 30,
    },
    "sim2": {
        "epochs": 250, "batch_size": 256, "learning_rate": 0.005,
        "anneal_start_epoch": 50, "anneal_end_epoch": 150, "log_every": 25,
        "lambda_dag_max": 2.0, "alpha_l1_max": 0.005,
        "latent_dim_c": 64, "latent_dim_u": 16, "u_scale": 0.2,
        "kl_weight": 0.01, "kl_u_weight": 0.05,
        "target_mask_rate": 0.15, "encoder_dropout": 0.1,
        "parent_dropout": 0.05, "parent_reliance_weight": 0.3,
        "parent_reliance_margin": 0.03, "latent_warmup_epochs": 20,
    },
}

DREAM4_TRAINING = {
    "epochs": 500,
    "batch_size": 64,
    "val_ratio": 0.2,
    "learning_rate": 1e-2,
    "seeds": [42, 100, 123, 313, 404, 456, 505, 606, 777, 888, 999, 2023, 2024, 2025, 2026, 3333],
    "log_every": 50,
    "lambda_dag_max": 0.2,
    "alpha_l1": 0.01,
    "alpha_l2": 0.001,
    "latent_dim_c": 16,
    "latent_dim_u": 4,
    "hidden_dim": 64,
    "dropout": 0.1,
    "temperature_init": 5.0,
    "temperature_min": 0.5,
    "kl_max_weight": 0.02,
    "kl_warmup_frac": 0.2,
    "hsic_weight": 1.0,
    "grad_clip": 1.0,
    "selection_rule": "final",
}

HELA_TRAINING = {
    "epochs": 300,
    "log_every": 50,
    "lambda_dag_max": 0.5,
    "alpha_l1_max": 0.001,
    "kl_weight": 0.01,
    "kl_u_weight": 0.05,
    "hsic_weight": 1.0,
    "seed": 42,
    "val_ratio": 0.2,
    "batch_size": 32,
    "ensemble_seeds": [42, 100, 2026, 777, 999],
    "subdatasets": {
        "hela_01": {"score_source": "ensemble", "score_mode": "forward_minus_reverse", "score_lambda": 1.35},
        "hela_02": {"score_source": "ensemble", "score_mode": "forward_minus_reverse", "score_lambda": 0.45},
        "hela_03": {"score_source": "ensemble", "score_mode": "raw", "score_lambda": 0.0},
        "hela_04": {"score_source": "ensemble", "score_mode": "raw", "score_lambda": 0.0},
        "hela_05": {"score_source": "single", "score_mode": "reverse_minus_forward", "score_lambda": 1.25},
    },
    "shortcut_on": {
        "target_mask_rate": 0.2,
        "encoder_dropout": 0.2,
        "parent_dropout": 0.1,
        "parent_reliance_weight": 0.5,
        "parent_reliance_margin": 0.04,
        "latent_warmup_epochs": 30,
    },
}

IRMA_TRAINING = {
    "switch_on": {
        "seed": 42, "epochs": 300, "log_every": 50, "lambda_dag_max": 0.0,
        "alpha_l1_max": 0.001, "kl_weight": 0.01, "kl_u_weight": 0.05,
        "hsic_weight": 1.0, "u_scale": 0.0, "edge_temperature": 1.0,
        "batch_size": 256, "val_ratio": 0.2, "learning_rate": 5e-3,
        "target_mask_rate": 0.2, "parent_reliance_weight": 0.5,
        "parent_reliance_margin": 0.04, "targetwise_parent_reliance": True,
        "zc_reliance_weight": 0.08, "zc_reliance_margin": 0.01,
        "latent_warmup_epochs": 30, "encoder_dropout": 0.2, "parent_dropout": 0.1,
    },
    "switch_off": {
        "seed": 4, "epochs": 50, "log_every": 50, "lambda_dag_max": 0.0,
        "alpha_l1_max": 0.005, "kl_weight": 0.01, "kl_u_weight": 0.05,
        "hsic_weight": 0.1, "u_scale": 0.0, "edge_temperature": 1.0,
        "batch_size": 256, "val_ratio": 0.2, "learning_rate": 5e-3,
        "target_mask_rate": 0.15, "parent_reliance_weight": 0.3,
        "parent_reliance_margin": 0.03, "targetwise_parent_reliance": True,
        "zc_reliance_weight": 0.0, "zc_reliance_margin": 0.01,
        "latent_warmup_epochs": 20, "encoder_dropout": 0.1, "parent_dropout": 0.05,
    },
}

CIGARETTES_SW_TRAINING = {
    "standardize": True,
    "target_variable": "packs",
    "feature_variables": ["population", "income_per_capita", "taxs", "price"],
    "log_transform_population": True,
    "seeds": [42, 100, 2026, 777, 999],
    "val_ratio": 0.2,
    "batch_size": 32,
    "epochs": 500,
    "log_every": 50,
    "val_split_seed": 42,
    "learning_rate": 2e-3,
    "lambda_dag_max": 20.0,
    "alpha_l1_max": 0.20,
    "x_recon_weight": 1.0,
    "y_loss_weight": 4.0,
    "kl_weight": 0.05,
    "kl_u_weight": 0.15,
    "residual_independence_weight": 0.35,
    "reciprocal_edge_weight": 30.0,
    "latent_dim_c": 4,
    "latent_dim_u": 2,
    "zc_scale": 0.45,
    "u_scale": 0.03,
    "edge_init_mean": -5.0,
    "edge_init_std": 0.02,
    "anti_memorization": {
        "target_mask_rate": 0.1,
        "encoder_dropout": 0.1,
        "parent_dropout": 0.02,
        "parent_reliance_weight": 1.2,
        "parent_reliance_margin": 0.08,
        "latent_warmup_epochs": 80,
    },
}

CONCRETE_TRAINING = {
    "target_variable": "Concrete compressive strength",
    "seed": 42,
    "val_ratio": 0.2,
    "batch_size": 256,
    "epochs": 300,
    "log_every": 50,
    "lambda_dag_max": 2.0,
    "alpha_l1_max": 0.005,
    "y_loss_weight": 5.0,
    "learning_rate": 5e-3,
    "robust_mode": "switch_off",
    "robust_switch_off": {
        "target_mask_rate": 0.15,
        "encoder_dropout": 0.1,
        "parent_dropout": 0.05,
        "parent_reliance_weight": 0.3,
        "parent_reliance_margin": 0.03,
        "latent_warmup_epochs": 20,
        "kl_weight": 0.01,
        "kl_u_weight": 0.05,
    },
}


@dataclass
class PerturbConfig:
    h5ad_path: Path = DATA_ROOT / "perturbseq" / "DixitRegev2016.h5ad"
    cell_metadata_path: Path = DATA_ROOT / "perturbseq" / "cell_metadata.csv"
    output_dir: Path = OUTPUT_ROOT / "perturbation" / "default"
    model_dir: Path = OUTPUT_ROOT / "perturbation" / "default" / "models"
    seed: int = 42
    max_genes: int = 300
    min_cells_per_target: int = 80
    max_epochs: int = 80
    batch_size: int = 256
    lr: float = 2e-3
    val_ratio: float = 0.15
    test_target_ratio: float = 0.20
    split_mode: str = "heldout_target"
    cell_test_ratio: float = 0.15
    latent_dim_c: int = 64
    latent_dim_u: int = 16
    perturb_dim: int = 32
    hidden_dim: int = 128
    u_scale: float = 0.15
    perturb_scale: float = 1.0
    delta_output_scale: float = 1.0
    kl_c_weight: float = 0.01
    kl_u_weight: float = 0.03
    dag_weight_max: float = 0.0
    l1_weight_max: float = 0.0001
    hsic_weight: float = 0.1
    group_delta_weight: float = 2.0
    group_delta_every: int = 1
    group_delta_max_groups: int = 6
    group_delta_cells_per_group: int = 128
    save_heldout_metrics: bool = False
    parent_dropout: float = 0.1
    encoder_dropout: float = 0.2
    target_mask_rate: float = 0.2
    knockdown_do_value: float = -1.5
    log_every: int = 5


PerturbationConfig = PerturbConfig


GWAS_DATASETS = {
    "t2d": {
        "data_file": DATA_ROOT / "gwas" / "t2d_amino_acids_data.csv",
        "output_dir": OUTPUT_ROOT / "gwas",
        "hsic_constraint": "mu_only",
        "folds": 5,
        "category": "Amino_Acids",
        "latent_dim_c": 2, "latent_dim_u": 2, "batch_size": 32,
        "lr": 5e-4, "weight_decay": 1e-4, "max_epochs": 800, "patience": 100,
        "anneal_epochs": 200, "hsic_weight_max": 2.0, "latent_indep_weight_max": 0.2,
        "kl_weight_max": 0.01, "x_recon_weight": 50.0, "feature_weight_strength": 0.35,
        "scale_factor": 10.0, "min_y_se": 1e-4, "seed": 42, "log_interval": 20,
    },
    "amd": {
        "data_file": DATA_ROOT / "gwas" / "amd_fatty_acids_data.csv",
        "output_dir": OUTPUT_ROOT / "gwas",
        "hsic_constraint": "mu_only",
        "folds": 5,
        "category": "Fatty_Acids",
        "latent_dim_c": 2, "latent_dim_u": 2, "batch_size": 32,
        "lr": 5e-4, "weight_decay": 1e-4, "max_epochs": 800, "patience": 100,
        "anneal_epochs": 200, "hsic_weight_max": 2.0, "latent_indep_weight_max": 0.2,
        "kl_weight_max": 0.01, "x_recon_weight": 50.0, "feature_weight_strength": 0.35,
        "scale_factor": 10.0, "min_y_se": 1e-4, "seed": 42, "log_interval": 20,
    },
}


def dataset_config(name: str) -> dict:
    """Return configuration for a supported dataset or task."""
    key = name.lower()
    if key in CAUSAL_DATASETS:
        return CAUSAL_DATASETS[key]
    if key in GWAS_DATASETS:
        return GWAS_DATASETS[key]
    raise ValueError(f"Unknown DICI dataset or task: {name}")
