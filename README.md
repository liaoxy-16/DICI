# DICI
**Decoupled-latent Interventional Causal Inference**

Identifying regulatory directions and predicting gene perturbation responses are important challenges in gene regulatory network inference and single-cell perturbation analysis. Methods based on deep generative models offer a way to capture complex gene-expression patterns and predict perturbation responses. However, many methods represent shared structural information and sample-specific variation within the same latent space, making their contributions difficult to distinguish. This limits the interpretability of regulatory inference and response prediction.
Here, we present DICI (Decoupled-latent Interventional Causal Inference). DICI infers candidate regulatory relationships without requiring time-series data or a predefined regulatory network. Its key innovation is to learn separate latent representations for shared structural information and sample-specific residual variation. DICI combines shared patterns learned from gene-expression data with candidate-parent inputs selected by directed-edge gates to predict each target gene, while a separate pathway captures sample-specific variation. After model training, DICI keeps the model parameters and latent background fixed while changing the specified input or perturbation condition. This reduces the influence of background variation on predicted responses.
Evaluations on simulated and real biological datasets show that DICI can identify candidate regulatory directions and predict gene-expression responses to both perturbations seen during training and perturbations excluded from training. Analyses of GWAS summary statistics further show that DICI can estimate how changes in exposure-associated inputs affect predicted outcome effects. Overall, DICI combines regulatory-direction inference with perturbation-response prediction in one framework, providing a way to study regulatory relationships and predict responses to changes in genes or exposure-associated inputs.

![DICI framework](./Fig%201.png)

## Model definitions

| File | Description |
|------|-------------|
| `models/causal_discovery.py` | Defines the causal discovery models, directed-edge gates, latent encoders and target-specific decoders for different datasets. |
| `models/perturbation.py` | Defines the single-cell perturbation model, including perturbation embeddings and counterfactual expression prediction. |
| `models/gwas.py` | Defines the dual-latent model for GWAS summary statistics, exposure reconstruction and outcome prediction. |

## Model training

| File | Description |
|------|-------------|
| `train/train_causal_discovery.py` | Trains causal discovery models and generates directed-edge scores, model checkpoints and training logs. |
| `train/train_perturbation.py` | Prepares single-cell data, constructs training and test sets, and trains the perturbation response model. |
| `train/train_gwas.py` | Trains GWAS models using cross-validation and saves the models for each fold. |

## Intervention and prediction

| File | Description |
|------|-------------|
| `intervene/intervene_causal_discovery.py` | Estimates how changes in source variables affect the predicted values of target variables. |
| `intervene/intervene_perturbation.py` | Predicts gene expression after specified perturbations and calculates gene-level expression changes. |
| `intervene/intervene_gwas.py` | Estimates how changes in exposure-associated inputs affect predicted outcome effects and combines estimates across folds. |

## Configuration and utilities

| File | Description |
|------|-------------|
| `config.py` | Defines dataset paths, output directories, model parameters and training settings. |
| `data_utils.py` | Provides functions for locating datasets and checking input files. |
| `utils.py` | Provides shared functions for setting random seeds and reading and writing JSON files. |
| `__init__.py` | Initializes the DICI Python package. |
| `models/__init__.py` | Initializes the model package. |
| `train/__init__.py` | Initializes the training package. |
| `intervene/__init__.py` | Initializes the intervention package. |


