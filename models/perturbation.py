import torch
import torch.nn as nn


class CausalPerturbDAGCVAE(nn.Module):
    def __init__(
        self,
        num_genes: int,
        num_perturbations: int,
        latent_dim_c: int = 64,
        latent_dim_u: int = 16,
        perturb_dim: int = 32,
        hidden_dim: int = 128,
        u_scale: float = 0.15,
        perturb_scale: float = 1.0,
        edge_temperature: float = 1.0,
        perturb_gene_indices=None,
        knockdown_do_value: float = -1.5,
    ):
        super().__init__()
        self.num_genes = int(num_genes)
        self.num_perturbations = int(num_perturbations)
        self.latent_dim_c = int(latent_dim_c)
        self.latent_dim_u = int(latent_dim_u)
        self.perturb_dim = int(perturb_dim)
        self.u_scale = float(u_scale)
        self.perturb_scale = float(perturb_scale)
        self.edge_temperature = float(edge_temperature)
        self.knockdown_do_value = float(knockdown_do_value)
        if perturb_gene_indices is None:
            perturb_gene_indices = torch.full((num_perturbations,), -1, dtype=torch.long)
        else:
            perturb_gene_indices = torch.as_tensor(perturb_gene_indices, dtype=torch.long)
        self.register_buffer("perturb_gene_indices", perturb_gene_indices)

        self.edge_logits = nn.Parameter(torch.empty(num_genes, num_genes))
        nn.init.normal_(self.edge_logits, mean=-3.0, std=0.05)

        self.enc_c = nn.Sequential(
            nn.Linear(num_genes, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu_c = nn.Linear(hidden_dim, latent_dim_c)
        self.logvar_c = nn.Linear(hidden_dim, latent_dim_c)

        self.enc_u = nn.Sequential(
            nn.Linear(num_genes, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu_u = nn.Linear(hidden_dim, latent_dim_u)
        self.logvar_u = nn.Linear(hidden_dim, latent_dim_u)
        self.u_to_gene = nn.Linear(latent_dim_u, num_genes)

        self.perturb_embedding = nn.Embedding(num_perturbations, perturb_dim)
        nn.init.zeros_(self.perturb_embedding.weight)
        self.null_perturb = nn.Parameter(torch.zeros(perturb_dim))

        decoder_in = num_genes + latent_dim_c + perturb_dim
        self.decoder_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(decoder_in, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(num_genes)
            ]
        )

    def support_mask(self) -> torch.Tensor:
        support = torch.ones_like(self.edge_logits)
        support.fill_diagonal_(0.0)
        return support

    def get_edge_gate(self) -> torch.Tensor:
        logits = self.edge_logits / max(self.edge_temperature, 1e-6)
        return torch.sigmoid(logits) * self.support_mask()

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def encode_latents(self, x: torch.Tensor, deterministic: bool = False):
        h_c = self.enc_c(x)
        mu_c = self.mu_c(h_c)
        logvar_c = self.logvar_c(h_c)

        h_u = self.enc_u(x)
        mu_u = self.mu_u(h_u)
        logvar_u = self.logvar_u(h_u)

        if deterministic:
            z_c = mu_c
            z_u = mu_u
        else:
            z_c = self.reparameterize(mu_c, logvar_c)
            z_u = self.reparameterize(mu_u, logvar_u)

        return z_c, z_u, mu_c, logvar_c, mu_u, logvar_u

    def encode_perturbation(self, perturb_multi_hot: torch.Tensor) -> torch.Tensor:
        if self.num_perturbations == 0:
            return self.null_perturb.unsqueeze(0).expand(perturb_multi_hot.shape[0], -1)

        weights = perturb_multi_hot.float()
        embedding = self.perturb_scale * (weights @ self.perturb_embedding.weight)
        has_perturb = (weights.sum(dim=1, keepdim=True) > 0).float()
        return embedding + (1.0 - has_perturb) * self.null_perturb.unsqueeze(0)

    def decode_with_latents(
        self,
        x_for_parents: torch.Tensor,
        z_c: torch.Tensor,
        z_u: torch.Tensor,
        z_pert: torch.Tensor,
    ):
        A = self.get_edge_gate()
        u_gene = self.u_to_gene(z_u)
        outputs = []
        for target_idx, head in enumerate(self.decoder_heads):
            parent_inputs = x_for_parents * A[:, target_idx].unsqueeze(0)
            decoder_input = torch.cat([parent_inputs, z_c, z_pert], dim=1)
            out = head(decoder_input).squeeze(1) + self.u_scale * u_gene[:, target_idx]
            outputs.append(out)
        return torch.stack(outputs, dim=1), A

    def apply_do_intervention(
        self,
        x: torch.Tensor,
        perturb_multi_hot: torch.Tensor,
    ) -> torch.Tensor:
        if self.num_perturbations == 0:
            return x

        x_do = x.clone()
        active = perturb_multi_hot > 0
        for perturb_idx in range(self.num_perturbations):
            gene_idx = int(self.perturb_gene_indices[perturb_idx].item())
            if gene_idx < 0:
                continue
            rows = active[:, perturb_idx]
            if torch.any(rows):
                x_do[rows, gene_idx] = self.knockdown_do_value
        return x_do

    def reconstruct(
        self,
        x: torch.Tensor,
        perturb_multi_hot: torch.Tensor,
        deterministic: bool = False,
        x_encode: torch.Tensor = None,
        x_for_parents: torch.Tensor = None,
    ):
        if x_encode is None:
            x_encode = x
        if x_for_parents is None:
            x_for_parents = x
        z_c, z_u, mu_c, logvar_c, mu_u, logvar_u = self.encode_latents(
            x_encode,
            deterministic=deterministic,
        )
        z_pert = self.encode_perturbation(perturb_multi_hot)
        x_hat, A = self.decode_with_latents(x_for_parents, z_c, z_u, z_pert)
        return x_hat, A, mu_c, logvar_c, mu_u, logvar_u, z_c, z_u, z_pert

    def forward(
        self,
        x: torch.Tensor,
        perturb_multi_hot: torch.Tensor,
        x_encode: torch.Tensor = None,
        x_for_parents: torch.Tensor = None,
    ):
        return self.reconstruct(
            x=x,
            perturb_multi_hot=perturb_multi_hot,
            deterministic=False,
            x_encode=x_encode,
            x_for_parents=x_for_parents,
        )

    def counterfactual(
        self,
        x_control: torch.Tensor,
        perturb_multi_hot: torch.Tensor,
        deterministic: bool = True,
    ) -> torch.Tensor:
        z_c, z_u, *_ = self.encode_latents(x_control, deterministic=deterministic)
        z_pert = self.encode_perturbation(perturb_multi_hot)
        x_do = self.apply_do_intervention(x_control, perturb_multi_hot)
        x_hat, _ = self.decode_with_latents(x_do, z_c, z_u, z_pert)
        return x_hat

    @torch.no_grad()
    def predict_counterfactual(
        self,
        x_control: torch.Tensor,
        perturb_multi_hot: torch.Tensor,
        deterministic: bool = True,
    ) -> torch.Tensor:
        return self.counterfactual(
            x_control=x_control,
            perturb_multi_hot=perturb_multi_hot,
            deterministic=deterministic,
        )
