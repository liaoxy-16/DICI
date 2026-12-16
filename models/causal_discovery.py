"""Dataset-specific causal discovery architectures with their original parameter layouts."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class fmri_CausalDAG_CVAE(nn.Module):
    def __init__(
        self,
        num_vars: int,
        skeleton_mask: torch.Tensor,
        latent_dim_c=64,
        latent_dim_u=16,
        u_scale=0.2,
        edge_init_mean=0.0,
        edge_init_std=0.1,
        edge_temperature=1.0,
        pairwise_competition=False,
        edge_competition_temperature=1.0,
        zc_decoder_scale=1.0,
    ):
        super().__init__()
        self.d = num_vars
        self.latent_dim_c = latent_dim_c
        self.u_scale = u_scale
        self.edge_temperature = edge_temperature
        self.pairwise_competition = bool(pairwise_competition)
        self.edge_competition_temperature = float(edge_competition_temperature)
        self.zc_decoder_scale = float(zc_decoder_scale)
        self.register_buffer("skeleton", skeleton_mask)

        # edge_logits represent structure scores; sigmoid(edge_logits) is the edge gate
        self.edge_logits = nn.Parameter(torch.empty(self.d, self.d))
        nn.init.normal_(self.edge_logits, mean=edge_init_mean, std=edge_init_std)

        self.enc_c = nn.Sequential(
            nn.Linear(self.d, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim_c),
        )
        self.mu_c = nn.Linear(latent_dim_c, latent_dim_c)
        self.logvar_c = nn.Linear(latent_dim_c, latent_dim_c)

        self.enc_u = nn.Sequential(
            nn.Linear(self.d, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim_u),
        )
        self.mu_u = nn.Linear(latent_dim_u, self.d)
        self.logvar_u = nn.Linear(latent_dim_u, self.d)

        self.decoder_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.d + latent_dim_c, 128),
                    nn.ReLU(),
                    nn.Linear(128, 1),
                )
                for _ in range(self.d)
            ]
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def _support_mask(self):
        mask = 1.0 - torch.eye(self.d, device=self.edge_logits.device)
        return self.skeleton * mask

    def get_edge_logits(self):
        return self.edge_logits

    def get_edge_gate(self, temperature=None):
        temp = self.edge_temperature if temperature is None else temperature
        logits = self.get_edge_logits() / max(float(temp), 1e-6)
        support = self._support_mask()
        independent_gate = torch.sigmoid(logits) * support
        if not self.pairwise_competition:
            return independent_gate

        both_directions = support * support.T
        one_way_only = support * (1.0 - both_directions)

        pair_strength = torch.maximum(independent_gate, independent_gate.T)
        comp_temp = max(float(self.edge_competition_temperature), 1e-6)
        direction_prob = torch.sigmoid((self.edge_logits - self.edge_logits.T) / comp_temp)
        competed_gate = pair_strength * direction_prob * both_directions

        return competed_gate + independent_gate * one_way_only

    def edge_direction_entropy(self):
        """Entropy of pairwise direction probabilities; lower means clearer direction."""
        support = self._support_mask()
        both_directions = support * support.T
        upper = torch.triu(both_directions, diagonal=1) > 0
        if not torch.any(upper):
            return self.edge_logits.new_tensor(0.0)

        comp_temp = max(float(self.edge_competition_temperature), 1e-6)
        p = torch.sigmoid((self.edge_logits - self.edge_logits.T) / comp_temp)[upper]
        eps = 1e-8
        return -(p * torch.log(p + eps) + (1.0 - p) * torch.log(1.0 - p + eps)).mean()

    def get_masked_A(self):
        # Backward-compatible name used by the training / intervention scripts.
        return self.get_edge_gate()

    def encode_latents(self, x, deterministic=False):
        h_c = self.enc_c(x)
        mu_c_val = self.mu_c(h_c)
        logvar_c_val = self.logvar_c(h_c)

        h_u = self.enc_u(x)
        mu_u_val = self.mu_u(h_u)
        logvar_u_val = self.logvar_u(h_u)

        if deterministic:
            z_c = mu_c_val
            z_u = mu_u_val
        else:
            z_c = self.reparameterize(mu_c_val, logvar_c_val)
            z_u = self.reparameterize(mu_u_val, logvar_u_val)

        return z_c, z_u, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val

    def decode_with_latents(self, x_for_parents, z_c, z_u, latent_scale=1.0):
        edge_gate = self.get_edge_gate()
        outputs = []
        z_c_eff = z_c * float(latent_scale) * self.zc_decoder_scale
        z_u_eff = z_u * float(latent_scale)

        for target_idx, head in enumerate(self.decoder_heads):
            parent_inputs = x_for_parents * edge_gate[:, target_idx].unsqueeze(0)
            decode_input = torch.cat([parent_inputs, z_c_eff], dim=-1)
            target_hat = head(decode_input).squeeze(-1) + self.u_scale * z_u_eff[:, target_idx]
            outputs.append(target_hat)

        return torch.stack(outputs, dim=-1), edge_gate

    def reconstruct(
        self,
        x,
        deterministic=False,
        x_encode=None,
        x_for_parents=None,
        latent_scale=1.0,
    ):
        if x_encode is None:
            x_encode = x
        if x_for_parents is None:
            x_for_parents = x

        z_c, z_u, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val = self.encode_latents(
            x_encode, deterministic=deterministic
        )
        x_hat, edge_gate = self.decode_with_latents(
            x_for_parents, z_c, z_u, latent_scale=latent_scale
        )

        return x_hat, edge_gate, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val, z_u, z_c

    def forward(self, x, x_encode=None, x_for_parents=None, latent_scale=1.0):
        return self.reconstruct(
            x,
            deterministic=False,
            x_encode=x_encode,
            x_for_parents=x_for_parents,
            latent_scale=latent_scale,
        )


def fmri_compute_dag_penalty(A):
    A_sq = A * A
    try:
        expm_A = torch.linalg.matrix_exp(A_sq)
    except AttributeError:
        try:
            expm_A = torch.matrix_exp(A_sq)
        except AttributeError:
            I = torch.eye(A.shape[0], device=A.device)
            A4 = torch.matmul(A_sq, A_sq)
            expm_A = I + A_sq + (A4 / 2.0) + (torch.matmul(A4, A_sq) / 6.0)
    return torch.trace(expm_A) - A.shape[0]

import torch
import torch.nn as nn


class dream4_CausalDAG_CVAE(nn.Module):
    def __init__(
        self,
        num_vars: int,
        skeleton_mask: torch.Tensor,
        latent_dim_c=16,
        latent_dim_u=4,
        hidden_dim=64,
        u_scale=0.2,
        edge_init_mean=0.0,
        edge_init_std=0.1,
        edge_temperature=5.0,
        dropout=0.1,
        pcorr_init=None,
    ):
        super().__init__()
        self.d = num_vars
        self.latent_dim_c = latent_dim_c
        self.hidden_dim = hidden_dim
        self.u_scale = u_scale
        self.edge_temperature = edge_temperature
        self.register_buffer("skeleton", skeleton_mask)

        # --- Edge logits with optional pcorr-based initialization ---
        self.edge_logits = nn.Parameter(torch.empty(self.d, self.d))
        if pcorr_init is not None:
            self._init_edge_logits_from_pcorr(pcorr_init)
        else:
            nn.init.normal_(self.edge_logits, mean=edge_init_mean, std=edge_init_std)

        # Encoder C (content / shared latent)
        self.enc_c = nn.Sequential(
            nn.Linear(self.d, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim_c),
        )
        self.mu_c = nn.Linear(latent_dim_c, latent_dim_c)
        self.logvar_c = nn.Linear(latent_dim_c, latent_dim_c)

        # Encoder U (per-variable independent noise)
        self.enc_u = nn.Sequential(
            nn.Linear(self.d, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim_u),
        )
        self.mu_u = nn.Linear(latent_dim_u, self.d)
        self.logvar_u = nn.Linear(latent_dim_u, self.d)

        # Decoder heads: one MLP per target variable
        self.decoder_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.d + latent_dim_c, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(self.d)
            ]
        )

    def _init_edge_logits_from_pcorr(self, pcorr):
        """Initialize edge_logits so sigmoid(edge_logits) ≈ abs(pcorr) on skeleton edges."""
        pcorr_abs = torch.as_tensor(pcorr, dtype=torch.float32).to(self.skeleton.device)
        pcorr_abs = pcorr_abs * self.skeleton  # only skeleton edges
        # Clamp to avoid log(0) issues; map [pcorr_min, 0.99] → logit space
        eps = 1e-3
        pcorr_clamped = torch.clamp(pcorr_abs, eps, 1.0 - eps)
        # inverse sigmoid: log(p/(1-p))
        init_logits = torch.log(pcorr_clamped / (1.0 - pcorr_clamped))
        # For non-skeleton entries (pcorr ≈ 0), set large negative logits → sigmoid ≈ 0
        init_logits = torch.where(self.skeleton > 0.5, init_logits, torch.full_like(init_logits, -5.0))
        with torch.no_grad():
            self.edge_logits.copy_(init_logits.to(self.edge_logits.device))

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def _support_mask(self):
        mask = 1.0 - torch.eye(self.d, device=self.edge_logits.device)
        return self.skeleton * mask

    def get_edge_logits(self):
        return self.edge_logits

    def get_edge_gate(self, temperature=None):
        temp = self.edge_temperature if temperature is None else temperature
        logits = self.get_edge_logits() / max(float(temp), 1e-6)
        return torch.sigmoid(logits) * self._support_mask()

    def get_masked_A(self):
        return self.get_edge_gate()

    def encode_latents(self, x, deterministic=False):
        h_c = self.enc_c(x)
        mu_c_val = self.mu_c(h_c)
        logvar_c_val = self.logvar_c(h_c)

        h_u = self.enc_u(x)
        mu_u_val = self.mu_u(h_u)
        logvar_u_val = self.logvar_u(h_u)

        if deterministic:
            z_c = mu_c_val
            z_u = mu_u_val
        else:
            z_c = self.reparameterize(mu_c_val, logvar_c_val)
            z_u = self.reparameterize(mu_u_val, logvar_u_val)

        return z_c, z_u, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val

    def decode_with_latents(self, x_for_parents, z_c, z_u):
        edge_gate = self.get_edge_gate()
        outputs = []

        for target_idx, head in enumerate(self.decoder_heads):
            parent_inputs = x_for_parents * edge_gate[:, target_idx].unsqueeze(0)
            decode_input = torch.cat([parent_inputs, z_c], dim=-1)
            target_hat = head(decode_input).squeeze(-1) + self.u_scale * z_u[:, target_idx]
            outputs.append(target_hat)

        return torch.stack(outputs, dim=-1), edge_gate

    def reconstruct(self, x, deterministic=False):
        z_c, z_u, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val = self.encode_latents(
            x, deterministic=deterministic
        )
        x_hat, edge_gate = self.decode_with_latents(x, z_c, z_u)

        return x_hat, edge_gate, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val, z_u

    def forward(self, x):
        return self.reconstruct(x, deterministic=False)


def dream4_compute_dag_penalty(A):
    A_sq = A * A
    try:
        expm_A = torch.linalg.matrix_exp(A_sq)
    except AttributeError:
        try:
            expm_A = torch.matrix_exp(A_sq)
        except AttributeError:
            I = torch.eye(A.shape[0], device=A.device)
            A4 = torch.matmul(A_sq, A_sq)
            expm_A = I + A_sq + (A4 / 2.0) + (torch.matmul(A4, A_sq) / 6.0)
    return torch.trace(expm_A) - A.shape[0]

import torch
import torch.nn as nn


class hela_CausalDAG_CVAE(nn.Module):
    def __init__(
        self,
        num_vars: int,
        skeleton_mask: torch.Tensor,
        latent_dim_c=64,
        latent_dim_u=16,
        u_scale=0.2,
        edge_init_mean=0.0,
        edge_init_std=0.1,
        edge_temperature=1.0,
    ):
        super().__init__()
        self.d = num_vars
        self.latent_dim_c = latent_dim_c
        self.u_scale = u_scale
        self.edge_temperature = edge_temperature
        self.register_buffer("skeleton", skeleton_mask)

        # edge_logits represent structure scores; sigmoid(edge_logits) is the edge gate
        self.edge_logits = nn.Parameter(torch.empty(self.d, self.d))
        nn.init.normal_(self.edge_logits, mean=edge_init_mean, std=edge_init_std)

        self.enc_c = nn.Sequential(
            nn.Linear(self.d, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim_c),
        )
        self.mu_c = nn.Linear(latent_dim_c, latent_dim_c)
        self.logvar_c = nn.Linear(latent_dim_c, latent_dim_c)

        self.enc_u = nn.Sequential(
            nn.Linear(self.d, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim_u),
        )
        self.mu_u = nn.Linear(latent_dim_u, self.d)
        self.logvar_u = nn.Linear(latent_dim_u, self.d)

        self.decoder_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.d + latent_dim_c, 128),
                    nn.ReLU(),
                    nn.Linear(128, 1),
                )
                for _ in range(self.d)
            ]
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def _support_mask(self):
        mask = 1.0 - torch.eye(self.d, device=self.edge_logits.device)
        return self.skeleton * mask

    def get_edge_logits(self):
        return self.edge_logits

    def get_edge_gate(self, temperature=None):
        temp = self.edge_temperature if temperature is None else temperature
        logits = self.get_edge_logits() / max(float(temp), 1e-6)
        return torch.sigmoid(logits) * self._support_mask()

    def get_masked_A(self):
        # Backward-compatible name used by the training / intervention scripts.
        return self.get_edge_gate()

    def encode_latents(self, x, deterministic=False):
        h_c = self.enc_c(x)
        mu_c_val = self.mu_c(h_c)
        logvar_c_val = self.logvar_c(h_c)

        h_u = self.enc_u(x)
        mu_u_val = self.mu_u(h_u)
        logvar_u_val = self.logvar_u(h_u)

        if deterministic:
            z_c = mu_c_val
            z_u = mu_u_val
        else:
            z_c = self.reparameterize(mu_c_val, logvar_c_val)
            z_u = self.reparameterize(mu_u_val, logvar_u_val)

        return z_c, z_u, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val

    def decode_with_latents(self, x_for_parents, z_c, z_u):
        edge_gate = self.get_edge_gate()
        outputs = []

        for target_idx, head in enumerate(self.decoder_heads):
            parent_inputs = x_for_parents * edge_gate[:, target_idx].unsqueeze(0)
            decode_input = torch.cat([parent_inputs, z_c], dim=-1)
            target_hat = head(decode_input).squeeze(-1) + self.u_scale * z_u[:, target_idx]
            outputs.append(target_hat)

        return torch.stack(outputs, dim=-1), edge_gate

    def reconstruct_with_latents(
        self,
        x,
        deterministic=False,
        x_encode=None,
        x_for_parents=None,
        latent_scale=1.0,
    ):
        if x_encode is None:
            x_encode = x
        if x_for_parents is None:
            x_for_parents = x

        z_c, z_u, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val = self.encode_latents(
            x_encode, deterministic=deterministic
        )
        z_c_eff = z_c * latent_scale
        z_u_eff = z_u * latent_scale
        x_hat, edge_gate = self.decode_with_latents(x_for_parents, z_c_eff, z_u_eff)

        return (
            x_hat,
            edge_gate,
            mu_c_val,
            logvar_c_val,
            mu_u_val,
            logvar_u_val,
            z_c_eff,
            z_u_eff,
        )

    def reconstruct(
        self,
        x,
        deterministic=False,
        x_encode=None,
        x_for_parents=None,
        latent_scale=1.0,
    ):
        (
            x_hat,
            edge_gate,
            mu_c_val,
            logvar_c_val,
            mu_u_val,
            logvar_u_val,
            _,
            z_u_eff,
        ) = self.reconstruct_with_latents(
            x,
            deterministic=deterministic,
            x_encode=x_encode,
            x_for_parents=x_for_parents,
            latent_scale=latent_scale,
        )

        return x_hat, edge_gate, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val, z_u_eff

    def forward(self, x, x_encode=None, x_for_parents=None, latent_scale=1.0):
        return self.reconstruct(
            x,
            deterministic=False,
            x_encode=x_encode,
            x_for_parents=x_for_parents,
            latent_scale=latent_scale,
        )


def hela_compute_dag_penalty(A):
    A_sq = A * A
    try:
        expm_A = torch.linalg.matrix_exp(A_sq)
    except AttributeError:
        try:
            expm_A = torch.matrix_exp(A_sq)
        except AttributeError:
            I = torch.eye(A.shape[0], device=A.device)
            A4 = torch.matmul(A_sq, A_sq)
            expm_A = I + A_sq + (A4 / 2.0) + (torch.matmul(A4, A_sq) / 6.0)
    return torch.trace(expm_A) - A.shape[0]

import torch
import torch.nn as nn


class irma_CausalDAG_CVAE(nn.Module):
    def __init__(
        self,
        num_vars: int,
        skeleton_mask: torch.Tensor,
        latent_dim_c=64,
        latent_dim_u=16,
        u_scale=0.2,
        edge_init_mean=0.0,
        edge_init_std=0.1,
        edge_temperature=1.0,
    ):
        super().__init__()
        self.d = num_vars
        self.latent_dim_c = latent_dim_c
        self.u_scale = u_scale
        self.edge_temperature = edge_temperature
        self.register_buffer("skeleton", skeleton_mask)

        # edge_logits represent structure scores; sigmoid(edge_logits) is the edge gate
        self.edge_logits = nn.Parameter(torch.empty(self.d, self.d))
        nn.init.normal_(self.edge_logits, mean=edge_init_mean, std=edge_init_std)

        self.enc_c = nn.Sequential(
            nn.Linear(self.d, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim_c),
        )
        self.mu_c = nn.Linear(latent_dim_c, latent_dim_c)
        self.logvar_c = nn.Linear(latent_dim_c, latent_dim_c)

        self.enc_u = nn.Sequential(
            nn.Linear(self.d, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim_u),
        )
        self.mu_u = nn.Linear(latent_dim_u, self.d)
        self.logvar_u = nn.Linear(latent_dim_u, self.d)

        self.decoder_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.d + latent_dim_c, 128),
                    nn.ReLU(),
                    nn.Linear(128, 1),
                )
                for _ in range(self.d)
            ]
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def _support_mask(self):
        mask = 1.0 - torch.eye(self.d, device=self.edge_logits.device)
        return self.skeleton * mask

    def get_edge_logits(self):
        return self.edge_logits

    def get_edge_gate(self, temperature=None):
        temp = self.edge_temperature if temperature is None else temperature
        logits = self.get_edge_logits() / max(float(temp), 1e-6)
        return torch.sigmoid(logits) * self._support_mask()

    def get_masked_A(self):
        # Backward-compatible name used by the training / intervention scripts.
        return self.get_edge_gate()

    def encode_latents(self, x, deterministic=False):
        h_c = self.enc_c(x)
        mu_c_val = self.mu_c(h_c)
        logvar_c_val = self.logvar_c(h_c)

        h_u = self.enc_u(x)
        mu_u_val = self.mu_u(h_u)
        logvar_u_val = self.logvar_u(h_u)

        if deterministic:
            z_c = mu_c_val
            z_u = mu_u_val
        else:
            z_c = self.reparameterize(mu_c_val, logvar_c_val)
            z_u = self.reparameterize(mu_u_val, logvar_u_val)

        return z_c, z_u, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val

    def decode_with_latents(self, x_for_parents, z_c, z_u):
        edge_gate = self.get_edge_gate()
        outputs = []

        for target_idx, head in enumerate(self.decoder_heads):
            parent_inputs = x_for_parents * edge_gate[:, target_idx].unsqueeze(0)
            decode_input = torch.cat([parent_inputs, z_c], dim=-1)
            target_hat = head(decode_input).squeeze(-1) + self.u_scale * z_u[:, target_idx]
            outputs.append(target_hat)

        return torch.stack(outputs, dim=-1), edge_gate

    def reconstruct(
        self,
        x,
        deterministic=False,
        x_encode=None,
        latent_scale=1.0,
        parent_dropout_rate=0.0,
    ):
        if x_encode is None:
            x_encode = x

        z_c, z_u, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val = self.encode_latents(
            x_encode, deterministic=deterministic
        )
        z_c = z_c * latent_scale
        z_u = z_u * latent_scale

        x_for_parents = x
        if self.training and parent_dropout_rate > 0.0:
            keep_prob = 1.0 - parent_dropout_rate
            parent_mask = torch.bernoulli(torch.full_like(x, keep_prob)) / max(keep_prob, 1e-6)
            x_for_parents = x * parent_mask

        x_hat, edge_gate = self.decode_with_latents(x_for_parents, z_c, z_u)

        return x_hat, edge_gate, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val, z_u

    def forward(self, x, x_encode=None, latent_scale=1.0, parent_dropout_rate=0.0):
        return self.reconstruct(
            x,
            deterministic=False,
            x_encode=x_encode,
            latent_scale=latent_scale,
            parent_dropout_rate=parent_dropout_rate,
        )


def irma_compute_dag_penalty(A):
    A_sq = A * A
    try:
        expm_A = torch.linalg.matrix_exp(A_sq)
    except AttributeError:
        try:
            expm_A = torch.matrix_exp(A_sq)
        except AttributeError:
            I = torch.eye(A.shape[0], device=A.device)
            A4 = torch.matmul(A_sq, A_sq)
            expm_A = I + A_sq + (A4 / 2.0) + (torch.matmul(A4, A_sq) / 6.0)
    return torch.trace(expm_A) - A.shape[0]

import torch
import torch.nn as nn


class cigarettes_sw_CausalDAG_CVAE(nn.Module):
    def __init__(
        self,
        num_vars: int,
        skeleton_mask: torch.Tensor,
        latent_dim_c=64,
        latent_dim_u=16,
        zc_scale=1.0,
        u_scale=0.2,
        edge_init_mean=0.0,
        edge_init_std=0.1,
        edge_temperature=1.0,
        use_zc=True,
        use_zu=True,
    ):
        super().__init__()
        self.d = num_vars
        self.latent_dim_c = latent_dim_c
        self.zc_scale = zc_scale
        self.u_scale = u_scale
        self.edge_temperature = edge_temperature
        self.use_zc = use_zc
        self.use_zu = use_zu
        self.register_buffer("skeleton", skeleton_mask)

        # edge_logits represent structure scores; sigmoid(edge_logits) is the edge gate
        self.edge_logits = nn.Parameter(torch.empty(self.d, self.d))
        nn.init.normal_(self.edge_logits, mean=edge_init_mean, std=edge_init_std)

        self.enc_c = nn.Sequential(
            nn.Linear(self.d, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim_c),
        )
        self.mu_c = nn.Linear(latent_dim_c, latent_dim_c)
        self.logvar_c = nn.Linear(latent_dim_c, latent_dim_c)

        self.enc_u = nn.Sequential(
            nn.Linear(self.d, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim_u),
        )
        self.mu_u = nn.Linear(latent_dim_u, self.d)
        self.logvar_u = nn.Linear(latent_dim_u, self.d)

        self.decoder_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.d + latent_dim_c, 128),
                    nn.ReLU(),
                    nn.Linear(128, 1),
                )
                for _ in range(self.d)
            ]
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def _support_mask(self):
        mask = 1.0 - torch.eye(self.d, device=self.edge_logits.device)
        return self.skeleton * mask

    def get_edge_logits(self):
        return self.edge_logits

    def get_edge_gate(self, temperature=None):
        temp = self.edge_temperature if temperature is None else temperature
        logits = self.get_edge_logits() / max(float(temp), 1e-6)
        return torch.sigmoid(logits) * self._support_mask()

    def get_masked_A(self):
        # Backward-compatible name used by the training / intervention scripts.
        return self.get_edge_gate()

    def encode_latents(self, x, deterministic=False):
        if self.use_zc:
            h_c = self.enc_c(x)
            mu_c_val = self.mu_c(h_c)
            logvar_c_val = self.logvar_c(h_c)
            z_c = mu_c_val if deterministic else self.reparameterize(mu_c_val, logvar_c_val)
        else:
            mu_c_val = torch.zeros(
                x.shape[0],
                self.latent_dim_c,
                device=x.device,
                dtype=x.dtype,
            )
            logvar_c_val = torch.zeros_like(mu_c_val)
            z_c = torch.zeros_like(mu_c_val)

        if self.use_zu:
            h_u = self.enc_u(x)
            mu_u_val = self.mu_u(h_u)
            logvar_u_val = self.logvar_u(h_u)
            z_u = mu_u_val if deterministic else self.reparameterize(mu_u_val, logvar_u_val)
        else:
            mu_u_val = torch.zeros(
                x.shape[0],
                self.d,
                device=x.device,
                dtype=x.dtype,
            )
            logvar_u_val = torch.zeros_like(mu_u_val)
            z_u = torch.zeros_like(mu_u_val)

        return z_c, z_u, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val

    def decode_with_latents(self, x_for_parents, z_c, z_u):
        edge_gate = self.get_edge_gate()
        z_c_for_decoder = z_c * self.zc_scale
        outputs = []

        for target_idx, head in enumerate(self.decoder_heads):
            parent_inputs = x_for_parents * edge_gate[:, target_idx].unsqueeze(0)
            decode_input = torch.cat([parent_inputs, z_c_for_decoder], dim=-1)
            target_hat = head(decode_input).squeeze(-1) + self.u_scale * z_u[:, target_idx]
            outputs.append(target_hat)

        return torch.stack(outputs, dim=-1), edge_gate

    def reconstruct(
        self,
        x,
        deterministic=False,
        x_encode=None,
        x_for_parents=None,
        latent_scale=1.0,
        return_latents=False,
    ):
        encoder_input = x if x_encode is None else x_encode
        parent_input = x if x_for_parents is None else x_for_parents
        z_c, z_u, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val = self.encode_latents(
            encoder_input, deterministic=deterministic
        )
        z_c_eff = z_c * latent_scale
        z_u_eff = z_u * latent_scale
        x_hat, edge_gate = self.decode_with_latents(parent_input, z_c_eff, z_u_eff)

        result = (x_hat, edge_gate, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val, z_u_eff)
        if return_latents:
            return result + (z_c_eff,)
        return result

    def forward(
        self,
        x,
        x_encode=None,
        x_for_parents=None,
        latent_scale=1.0,
        return_latents=False,
    ):
        return self.reconstruct(
            x,
            deterministic=False,
            x_encode=x_encode,
            x_for_parents=x_for_parents,
            latent_scale=latent_scale,
            return_latents=return_latents,
        )


def cigarettes_sw_compute_dag_penalty(A):
    A_sq = A * A
    try:
        expm_A = torch.linalg.matrix_exp(A_sq)
    except AttributeError:
        try:
            expm_A = torch.matrix_exp(A_sq)
        except AttributeError:
            I = torch.eye(A.shape[0], device=A.device)
            A4 = torch.matmul(A_sq, A_sq)
            expm_A = I + A_sq + (A4 / 2.0) + (torch.matmul(A4, A_sq) / 6.0)
    return torch.trace(expm_A) - A.shape[0]

import torch
import torch.nn as nn


class concrete_CausalDAG_CVAE(nn.Module):
    def __init__(
        self,
        num_vars: int,
        skeleton_mask: torch.Tensor,
        latent_dim_c=64,
        latent_dim_u=16,
        u_scale=0.2,
        edge_init_mean=0.0,
        edge_init_std=0.1,
        edge_temperature=1.0,
    ):
        super().__init__()
        self.d = num_vars
        self.latent_dim_c = latent_dim_c
        self.u_scale = u_scale
        self.edge_temperature = edge_temperature
        self.register_buffer("skeleton", skeleton_mask)

        # edge_logits represent structure scores; sigmoid(edge_logits) is the edge gate
        self.edge_logits = nn.Parameter(torch.empty(self.d, self.d))
        nn.init.normal_(self.edge_logits, mean=edge_init_mean, std=edge_init_std)

        self.enc_c = nn.Sequential(
            nn.Linear(self.d, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim_c),
        )
        self.mu_c = nn.Linear(latent_dim_c, latent_dim_c)
        self.logvar_c = nn.Linear(latent_dim_c, latent_dim_c)

        self.enc_u = nn.Sequential(
            nn.Linear(self.d, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim_u),
        )
        self.mu_u = nn.Linear(latent_dim_u, self.d)
        self.logvar_u = nn.Linear(latent_dim_u, self.d)

        self.decoder_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.d + latent_dim_c, 128),
                    nn.ReLU(),
                    nn.Linear(128, 1),
                )
                for _ in range(self.d)
            ]
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def _support_mask(self):
        mask = 1.0 - torch.eye(self.d, device=self.edge_logits.device)
        return self.skeleton * mask

    def get_edge_logits(self):
        return self.edge_logits

    def get_edge_gate(self, temperature=None):
        temp = self.edge_temperature if temperature is None else temperature
        logits = self.get_edge_logits() / max(float(temp), 1e-6)
        return torch.sigmoid(logits) * self._support_mask()

    def get_masked_A(self):
        # Backward-compatible name used by the training / intervention scripts.
        return self.get_edge_gate()

    def encode_latents(self, x, deterministic=False):
        h_c = self.enc_c(x)
        mu_c_val = self.mu_c(h_c)
        logvar_c_val = self.logvar_c(h_c)

        h_u = self.enc_u(x)
        mu_u_val = self.mu_u(h_u)
        logvar_u_val = self.logvar_u(h_u)

        if deterministic:
            z_c = mu_c_val
            z_u = mu_u_val
        else:
            z_c = self.reparameterize(mu_c_val, logvar_c_val)
            z_u = self.reparameterize(mu_u_val, logvar_u_val)

        return z_c, z_u, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val

    def decode_with_latents(self, x_for_parents, z_c, z_u):
        edge_gate = self.get_edge_gate()
        outputs = []

        for target_idx, head in enumerate(self.decoder_heads):
            parent_inputs = x_for_parents * edge_gate[:, target_idx].unsqueeze(0)
            decode_input = torch.cat([parent_inputs, z_c], dim=-1)
            target_hat = head(decode_input).squeeze(-1) + self.u_scale * z_u[:, target_idx]
            outputs.append(target_hat)

        return torch.stack(outputs, dim=-1), edge_gate

    def reconstruct(
        self,
        x,
        x_encode=None,
        x_for_parents=None,
        deterministic=False,
        latent_scale=1.0,
    ):
        if x_encode is None:
            x_encode = x
        if x_for_parents is None:
            x_for_parents = x

        z_c, z_u, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val = self.encode_latents(
            x_encode, deterministic=deterministic
        )
        z_c_eff = z_c * latent_scale
        z_u_eff = z_u * latent_scale
        x_hat, edge_gate = self.decode_with_latents(x_for_parents, z_c_eff, z_u_eff)

        return x_hat, edge_gate, mu_c_val, logvar_c_val, mu_u_val, logvar_u_val, z_u

    def forward(self, x, x_encode=None, x_for_parents=None, latent_scale=1.0):
        return self.reconstruct(
            x,
            x_encode=x_encode,
            x_for_parents=x_for_parents,
            deterministic=False,
            latent_scale=latent_scale,
        )


def concrete_compute_dag_penalty(A):
    A_sq = A * A
    try:
        expm_A = torch.linalg.matrix_exp(A_sq)
    except AttributeError:
        try:
            expm_A = torch.matrix_exp(A_sq)
        except AttributeError:
            I = torch.eye(A.shape[0], device=A.device)
            A4 = torch.matmul(A_sq, A_sq)
            expm_A = I + A_sq + (A4 / 2.0) + (torch.matmul(A4, A_sq) / 6.0)
    return torch.trace(expm_A) - A.shape[0]

MODEL_CLASSES = {
    "fmri": fmri_CausalDAG_CVAE,
    "dream4": dream4_CausalDAG_CVAE,
    "hela": hela_CausalDAG_CVAE,
    "irma": irma_CausalDAG_CVAE,
    "cigarettes_sw": cigarettes_sw_CausalDAG_CVAE,
    "concrete": concrete_CausalDAG_CVAE,
}
DAG_PENALTIES = {
    "fmri": fmri_compute_dag_penalty,
    "dream4": dream4_compute_dag_penalty,
    "hela": hela_compute_dag_penalty,
    "irma": irma_compute_dag_penalty,
    "cigarettes_sw": cigarettes_sw_compute_dag_penalty,
    "concrete": concrete_compute_dag_penalty,
}

def build_model(dataset: str, **kwargs):
    key = dataset.lower()
    try:
        return MODEL_CLASSES[key](**kwargs)
    except KeyError as exc:
        raise ValueError(f"Unknown causal-discovery dataset: {dataset}") from exc

def compute_dag_penalty(dataset: str, adjacency):
    key = dataset.lower()
    try:
        return DAG_PENALTIES[key](adjacency)
    except KeyError as exc:
        raise ValueError(f"Unknown causal-discovery dataset: {dataset}") from exc
