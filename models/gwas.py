import torch
import torch.nn as nn
from torch.utils.data import Dataset

class CausalDataset(Dataset):
    # 【修改点】加入了 Y_se，用于加权损失
    def __init__(self, X: torch.Tensor, Y: torch.Tensor, Y_se: torch.Tensor):
        self.X = X
        self.Y = Y
        self.Y_se = Y_se

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx], self.Y_se[idx]


def hsic_loss_calc(x, y):
    m = x.shape[0]
    x = x.view(m, -1)
    y = y.view(m, -1)

    def get_kernel_matrix(data):
        dist_sq = torch.cdist(data, data, p=2).pow(2)
        median_dist = torch.median(dist_sq).detach()
        sigma_sq = median_dist + 1e-5
        K = torch.exp(-dist_sq / (2 * sigma_sq))
        return K

    K = get_kernel_matrix(x)
    L = get_kernel_matrix(y)
    H = torch.eye(m, device=x.device) - (1.0 / m) * torch.ones((m, m), device=x.device)
    Kc = torch.mm(K, H)
    Lc = torch.mm(L, H)
    score = torch.trace(torch.mm(Kc, Lc)) / ((m - 1) ** 2)
    return score


class DualZ_CVAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim_c: int, latent_dim_u: int, dropout_p=0.3):
        super().__init__()
        self.input_dim = input_dim

        # 【修改点】提高 Dropout 防小样本过拟合
        def fc_block(in_f, out_f):
            return nn.Sequential(
                nn.Linear(in_f, out_f),
                nn.ReLU(),
                nn.Dropout(dropout_p)
            )

        self.enc_c_main = nn.Sequential(
            fc_block(input_dim + 1, 16),
            fc_block(16, 8)
        )
        self.enc_c_mu = nn.Linear(8, latent_dim_c)
        self.enc_c_logvar = nn.Linear(8, latent_dim_c)

        self.enc_u_main = nn.Sequential(
            fc_block(input_dim + 1, 16),
            fc_block(16, 8)
        )
        self.enc_u_mu = nn.Linear(8, latent_dim_u)
        self.enc_u_logvar = nn.Linear(8, latent_dim_u)

        # Decoder Y
        self.dec_y_layer1 = fc_block(latent_dim_c + latent_dim_u + input_dim, 16)
        self.dec_y_layer2 = nn.Sequential(nn.Linear(16, 8), nn.ReLU())
        self.dec_y_final = nn.Linear(8, 1)

        # Decoder X
        self.dec_x_main = nn.Sequential(
            fc_block(latent_dim_c, 16),
            nn.Linear(16, input_dim)
        )

    def encode_c(self, x, y):
        h = self.enc_c_main(torch.cat([x, y], dim=-1))
        #return self.enc_c_mu(h), self.enc_c_logvar(h)
        # 加上 clamp 防止 exp(logvar) 变成 infinity 导致 NaN
        return self.enc_c_mu(h), torch.clamp(self.enc_c_logvar(h), min=-20, max=10)

    def encode_u(self, x, y):
        h = self.enc_u_main(torch.cat([x, y], dim=-1))
        #return self.enc_u_mu(h), self.enc_u_logvar(h)
        return self.enc_u_mu(h), torch.clamp(self.enc_u_logvar(h), min=-20, max=10)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode_y(self, z_c, z_u, x):
        h1 = self.dec_y_layer1(torch.cat([z_c, z_u, x], dim=-1))
        h2 = self.dec_y_layer2(h1)
        return self.dec_y_final(h2)

    def decode_x_c(self, z_c):
        h = self.dec_x_main(z_c)
        return h

    def forward(self, x, y):
        mu_c, logvar_c = self.encode_c(x, y)
        mu_u, logvar_u = self.encode_u(x, y)
        z_c = self.reparameterize(mu_c, logvar_c)
        z_u = self.reparameterize(mu_u, logvar_u)

        if self.training:
            p_drop = 0.2
            mask_c = torch.bernoulli(torch.full((z_c.size(0), 1), 1 - p_drop, device=z_c.device))
            z_c_path = (z_c * mask_c) / (1 - p_drop)

            mask_u = torch.bernoulli(torch.full((z_u.size(0), 1), 1 - p_drop, device=z_u.device))
            z_u_path = (z_u * mask_u) / (1 - p_drop)
        else:
            z_c_path = z_c
            z_u_path = z_u

        y_hat = self.decode_y(z_c_path, z_u_path, x)
        x_hat_c = self.decode_x_c(z_c)

        return y_hat, x_hat_c, mu_c, logvar_c, mu_u, logvar_u, z_u
