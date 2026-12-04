"""Arquitectura compartida PyTorch Neuro-Fourier (CVAE Espectral + CNN + Inversor)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn

DEFAULT_NUM_POINTS = 128
MAX_HARMONIC = 28
INV_HARMONIC = 16
PARAM_HARMONIC_ORDER = 2  # x + sin/cos(1..2 * pi * x) => 5 dims suaves sin aliasing


def encode_fourier_features(x: torch.Tensor) -> torch.Tensor:
    """Codificación posicional sinusoidal suave para capturar periodicidad sin sobreajuste."""
    feats = [x]
    for m in range(1, PARAM_HARMONIC_ORDER + 1):
        ang = float(m) * math.pi * x
        feats.append(torch.sin(ang))
        feats.append(torch.cos(ang))
    return torch.cat(feats, dim=-1)


class ConditionalFourierGenerator(nn.Module):
    """
    Red generativa neuro-espectral condicional (CVAE + IFFT diferenciable + Upsample-CNN + Inversor):
    - Cabeza espectral: predice coeficientes armónicos complejos c_k (k ∈ [-28..28]) y sintetiza
      los 128 puntos (x, y) mediante una capa IFFT trigonométrica exacta en tensor real.
    - Cabeza visual CNN: genera imágenes 64×64 acopladas al trunk geométrico.
    - Cabeza inversa: estima parámetros matemáticos normalizados desde cualquier contorno.
    """

    def __init__(
        self,
        param_dim: int,
        num_points: int = DEFAULT_NUM_POINTS,
        latent_dim: int = 8,
        max_harmonic: int = MAX_HARMONIC,
    ) -> None:
        super().__init__()
        self.param_dim = param_dim
        self.num_points = num_points
        self.latent_dim = latent_dim
        self.max_harmonic = max_harmonic
        self.num_modes = 2 * max_harmonic + 1
        cond_dim = param_dim * (1 + 2 * PARAM_HARMONIC_ORDER)

        t = torch.linspace(0.0, 2.0 * math.pi, num_points + 1)[:-1]
        ks = torch.arange(-max_harmonic, max_harmonic + 1, dtype=torch.float32)
        angles = ks[:, None] * t[None, :]
        self.register_buffer("basis_cos", torch.cos(angles))
        self.register_buffer("basis_sin", torch.sin(angles))
        self.register_buffer("harm_scale", (1.0 / (1.0 + 0.04 * ks.abs())).unsqueeze(0))

        inv_ks = torch.arange(-INV_HARMONIC, INV_HARMONIC + 1, dtype=torch.float32)
        inv_ang = inv_ks[:, None] * t[None, :]
        self.register_buffer("inv_cos", torch.cos(inv_ang))
        self.register_buffer("inv_sin", torch.sin(inv_ang))
        inv_feat_dim = (INV_HARMONIC * 2) + 2 + 4 + INV_HARMONIC  # 54

        self.encoder = nn.Sequential(
            nn.Linear(num_points * 2 + cond_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(160, 64),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)

        dec_in_dim = cond_dim + latent_dim
        self.geom_trunk = nn.Sequential(
            nn.Linear(dec_in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.spectral_head = nn.Sequential(
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, self.num_modes * 2),
        )

        # Cabeza Visual acoplada -> mapa espacial 48x8x8 -> 64x64
        self.img_proj = nn.Sequential(
            nn.Linear(256 + cond_dim, 160),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(160, 48 * 8 * 8),
            nn.SiLU(),
        )
        self.img_decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 16x16
            nn.Conv2d(48, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 32x32
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 64x64
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 1, kernel_size=3, padding=1),
        )

        self.param_inverter = nn.Sequential(
            nn.Linear(inv_feat_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(160, 96),
            nn.SiLU(),
            nn.Linear(96, param_dim),
            nn.Tanh(),
        )

    def encode(self, y_pts: torch.Tensor, cond_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat_pts = y_pts.reshape(y_pts.shape[0], -1)
        h = self.encoder(torch.cat([flat_pts, cond_feat], dim=-1))
        return self.fc_mu(h), torch.clamp(self.fc_logvar(h), -8.0, 4.0)

    def dft_coeffs(self, pts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = pts[:, :, 0]
        y = pts[:, :, 1]
        n = float(self.num_points)
        c_re = (torch.matmul(x, self.basis_cos.t()) + torch.matmul(y, self.basis_sin.t())) / n
        c_im = (torch.matmul(y, self.basis_cos.t()) - torch.matmul(x, self.basis_sin.t())) / n
        return c_re, c_im

    def idft_points(self, c_re: torch.Tensor, c_im: torch.Tensor) -> torch.Tensor:
        px = torch.matmul(c_re, self.basis_cos) - torch.matmul(c_im, self.basis_sin)
        py = torch.matmul(c_re, self.basis_sin) + torch.matmul(c_im, self.basis_cos)
        return torch.stack([px, py], dim=-1)

    def decode(
        self,
        cond_feat: torch.Tensor,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        inp = torch.cat([cond_feat, z], dim=-1)
        h_geom = self.geom_trunk(inp)

        spec = self.spectral_head(h_geom).view(-1, self.num_modes, 2)
        c_re = spec[:, :, 0] * self.harm_scale
        c_im = spec[:, :, 1] * self.harm_scale
        pts = self.idft_points(c_re, c_im)

        feat_map = self.img_proj(torch.cat([h_geom, cond_feat], dim=-1)).view(-1, 48, 8, 8)
        img_logits = self.img_decoder(feat_map).squeeze(1)
        return pts, img_logits, c_re, c_im

    def extract_contour_features(self, pts: torch.Tensor) -> torch.Tensor:
        x = pts[:, :, 0]
        y = pts[:, :, 1]
        n = float(self.num_points)
        c_re = (torch.matmul(x, self.inv_cos.t()) + torch.matmul(y, self.inv_sin.t())) / n
        c_im = (torch.matmul(y, self.inv_cos.t()) - torch.matmul(x, self.inv_sin.t())) / n

        center = INV_HARMONIC
        re_neg, im_neg = c_re[:, :center], c_im[:, :center]
        re_pos, im_pos = c_re[:, center + 1 :], c_im[:, center + 1 :]
        amp_neg = torch.sqrt(re_neg**2 + im_neg**2 + 1e-8)
        amp_pos = torch.sqrt(re_pos**2 + im_pos**2 + 1e-8)
        amp_sum = amp_pos + torch.flip(amp_neg, dims=[1])

        var_x = (x**2).mean(dim=1, keepdim=True)
        var_y = (y**2).mean(dim=1, keepdim=True)
        total_var = var_x + var_y + 1e-6
        rms = torch.sqrt(total_var)

        amp_neg = amp_neg / rms
        amp_pos = amp_pos / rms
        amp_sum = amp_sum / rms

        re_p1, im_p1 = re_pos[:, 0:1], im_pos[:, 0:1]
        re_m1, im_m1 = re_neg[:, -1:], im_neg[:, -1:]
        cross_re = ((re_p1 * re_m1 - im_p1 * im_m1) / total_var) * 4.0
        cross_im = ((re_p1 * im_m1 + im_p1 * re_m1) / total_var) * 4.0

        cov_xy = (x * y).mean(dim=1, keepdim=True) / total_var
        rel_vx = var_x / total_var
        rel_vy = var_y / total_var
        log_aspect = torch.log((torch.sqrt(var_x) + 1e-3) / (torch.sqrt(var_y) + 1e-3))

        return torch.cat([amp_neg, amp_pos, amp_sum, cross_re, cross_im, rel_vx, rel_vy, cov_xy, log_aspect], dim=-1)

    def invert_params(self, pts: torch.Tensor) -> torch.Tensor:
        feats = self.extract_contour_features(pts)
        return self.param_inverter(feats)

    def forward(
        self,
        x_params: torch.Tensor,
        y_pts: torch.Tensor | None = None,
        latent_z: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        cond_feat = encode_fourier_features(x_params)
        if y_pts is not None:
            mu, logvar = self.encode(y_pts, cond_feat)
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            mu = torch.zeros((x_params.shape[0], self.latent_dim), device=x_params.device)
            logvar = torch.zeros_like(mu)
            z = latent_z if latent_z is not None else mu

        pred_pts, img_logits, c_re, c_im = self.decode(cond_feat, z)
        return {
            "pred_pts": pred_pts,
            "img_logits": img_logits,
            "c_re": c_re,
            "c_im": c_im,
            "mu": mu,
            "logvar": logvar,
        }
