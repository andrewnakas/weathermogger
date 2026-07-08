"""WeatherMogger SEVIR nowcaster.

Combines the two currently-winning SEVIR paradigms (see plans/sevir.md):

1. ``Backbone`` — a compact SimVP-style deterministic predictor (spatial
   encoder shared across frames, temporal mixer over stacked frame
   channels, decoder) that captures smooth advective evolution.
2. ``FlowResidualHead`` — conditional flow matching over the residual
   ``r = y - backbone(x)``: learns a velocity field v(z_t, t | cond) with
   z_t = (1-t) z0 + t r, z0 ~ N(0, I), trained with the standard CFM
   objective ||v - (r - z0)||^2. Sampling integrates the ODE with a few
   Euler steps, giving cheap ensembles for CRPS/probabilistic metrics.

All tensors are [B, T, H, W] with values scaled to [0, 1] (VIL uint8 / 255).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from benchmarks.sevir.dataset import INPUT_FRAMES, OUTPUT_FRAMES


def _conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.GroupNorm(min(8, cout), cout),
        nn.SiLU(),
    )


class _Down(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=2, padding=1),
            nn.GroupNorm(min(8, cout), cout),
            nn.SiLU(),
            _conv_block(cout, cout),
        )

    def forward(self, x):
        return self.block(x)


class _Up(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 4, stride=2, padding=1)
        self.block = _conv_block(2 * cout, cout)

    def forward(self, x, skip):
        x = self.up(x)
        return self.block(torch.cat([x, skip], dim=1))


class Backbone(nn.Module):
    """SimVP-style deterministic nowcaster: frames as channels, U-shaped
    spatial encoder/decoder with a channel-temporal mixer at the bottom."""

    def __init__(self, base: int = 32, t_in: int = INPUT_FRAMES,
                 t_out: int = OUTPUT_FRAMES):
        super().__init__()
        self.t_out = t_out
        self.stem = _conv_block(t_in, base)
        self.d1 = _Down(base, base * 2)
        self.d2 = _Down(base * 2, base * 4)
        self.mixer = nn.Sequential(
            _conv_block(base * 4, base * 4),
            _conv_block(base * 4, base * 4),
            _conv_block(base * 4, base * 4),
        )
        self.u2 = _Up(base * 4, base * 2)
        self.u1 = _Up(base * 2, base)
        self.head = nn.Conv2d(base, t_out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.d1(s0)
        s2 = self.d2(s1)
        z = self.mixer(s2)
        z = self.u2(z, s1)
        z = self.u1(z, s0)
        # Residual persistence anchor: predict deltas from the last frame.
        last = x[:, -1:].expand(-1, self.t_out, -1, -1)
        return last + self.head(z)


class FlowResidualHead(nn.Module):
    """Conditional flow-matching velocity net over the 12-frame residual.

    cond = concat(input frames, backbone prediction); z_t enters as
    12 channels; t enters via a Fourier time embedding added at the stem.
    """

    def __init__(self, base: int = 32, t_in: int = INPUT_FRAMES,
                 t_out: int = OUTPUT_FRAMES, t_emb: int = 32):
        super().__init__()
        self.t_out = t_out
        half = t_emb // 2
        self.register_buffer(
            "freqs", 2 ** torch.arange(half).float() * torch.pi)
        self.t_proj = nn.Linear(t_emb, base)
        self.stem = _conv_block(t_in + 2 * t_out, base)
        self.d1 = _Down(base, base * 2)
        self.d2 = _Down(base * 2, base * 4)
        self.mid = _conv_block(base * 4, base * 4)
        self.u2 = _Up(base * 4, base * 2)
        self.u1 = _Up(base * 2, base)
        self.head = nn.Conv2d(base, t_out, 1)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor,
                cond: torch.Tensor) -> torch.Tensor:
        ang = t[:, None] * self.freqs[None, :]
        temb = self.t_proj(torch.cat([ang.sin(), ang.cos()], dim=1))
        h = self.stem(torch.cat([cond, z_t], dim=1))
        h = h + temb[:, :, None, None]
        s0 = h
        s1 = self.d1(s0)
        h = self.mid(self.d2(s1))
        h = self.u2(h, s1)
        h = self.u1(h, s0)
        return self.head(h)


class MoggerNowcaster(nn.Module):
    """Backbone + flow residual head with CFM training and ODE sampling."""

    def __init__(self, base: int = 32, residual_scale: float = 0.25):
        super().__init__()
        self.backbone = Backbone(base=base)
        self.flow = FlowResidualHead(base=base)
        # residuals are small relative to [0,1] fields; scale for a
        # well-conditioned flow target
        self.residual_scale = residual_scale

    # --- training objectives -------------------------------------------
    def backbone_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pred = self.backbone(x)
        weight = 1.0 + 4.0 * y  # emphasize high-VIL pixels (extreme CSI)
        return (weight * (pred - y) ** 2).mean()

    def flow_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            mu = self.backbone(x)
        r = (y - mu) / self.residual_scale
        z0 = torch.randn_like(r)
        t = torch.rand(r.shape[0], device=r.device)
        tb = t[:, None, None, None]
        z_t = (1 - tb) * z0 + tb * r
        v = self.flow(z_t, t, torch.cat([x, mu], dim=1))
        return ((v - (r - z0)) ** 2).mean()

    # --- inference -------------------------------------------------------
    @torch.no_grad()
    def sample(self, x: torch.Tensor, n_members: int = 8,
               n_steps: int = 8) -> torch.Tensor:
        """Returns ensemble [M, B, T_out, H, W], clipped to [0, 1]."""
        mu = self.backbone(x)
        cond = torch.cat([x, mu], dim=1)
        members = []
        for _ in range(n_members):
            z = torch.randn_like(mu)
            dt = 1.0 / n_steps
            for k in range(n_steps):
                t = torch.full((x.shape[0],), k * dt, device=x.device)
                z = z + dt * self.flow(z, t, cond)
            members.append((mu + self.residual_scale * z).clamp(0, 1))
        return torch.stack(members)

    @torch.no_grad()
    def forecast(self, x: torch.Tensor, n_members: int = 8,
                 n_steps: int = 8) -> torch.Tensor:
        """Ensemble-mean forecast [B, T_out, H, W] in [0, 1]."""
        if n_members == 0:  # deterministic backbone only
            return self.backbone(x).clamp(0, 1)
        return self.sample(x, n_members, n_steps).mean(dim=0)
