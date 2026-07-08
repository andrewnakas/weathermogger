"""WeatherMogger ChaosBench S2S model (see plans/chaosbench.md).

Strategy: prediction = climatology + learned anomaly, generated as an
ensemble whose members carry climatology-consistent small-scale power so
SpecDiv stays near climatology's (near-optimal) value while the conditioned
anomaly mean buys RMSE skill at 15–30 day leads.

Components:
- ``AnomalyNet``: compact CNN mapping (normalized atmospheric anomalies +
  slow-driver channels: ocean/ice/land) -> window-mean anomaly of the
  target channels at a given lead window. This is a low-dimensional-signal
  problem: the net is deliberately small.
- ``SpectralNoiseEnsembler``: turns a mean anomaly forecast into an M-member
  ensemble by adding noise whose isotropic power spectrum matches a
  reference field bank (e.g. historical same-season anomalies), scaled by
  the residual std. Keeps member spectra realistic by construction.

Grid: ChaosBench 1.5-degree, 121 x 240.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class AnomalyNet(nn.Module):
    """[B, C_in, 121, 240] anomalies+drivers -> [B, C_out, 121, 240]
    window-mean anomaly at the requested lead window.

    Lead window is one-hot embedded and injected as bias so a single net
    serves weeks 3-4 and 5-6.
    """

    def __init__(self, c_in: int, c_out: int, width: int = 64,
                 n_lead_windows: int = 2, depth: int = 4):
        super().__init__()
        self.lead_emb = nn.Embedding(n_lead_windows, width)
        self.stem = nn.Sequential(
            nn.Conv2d(c_in, width, 5, padding=2), nn.SiLU())
        blocks = []
        for _ in range(depth):
            blocks.append(nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1, padding_mode="circular"),
                nn.GroupNorm(8, width),
                nn.SiLU(),
            ))
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Conv2d(width, c_out, 1)
        # start at climatology (zero anomaly): the model must EARN skill
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, lead_window: torch.Tensor):
        h = self.stem(x) + self.lead_emb(lead_window)[:, :, None, None]
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)


class SpectralNoiseEnsembler:
    """Adds spectrum-matched noise to a mean anomaly forecast.

    ``reference_bank`` [N, H, W]: historical anomaly fields whose average
    isotropic spectrum defines the noise coloring (per channel, build one
    ensembler per channel). ``sigma`` scales members' spread.
    """

    def __init__(self, reference_bank: np.ndarray, sigma: float = 1.0,
                 seed: int = 0):
        power = np.mean(np.abs(np.fft.fft2(reference_bank)) ** 2, axis=0)
        self.amplitude = np.sqrt(power)
        self.amplitude /= np.sqrt(np.mean(self.amplitude ** 2))
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)
        self.shape = reference_bank.shape[-2:]

    def _colored_noise(self) -> np.ndarray:
        white = self.rng.normal(size=self.shape)
        colored = np.fft.ifft2(np.fft.fft2(white) * self.amplitude).real
        return colored / colored.std()

    def ensemble(self, mean_forecast: np.ndarray,
                 n_members: int = 16) -> np.ndarray:
        """[H, W] mean anomaly -> [M, H, W] members."""
        return np.stack([
            mean_forecast + self.sigma * self._colored_noise()
            for _ in range(n_members)
        ])
