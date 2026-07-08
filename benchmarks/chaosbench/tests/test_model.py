"""ChaosBench model sanity tests (synthetic data, CPU).

The load-bearing checks encode the battle-plan invariants:
1. AnomalyNet initializes AT climatology (zero anomaly output).
2. SpectralNoiseEnsembler members' SpecDiv vs a reference field stays
   near the white-noise-free ideal — i.e., coloring works and members are
   not blurred (spec_div far below what uncolored noise would give).
"""

import numpy as np
import pytest

from common.metrics import spec_div

SHAPE = (121, 240)


def _correlated_bank(n=8, seed=4):
    """Smooth-ish random fields with red spectra (like real anomalies)."""
    rng = np.random.default_rng(seed)
    fields = []
    kx = np.fft.fftfreq(SHAPE[0])[:, None]
    ky = np.fft.fftfreq(SHAPE[1])[None, :]
    k = np.sqrt(kx ** 2 + ky ** 2)
    filt = 1.0 / (1e-3 + k)
    for _ in range(n):
        white = rng.normal(size=SHAPE)
        f = np.fft.ifft2(np.fft.fft2(white) * filt).real
        fields.append(f / f.std())
    return np.stack(fields)


def test_anomaly_net_starts_at_climatology():
    torch = pytest.importorskip("torch")
    from benchmarks.chaosbench.model import AnomalyNet
    net = AnomalyNet(c_in=6, c_out=3, width=16, depth=2)
    x = torch.randn(2, 6, *SHAPE)
    lead = torch.tensor([0, 1])
    out = net(x, lead)
    assert out.shape == (2, 3, *SHAPE)
    assert torch.allclose(out, torch.zeros_like(out))


def test_spectral_ensembler_repairs_blur_penalty():
    """The battle-plan invariant, measured: SpecDiv punishes the steepened
    high-k spectrum of a blurred (model-like) forecast ~10x above the
    same-process sampling floor, and injecting spectrum-matched noise
    around that blurred mean brings members back DOWN to the floor.

    (Note SpecDiv is scale-invariant within its top-10%-wavenumber band —
    it scores spectral SHAPE, and single-realization bin noise sets a
    floor ~0.05 on this synthetic bank.)
    """
    from benchmarks.chaosbench.model import SpectralNoiseEnsembler

    bank = _correlated_bank(n=10)
    truth = bank[0]

    kx = np.fft.fftfreq(SHAPE[0])[:, None] * SHAPE[0]
    ky = np.fft.fftfreq(SHAPE[1])[None, :] * SHAPE[1]
    k = np.sqrt(kx ** 2 + ky ** 2)
    gauss = np.exp(-(k / (0.3 * k.max())) ** 2)
    blurred_mean = np.fft.ifft2(np.fft.fft2(truth) * gauss).real

    floor = np.mean([spec_div(bank[i], truth) for i in range(1, 10)])
    div_blurred = spec_div(blurred_mean, truth)

    ens = SpectralNoiseEnsembler(bank[1:], sigma=0.5, seed=9)
    members = ens.ensemble(blurred_mean, n_members=6)
    assert members.shape == (6, *SHAPE)
    div_members = np.mean([spec_div(m, truth) for m in members])

    assert div_blurred > 5 * floor        # blur is heavily punished
    assert div_members < 2 * floor        # noise injection repairs it


def test_ensemble_spread_scales_with_sigma():
    from benchmarks.chaosbench.model import SpectralNoiseEnsembler
    bank = _correlated_bank()
    mean = np.zeros(SHAPE)
    lo = SpectralNoiseEnsembler(bank, sigma=0.5, seed=1).ensemble(mean, 6)
    hi = SpectralNoiseEnsembler(bank, sigma=2.0, seed=1).ensemble(mean, 6)
    assert hi.std() == pytest.approx(4 * lo.std(), rel=0.05)
