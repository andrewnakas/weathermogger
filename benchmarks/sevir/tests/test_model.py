"""MoggerNowcaster shape/gradient/sanity tests (tiny configs, CPU)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from benchmarks.sevir.dataset import INPUT_FRAMES, OUTPUT_FRAMES
from benchmarks.sevir.model import MoggerNowcaster

B, H, W = 2, 32, 32


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return MoggerNowcaster(base=8)


def _xy():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(B, INPUT_FRAMES, H, W, generator=g)
    y = torch.rand(B, OUTPUT_FRAMES, H, W, generator=g)
    return x, y


def test_backbone_shapes(model):
    x, _ = _xy()
    out = model.backbone(x)
    assert out.shape == (B, OUTPUT_FRAMES, H, W)


def test_losses_finite_and_backprop(model):
    x, y = _xy()
    for loss_fn in (model.backbone_loss, model.flow_loss):
        loss = loss_fn(x, y)
        assert torch.isfinite(loss)
        loss.backward()


def test_flow_loss_leaves_backbone_grad_free(model):
    x, y = _xy()
    model.zero_grad(set_to_none=True)
    model.flow_loss(x, y).backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert any(p.grad is not None for p in model.flow.parameters())


def test_sample_and_forecast_shapes_and_range(model):
    x, _ = _xy()
    ens = model.sample(x, n_members=3, n_steps=2)
    assert ens.shape == (3, B, OUTPUT_FRAMES, H, W)
    assert float(ens.min()) >= 0.0 and float(ens.max()) <= 1.0
    det = model.forecast(x, n_members=0)
    assert det.shape == (B, OUTPUT_FRAMES, H, W)


def test_backbone_training_reduces_loss():
    """A few dozen steps on a fixed batch must reduce the loss —
    catches wiring bugs (dead grads, wrong residual anchor)."""
    torch.manual_seed(0)
    model = MoggerNowcaster(base=8)
    x, y = _xy()
    opt = torch.optim.AdamW(model.backbone.parameters(), lr=1e-3)
    first = model.backbone_loss(x, y).item()
    for _ in range(40):
        loss = model.backbone_loss(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert model.backbone_loss(x, y).item() < 0.5 * first


def test_persistence_anchor_at_init():
    """With a zero head, the backbone must reduce to persistence."""
    torch.manual_seed(0)
    model = MoggerNowcaster(base=8)
    torch.nn.init.zeros_(model.backbone.head.weight)
    torch.nn.init.zeros_(model.backbone.head.bias)
    x, _ = _xy()
    out = model.backbone(x)
    expected = x[:, -1:].expand(-1, OUTPUT_FRAMES, -1, -1)
    assert torch.allclose(out, expected)
