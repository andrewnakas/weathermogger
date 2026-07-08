"""Train the MoggerNowcaster on SEVIR VIL.

Two stages (run sequentially, resuming the same checkpoint):
    1. --stage backbone   deterministic predictor, weighted MSE
    2. --stage flow       flow-matching residual head (backbone frozen)

Real training (GPU box, full train split downloaded):
    python -m benchmarks.sevir.train --root data/sevir --split train \
        --stage backbone --steps 100000 --batch 8 --base 64 --device cuda
    python -m benchmarks.sevir.train --root data/sevir --split train \
        --stage flow --steps 200000 --batch 8 --base 64 --device cuda \
        --resume checkpoints/sevir_mogger.pt

CPU smoke run (plumbing check only — tiny model, downsampled crops; on the
local test-split slice this validates the loop, it is NOT a result):
    python -m benchmarks.sevir.train --root data/sevir --split test \
        --stage backbone --steps 60 --batch 4 --base 8 --downsample 4 --smoke

After training, evaluate with the validated harness:
    python -m benchmarks.sevir.train --root data/sevir --split test \
        --eval-only --resume checkpoints/sevir_mogger.pt [--members 8]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from benchmarks.sevir.dataset import SevirVilNowcast
from benchmarks.sevir.eval import ThresholdScores
from benchmarks.sevir.model import MoggerNowcaster
from common.metrics import SEVIR_THRESHOLDS


def _batches(dataset, indices, batch, downsample, rng, device):
    """Infinite sampler of [B, T, h, w] float tensors in [0, 1]."""
    while True:
        idx = rng.choice(indices, size=batch, replace=len(indices) < batch)
        xs, ys = [], []
        for i in idx:
            x, y = dataset[int(i)]
            if downsample > 1:
                x = x[:, ::downsample, ::downsample]
                y = y[:, ::downsample, ::downsample]
            xs.append(x)
            ys.append(y)
        x = torch.from_numpy(np.stack(xs)).float().div_(255.0).to(device)
        y = torch.from_numpy(np.stack(ys)).float().div_(255.0).to(device)
        yield x, y


def evaluate_model(model, dataset, indices, downsample, device,
                   members: int, thresholds=SEVIR_THRESHOLDS) -> dict:
    """Score the model with the Phase-1-validated pooled-count harness.
    Predictions are rescaled to VIL 0-255 before thresholding."""
    model.eval()
    scores = ThresholdScores(thresholds)
    for i in indices:
        x, y = dataset[int(i)]
        if downsample > 1:
            x = x[:, ::downsample, ::downsample]
            y = y[:, ::downsample, ::downsample]
        xt = torch.from_numpy(x[None]).float().div_(255.0).to(device)
        pred = model.forecast(xt, n_members=members)[0].cpu().numpy() * 255.0
        scores.update(pred, y.astype(np.float32))
    out = scores.summary()
    out["n_windows"] = len(indices)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/sevir"))
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--stage", default="backbone", choices=["backbone", "flow"])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--base", type=int, default=32, help="model width")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--downsample", type=int, default=1,
                    help="spatial stride subsampling (smoke runs)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--val-windows", type=int, default=32,
                    help="cap on validation windows scored")
    ap.add_argument("--members", type=int, default=0,
                    help="ensemble members at eval (0 = deterministic)")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--out", type=Path,
                    default=Path("checkpoints/sevir_mogger.pt"))
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="mark run as plumbing-only (allows test split)")
    args = ap.parse_args()

    if args.split == "test" and not (args.smoke or args.eval_only):
        raise SystemExit(
            "refusing to TRAIN on the test split without --smoke: "
            "results would be tainted")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)

    ds = SevirVilNowcast(args.root, split=args.split)
    if len(ds) == 0:
        raise SystemExit(f"no local windows for split={args.split}")
    perm = rng.permutation(len(ds))
    n_val = max(1, int(len(ds) * args.val_fraction))
    val_idx = perm[:n_val][: args.val_windows]
    train_idx = perm[n_val:]
    print(f"{args.split}: {len(train_idx)} train / {len(val_idx)} val windows"
          f" (downsample={args.downsample})")

    model = MoggerNowcaster(base=args.base).to(device)
    if args.resume and args.resume.exists():
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"])
        print(f"resumed {args.resume} (stage history: {state.get('stages')})")
    stages_done = state.get("stages", []) if args.resume and args.resume.exists() else []

    if not args.eval_only:
        params = list(model.backbone.parameters() if args.stage == "backbone"
                      else model.flow.parameters())
        opt = torch.optim.AdamW(params, lr=args.lr)
        loss_fn = (model.backbone_loss if args.stage == "backbone"
                   else model.flow_loss)
        model.train()
        t0, ema = time.time(), None
        gen = _batches(ds, train_idx, args.batch, args.downsample, rng, device)
        for step in range(1, args.steps + 1):
            x, y = next(gen)
            loss = loss_fn(x, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
            if step % max(1, args.steps // 10) == 0 or step == 1:
                print(f"step {step}/{args.steps}  loss {loss.item():.5f}  "
                      f"ema {ema:.5f}  ({time.time() - t0:.0f}s)")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(),
                    "stages": stages_done + [args.stage],
                    "base": args.base}, args.out)
        print(f"saved {args.out}")

    result = evaluate_model(model, ds, val_idx, args.downsample, device,
                            members=args.members)
    result["smoke"] = bool(args.smoke or args.downsample > 1)
    print("validation:", json.dumps(
        {"csi_m": result["csi_m"], "hss_m": result["hss_m"],
         "n_windows": result["n_windows"], "smoke": result["smoke"]},
        indent=None))
    for t in SEVIR_THRESHOLDS:
        print(f"  CSI@{t:<3d} {result['csi'][t]:.4f}")


if __name__ == "__main__":
    main()
