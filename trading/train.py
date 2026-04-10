"""
Training script for the PatchTST stock-price transformer.

Usage
-----
    python train.py                   # default config
    python train.py --epochs 100      # override any TrainConfig field

The best model (lowest val MSE) is saved to checkpoints/best_model.pt.
Training curves are saved to checkpoints/training_curves.png.
"""

import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts, ReduceLROnPlateau

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import get_config
from data import build_dataloaders
from model import build_model


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def get_device(preference: str) -> torch.device:
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(preference)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def mean_absolute_percentage_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    """MAPE – skip near-zero targets to avoid division explosion."""
    mask = target.abs() > 1e-6
    if mask.sum() == 0:
        return float("nan")
    return (((pred[mask] - target[mask]).abs() / target[mask].abs()).mean() * 100).item()


# ---------------------------------------------------------------------------
# Single epoch helpers
# ---------------------------------------------------------------------------

def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss = 0.0
    n_batches  = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)

            pred = model(x)
            loss = criterion(pred, y)

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.train.grad_clip)
                optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(cfg=None):
    if cfg is None:
        cfg = get_config()

    set_seed(cfg.train.seed)
    device = get_device(cfg.train.device)
    print(f"\n{'='*60}")
    print(f"  PatchTST Stock Price Transformer")
    print(f"  Device : {device}")
    print(f"  Tickers: {cfg.data.tickers}")
    print(f"{'='*60}\n")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    print("[1/4] Building data loaders …")
    train_loader, val_loader, test_loader, n_features, feat_names = \
        build_dataloaders(cfg)
    cfg.model.n_features = n_features

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    print("\n[2/4] Building model …")
    model = build_model(cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")
    print(f"  seq_len={cfg.data.seq_len}  pred_len={cfg.data.pred_len}"
          f"  patch_len={cfg.model.patch_len}  stride={cfg.model.stride}")
    print(f"  d_model={cfg.model.d_model}  n_heads={cfg.model.n_heads}"
          f"  n_layers={cfg.model.n_layers}")

    # ------------------------------------------------------------------
    # Optimiser + scheduler
    # ------------------------------------------------------------------
    criterion = nn.MSELoss()
    # Higher weight decay for the large prediction head
    head_params  = set(id(p) for p in model.head.parameters())
    other_params = [p for p in model.parameters() if id(p) not in head_params]
    head_param_list = list(model.head.parameters())
    optimizer = AdamW(
        [
            {"params": other_params,    "weight_decay": cfg.train.weight_decay},
            {"params": head_param_list, "weight_decay": cfg.train.weight_decay * 10},
        ],
        lr=cfg.train.lr,
        betas=(0.9, 0.95),
    )

    if cfg.train.lr_scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=cfg.train.epochs, eta_min=1e-6)
    elif cfg.train.lr_scheduler == "warm_restarts":
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    elif cfg.train.lr_scheduler == "plateau":
        scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)
    else:
        scheduler = None

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    print(f"\n[3/4] Training for up to {cfg.train.epochs} epochs …")
    os.makedirs(os.path.dirname(cfg.train.save_path), exist_ok=True)

    best_val_loss  = float("inf")
    patience_count = 0
    history        = {"train": [], "val": []}
    t0             = time.time()

    for epoch in range(1, cfg.train.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss   = run_epoch(model, val_loader,   criterion, optimizer, device, train=False)

        history["train"].append(train_loss)
        history["val"].append(val_loss)

        # Scheduler step
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_loss)
        elif scheduler is not None:
            scheduler.step()

        # Checkpoint
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "opt_state":   optimizer.state_dict(),
                "val_loss":    val_loss,
                "cfg_data":    cfg.data,
                "cfg_model":   cfg.model,
                "feat_names":  feat_names,
            }, cfg.train.save_path)
        else:
            patience_count += 1

        if epoch % cfg.train.log_every == 0 or epoch == 1:
            elapsed = time.time() - t0
            lr_now  = optimizer.param_groups[0]["lr"]
            print(f"  Epoch {epoch:4d}/{cfg.train.epochs}"
                  f"  train_mse={train_loss:.6f}"
                  f"  val_mse={val_loss:.6f}"
                  f"  best={best_val_loss:.6f}"
                  f"  lr={lr_now:.2e}"
                  f"  t={elapsed:.0f}s")

        if patience_count >= cfg.train.patience:
            print(f"\n  Early stopping at epoch {epoch} (patience={cfg.train.patience})")
            break

    # ------------------------------------------------------------------
    # Test evaluation
    # ------------------------------------------------------------------
    print("\n[4/4] Evaluating on test set with best checkpoint …")
    ckpt = torch.load(cfg.train.save_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    test_loss = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
    print(f"  Test MSE  : {test_loss:.6f}")
    print(f"  Test RMSE : {test_loss**0.5:.6f}")
    print(f"  Best epoch: {ckpt['epoch']}")

    # ------------------------------------------------------------------
    # Save training curves
    # ------------------------------------------------------------------
    curve_path = os.path.join(os.path.dirname(cfg.train.save_path), "training_curves.png")
    epochs_run  = range(1, len(history["train"]) + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(epochs_run, history["train"], label="Train MSE", linewidth=1.5)
    ax.plot(epochs_run, history["val"],   label="Val MSE",   linewidth=1.5)
    ax.axvline(ckpt["epoch"], color="red", linestyle="--", alpha=0.6, label=f"Best epoch ({ckpt['epoch']})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss (normalised)")
    ax.set_title("PatchTST Training Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(curve_path, dpi=150)
    plt.close(fig)
    print(f"\n  Training curves saved → {curve_path}")
    print(f"  Best model saved     → {cfg.train.save_path}")
    print(f"\nDone in {time.time()-t0:.1f}s")

    return model, history


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train PatchTST stock transformer")
    parser.add_argument("--tickers",   nargs="+", default=None)
    parser.add_argument("--epochs",    type=int,   default=None)
    parser.add_argument("--batch-size",type=int,   default=None)
    parser.add_argument("--lr",        type=float, default=None)
    parser.add_argument("--seq-len",   type=int,   default=None)
    parser.add_argument("--pred-len",  type=int,   default=None)
    parser.add_argument("--d-model",   type=int,   default=None)
    parser.add_argument("--n-layers",  type=int,   default=None)
    parser.add_argument("--patience",  type=int,   default=None)
    parser.add_argument("--device",    type=str,   default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg  = get_config()

    # Apply CLI overrides
    if args.tickers:    cfg.data.tickers          = args.tickers
    if args.epochs:     cfg.train.epochs          = args.epochs
    if args.batch_size: cfg.train.batch_size      = args.batch_size
    if args.lr:         cfg.train.lr              = args.lr
    if args.seq_len:    cfg.data.seq_len          = args.seq_len
    if args.pred_len:   cfg.data.pred_len         = args.pred_len
    if args.d_model:    cfg.model.d_model         = args.d_model
    if args.n_layers:   cfg.model.n_layers        = args.n_layers
    if args.patience:   cfg.train.patience        = args.patience
    if args.device:     cfg.train.device          = args.device

    # Environment variable overrides (used by benchmark.mjs for per-run isolation)
    import os as _os
    if _os.environ.get("SAVE_PATH"):    cfg.train.save_path   = _os.environ["SAVE_PATH"]
    if _os.environ.get("PATCH_LEN"):    cfg.model.patch_len   = int(_os.environ["PATCH_LEN"])
    if _os.environ.get("PATCH_STRIDE"): cfg.model.stride      = int(_os.environ["PATCH_STRIDE"])

    train(cfg)
