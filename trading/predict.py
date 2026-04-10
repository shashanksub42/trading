"""
Inference & visualisation for the trained PatchTST stock transformer.

Usage
-----
    # Predict the next N days for AAPL using the latest window:
    python predict.py --ticker AAPL

    # Evaluate rolling one-shot predictions on the test window:
    python predict.py --ticker AAPL --mode backtest

    # Specify a custom checkpoint:
    python predict.py --ticker AAPL --ckpt checkpoints/best_model.pt
"""

import argparse
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from config import get_config
from data import get_raw_ticker_data, _download
from model import PatchTST


# ---------------------------------------------------------------------------
# Load checkpoint
# ---------------------------------------------------------------------------

def load_model(ckpt_path: str, device: torch.device):
    """Load a PatchTST model from a saved checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mc   = ckpt["cfg_model"]
    dc   = ckpt["cfg_data"]

    model = PatchTST(
        n_features = mc.n_features,
        seq_len    = dc.seq_len,
        pred_len   = dc.pred_len,
        patch_len  = mc.patch_len,
        stride     = mc.stride,
        d_model    = mc.d_model,
        n_heads    = mc.n_heads,
        n_layers   = mc.n_layers,
        d_ff       = mc.d_ff,
        dropout    = 0.0,    # disable dropout at inference
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, dc, mc, ckpt.get("feat_names", [])


# ---------------------------------------------------------------------------
# Core prediction
# ---------------------------------------------------------------------------

def predict_window(model: PatchTST, window: np.ndarray,
                   device: torch.device) -> np.ndarray:
    """
    Run one inference step.

    Parameters
    ----------
    window : (seq_len, n_features) – already normalised
    Returns
    -------
    pred : (pred_len,) – in normalised space
    """
    x = torch.from_numpy(window).unsqueeze(0).to(device)   # (1, L, F)
    with torch.no_grad():
        pred = model(x).squeeze(0).cpu().numpy()            # (pred_len,)
    return pred


def denorm(arr: np.ndarray, mean: float, std: float) -> np.ndarray:
    return arr * std + mean


# ---------------------------------------------------------------------------
# Mode: forecast – predict the next N days from the latest window
# ---------------------------------------------------------------------------

def forecast(ticker: str, ckpt_path: str, cfg, device: torch.device,
             out_dir: str = "predictions"):
    model, dc, mc, feat_names = load_model(ckpt_path, device)
    data, _ = get_raw_ticker_data(ticker, cfg)

    seq_len  = dc.seq_len
    pred_len = dc.pred_len

    if len(data) < seq_len:
        raise ValueError(f"Not enough data for {ticker} (need ≥{seq_len} rows, got {len(data)})")

    # Use the most recent window
    window_raw = data[-seq_len:]                    # (seq_len, F)
    close_mean = window_raw[:, 0].mean()
    close_std  = window_raw[:, 0].std() + 1e-8

    mean = window_raw.mean(axis=0)
    std  = window_raw.std(axis=0) + 1e-8
    window_norm = (window_raw - mean) / std

    pred_norm   = predict_window(model, window_norm, device)
    pred_prices = denorm(pred_norm, mean[0], std[0])

    # Date index for forecast
    df_raw   = _download(ticker, cfg.data)
    last_date = df_raw.index[-1]
    pred_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1),
                                periods=pred_len)

    print(f"\nForecast for {ticker} — next {pred_len} trading days")
    print(f"Last known close : ${df_raw['close'].iloc[-1]:.2f}  ({last_date.date()})")
    print("-" * 45)
    for d, p in zip(pred_dates, pred_prices):
        print(f"  {d.date()}  →  ${p:.2f}")

    # ---- Plot ---------------------------------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    history_close = df_raw["close"].values[-60:]
    history_dates = df_raw.index[-60:]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(history_dates, history_close, color="steelblue",
            linewidth=1.8, label="Historical close")
    ax.plot(pred_dates, pred_prices, color="darkorange", linewidth=2,
            marker="o", markersize=4, label=f"Forecast (+{pred_len}d)")
    ax.axvline(last_date, color="gray", linestyle="--", alpha=0.6)

    ax.set_title(f"{ticker} — PatchTST Forecast", fontsize=14)
    ax.set_ylabel("Price (USD)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    fig.autofmt_xdate()
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    out_path = os.path.join(out_dir, f"{ticker}_forecast.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nPlot saved → {out_path}")


# ---------------------------------------------------------------------------
# Mode: backtest – rolling predictions over the test set
# ---------------------------------------------------------------------------

def backtest(ticker: str, ckpt_path: str, cfg, device: torch.device,
             out_dir: str = "predictions"):
    model, dc, mc, feat_names = load_model(ckpt_path, device)
    data, _ = get_raw_ticker_data(ticker, cfg)

    seq_len   = dc.seq_len
    pred_len  = dc.pred_len

    # Use the last 15% of data (mirrors the test split in data.py)
    n         = len(data)
    n_train   = int(n * dc.train_frac)
    n_val     = int(n * dc.val_frac)
    test_data = data[n_train + n_val:]

    df_raw    = _download(ticker, cfg.data)
    test_dates = df_raw.index[n_train + n_val:]

    gts, preds, dates = [], [], []
    stride = max(1, pred_len)   # non-overlapping windows

    for start in range(0, len(test_data) - seq_len - pred_len + 1, stride):
        window_raw = test_data[start : start + seq_len]
        target_raw = test_data[start + seq_len : start + seq_len + pred_len, 0]

        mean = window_raw.mean(axis=0)
        std  = window_raw.std(axis=0) + 1e-8
        window_norm = (window_raw - mean) / std

        pred_norm   = predict_window(model, window_norm, device)
        pred_prices = denorm(pred_norm, mean[0], std[0])
        gt_prices   = target_raw          # already in price space

        gts.append(gt_prices)
        preds.append(pred_prices)
        dates.append(test_dates[start + seq_len])

    gts   = np.concatenate(gts)
    preds = np.concatenate(preds)

    mae  = np.mean(np.abs(preds - gts))
    rmse = np.sqrt(np.mean((preds - gts) ** 2))
    mask = np.abs(gts) > 1e-6
    mape = np.mean(np.abs((preds[mask] - gts[mask]) / gts[mask])) * 100

    print(f"\nBacktest results for {ticker}  (test set, {len(dates)} windows)")
    print(f"  MAE  : {mae:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAPE : {mape:.2f}%")

    # ---- Plot ---------------------------------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 5))

    all_dates = []
    for d in dates:
        for i in range(pred_len):
            all_dates.append(d + pd.Timedelta(days=i))

    ax.plot(all_dates, gts,   color="steelblue",  linewidth=1.2, label="Actual",    alpha=0.85)
    ax.plot(all_dates, preds, color="darkorange",  linewidth=1.2, label="Predicted", alpha=0.85)

    ax.set_title(f"{ticker} — Backtest (MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.1f}%)",
                 fontsize=13)
    ax.set_ylabel("Price (USD)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    fig.autofmt_xdate()
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    out_path = os.path.join(out_dir, f"{ticker}_backtest.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="PatchTST inference")
    parser.add_argument("--ticker", type=str,  default="AAPL")
    parser.add_argument("--mode",   type=str,  default="forecast",
                        choices=["forecast", "backtest"])
    parser.add_argument("--ckpt",   type=str,  default="checkpoints/best_model.pt")
    parser.add_argument("--device", type=str,  default="auto")
    parser.add_argument("--out-dir",type=str,  default="predictions")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg  = get_config()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Device: {device}")

    if not os.path.exists(args.ckpt):
        print(f"[ERROR] Checkpoint not found: {args.ckpt}")
        print("  → Run `python train.py` first to train and save a model.")
        raise SystemExit(1)

    if args.mode == "forecast":
        forecast(args.ticker, args.ckpt, cfg, device, args.out_dir)
    else:
        backtest(args.ticker, args.ckpt, cfg, device, args.out_dir)
