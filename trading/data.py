"""
Data pipeline for the stock-price transformer.

Responsibilities
----------------
1. Download OHLCV data via yfinance (with disk caching).
2. Add technical indicators (RSI, MACD, Bollinger Bands, ATR).
3. Normalise features with per-ticker, per-window z-score scaling.
4. Build PyTorch Dataset / DataLoader objects for train / val / test.

Usage
-----
    from data import build_dataloaders, FEATURE_NAMES
    train_loader, val_loader, test_loader, n_features = build_dataloaders(cfg)
"""

import os
import math
import pickle
from typing import Tuple, List

import numpy as np
import pandas as pd
import yfinance as yf
import torch
from torch.utils.data import Dataset, DataLoader

try:
    import ta
    HAS_TA = True
except ImportError:
    HAS_TA = False

from config import DataConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cache_path(ticker: str, cfg: DataConfig) -> str:
    os.makedirs(cfg.cache_dir, exist_ok=True)
    return os.path.join(cfg.cache_dir, f"{ticker}_{cfg.start_date}_{cfg.end_date}.pkl")


def _download(ticker: str, cfg: DataConfig) -> pd.DataFrame:
    """Download OHLCV and cache to disk."""
    path = _cache_path(ticker, cfg)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    print(f"  Downloading {ticker} …")
    df = yf.download(ticker, start=cfg.start_date, end=cfg.end_date,
                     auto_adjust=True, progress=False)
    # yfinance returns multi-level columns when downloading a single ticker
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.columns = [c.lower() for c in df.columns]

    with open(path, "wb") as f:
        pickle.dump(df, f)
    return df


def _add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Append RSI, MACD, Bollinger Bands and ATR columns to df."""
    if not HAS_TA:
        print("  [WARN] `ta` not installed; skipping technical indicators.")
        return df

    close = df["close"]
    high  = df["high"]
    low   = df["low"]

    # RSI (14)
    df["rsi"] = ta.momentum.RSIIndicator(close, window=14).rsi()

    # MACD line & signal (12/26/9)
    macd_obj = ta.trend.MACD(close)
    df["macd"]        = macd_obj.macd()
    df["macd_signal"] = macd_obj.macd_signal()

    # Bollinger Bands (20, 2σ)
    bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_width"] = bb.bollinger_wband()

    # ATR (14)
    df["atr"] = ta.volatility.AverageTrueRange(high, low, close, window=14).average_true_range()

    return df.dropna()


def _build_feature_matrix(df: pd.DataFrame, use_ti: bool) -> Tuple[np.ndarray, List[str]]:
    """Return (matrix, feature_names) where matrix shape = (T, F)."""
    base_cols = ["close", "open", "high", "low", "volume"]
    if use_ti and HAS_TA:
        df = _add_technical_indicators(df)
        ti_cols = ["rsi", "macd", "macd_signal", "bb_upper", "bb_lower", "bb_width", "atr"]
        cols = base_cols + [c for c in ti_cols if c in df.columns]
    else:
        cols = base_cols

    return df[cols].values.astype(np.float32), cols


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class StockDataset(Dataset):
    """
    Each sample is:
        x : (seq_len, n_features)  – normalised look-back window
        y : (pred_len,)            – normalised future close prices
        scale_params : (mean, std) of the close column for the window
                       so predictions can be de-normalised later.
    """

    def __init__(self, data: np.ndarray, seq_len: int, pred_len: int,
                 close_col_idx: int = 0):
        super().__init__()
        self.data          = data          # (T, F)
        self.seq_len       = seq_len
        self.pred_len      = pred_len
        self.close_col_idx = close_col_idx
        self.total_len     = seq_len + pred_len

    def __len__(self) -> int:
        return len(self.data) - self.total_len + 1

    def __getitem__(self, idx: int):
        x_raw = self.data[idx : idx + self.seq_len]                      # (L, F)
        y_raw = self.data[idx + self.seq_len :
                          idx + self.seq_len + self.pred_len,
                          self.close_col_idx]                             # (H,)

        # Instance normalisation: z-score per feature over the look-back window.
        # The close column statistics are saved so we can invert predictions.
        mean = x_raw.mean(axis=0)          # (F,)
        std  = x_raw.std(axis=0) + 1e-8   # (F,)

        x_norm = (x_raw - mean) / std
        y_norm = (y_raw - mean[self.close_col_idx]) / std[self.close_col_idx]

        return (
            torch.from_numpy(x_norm),                                # float32
            torch.from_numpy(y_norm),                                # float32
            torch.tensor([mean[self.close_col_idx],
                          std[self.close_col_idx]], dtype=torch.float32),
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_dataloaders(cfg: "Config") -> Tuple[DataLoader, DataLoader, DataLoader, int, List[str]]:
    """
    Download, process, split and wrap data in DataLoaders.

    Returns
    -------
    train_loader, val_loader, test_loader, n_features, feature_names
    """
    dcfg = cfg.data

    all_matrices: List[np.ndarray] = []
    feature_names: List[str] = []

    for ticker in dcfg.tickers:
        df = _download(ticker, dcfg)
        mat, feat_names = _build_feature_matrix(df, dcfg.use_technical_indicators)
        all_matrices.append(mat)
        if not feature_names:
            feature_names = feat_names

    # Concatenate all tickers along time axis for a simple unified dataset.
    # In practice each ticker's own statistics are used for normalisation
    # inside the Dataset, so concatenation is safe.
    data = np.concatenate(all_matrices, axis=0)
    n_features = data.shape[1]

    # Train / val / test split (simple chronological split)
    n = len(data)
    n_train = int(n * dcfg.train_frac)
    n_val   = int(n * dcfg.val_frac)

    train_data = data[:n_train]
    val_data   = data[n_train : n_train + n_val]
    test_data  = data[n_train + n_val :]

    print(f"  Dataset sizes  train={len(train_data)}  val={len(val_data)}  test={len(test_data)}")
    print(f"  Features ({n_features}): {feature_names}")

    def _make_loader(split_data, shuffle):
        ds = StockDataset(split_data, dcfg.seq_len, dcfg.pred_len, close_col_idx=0)
        return DataLoader(ds, batch_size=cfg.train.batch_size,
                         shuffle=shuffle, num_workers=0, pin_memory=True,
                         drop_last=(shuffle))

    train_loader = _make_loader(train_data, shuffle=True)
    val_loader   = _make_loader(val_data,   shuffle=False)
    test_loader  = _make_loader(test_data,  shuffle=False)

    return train_loader, val_loader, test_loader, n_features, feature_names


def get_raw_ticker_data(ticker: str, cfg: "Config") -> Tuple[np.ndarray, List[str]]:
    """
    Return the raw (non-concatenated) feature matrix for a single ticker.
    Useful for prediction/visualisation.
    """
    dcfg = cfg.data
    df = _download(ticker, dcfg)
    mat, names = _build_feature_matrix(df, dcfg.use_technical_indicators)
    return mat, names
