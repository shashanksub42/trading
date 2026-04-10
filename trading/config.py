"""
Central configuration for the stock-price transformer.
All hyperparameters live here; nothing is hard-coded elsewhere.
"""

from dataclasses import dataclass, field
from typing import List


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class DataConfig:
    # Ticker(s) to train on. Add more for multi-stock training.
    tickers: List[str] = field(default_factory=lambda: ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"])

    # Historical range
    start_date: str = "2015-01-01"
    end_date: str   = "2026-04-10"   # inclusive

    # Sliding-window parameters
    seq_len: int  = 60    # look-back window (trading days)
    pred_len: int = 1     # how many future closing prices to predict

    # Train / val / test proportions (must sum to 1)
    train_frac: float = 0.70
    val_frac:   float = 0.15
    # test_frac is implied (1 - train - val)

    # Features used as model input (column names after ta enrichment)
    # "close_norm", "open_norm", "high_norm", "low_norm", "volume_norm" are always present.
    # Set use_technical_indicators=True to add RSI, MACD, Bollinger Bands, ATR.
    use_technical_indicators: bool = True

    cache_dir: str = "./data_cache"


# ---------------------------------------------------------------------------
# Model – PatchTST-style Transformer
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    # Architecture: "itransformer" (default) or "patchtst"
    model_type: str = "itransformer"

    # PatchTST-only parameters (ignored by iTransformer)
    patch_len:  int = 8     # length of each time-series patch
    stride:     int = 2     # stride between patches (overlap = patch_len - stride)

    d_model:    int = 128   # embedding dimension
    n_heads:    int = 4     # attention heads
    n_layers:   int = 4     # transformer encoder depth
    d_ff:       int = 256   # feed-forward hidden size (2 × d_model by default)
    dropout:    float = 0.1

    # Number of input features (set automatically by DataConfig at runtime)
    n_features: int = 0


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    epochs:        int   = 50
    batch_size:    int   = 64
    lr:            float = 1e-3
    weight_decay:  float = 1e-5
    patience:      int   = 10          # early-stopping patience (val epochs)
    lr_scheduler:  str   = "cosine"    # "cosine" | "warm_restarts" | "plateau" | "none"
    grad_clip:     float = 1.0

    seed:          int   = 42
    device:        str   = "auto"      # "auto" | "cpu" | "cuda" | "mps"
    save_path:     str   = "./checkpoints/best_model.pt"
    log_every:     int   = 5           # print loss every N epochs


# ---------------------------------------------------------------------------
# Master config
# ---------------------------------------------------------------------------

@dataclass
class Config:
    data:  DataConfig  = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def get_config() -> Config:
    return Config()
