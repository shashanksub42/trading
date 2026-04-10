"""
PatchTST-style Transformer for multi-step stock-price forecasting.

Architecture overview
---------------------
Input:  (B, seq_len, n_features)
  1. Patch embedding  – split each feature's time series into overlapping patches
                        and project each patch to d_model.
  2. Positional encoding – learnable or sinusoidal.
  3. Transformer encoder – N layers of multi-head self-attention + FFN.
  4. Prediction head  – flatten encoder output → linear → (B, pred_len).

Channel-independence (CI) strategy (from PatchTST paper):
  Each feature is treated as an independent "batch" dimension; the same
  encoder weights are shared across features, which greatly reduces
  parameters and improves generalisation.

References
----------
- Nie et al., "A Time Series is Worth 64 Words: Long-term Forecasting with
  Transformers", ICLR 2023.  https://arxiv.org/abs/2211.14730
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Positional Encoding
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(max_len).unsqueeze(1)                   # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)  # (max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, num_patches, d_model)"""
        x = x + self.pe[: x.size(1)]
        return self.dropout(x)


# ---------------------------------------------------------------------------
# Patch Embedding
# ---------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    """
    Splits a univariate time-series of length L into overlapping patches
    and linearly projects each patch to d_model.

    Input:  (B*n_features, seq_len)
    Output: (B*n_features, num_patches, d_model)
    """

    def __init__(self, seq_len: int, patch_len: int, stride: int, d_model: int,
                 dropout: float = 0.1):
        super().__init__()
        self.patch_len   = patch_len
        self.stride      = stride
        self.num_patches = max(1, (seq_len - patch_len) // stride + 1)

        # Padding so the last patch always fits
        self.pad_len = max(0, (self.num_patches - 1) * stride + patch_len - seq_len)

        self.projection = nn.Linear(patch_len, d_model)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, seq_len)"""
        if self.pad_len > 0:
            # Replicate-pad on the left
            x = F.pad(x, (self.pad_len, 0), mode="replicate")

        # Unfold into patches: (B, num_patches, patch_len)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)

        # Project: (B, num_patches, d_model)
        x = self.projection(x)
        return self.dropout(x)


# ---------------------------------------------------------------------------
# Transformer Encoder Block
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attn   = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                            batch_first=True)
        self.ff     = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1  = nn.LayerNorm(d_model)
        self.norm2  = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm variant (more stable for financial time series)
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# PatchTST
# ---------------------------------------------------------------------------

class PatchTST(nn.Module):
    """
    Channel-independent PatchTST for multi-step forecasting.

    Parameters
    ----------
    n_features  : number of input features (channels)
    seq_len     : look-back window length
    pred_len    : forecast horizon
    patch_len   : patch length
    stride      : patch stride
    d_model     : transformer embedding dim
    n_heads     : attention heads
    n_layers    : number of transformer encoder layers
    d_ff        : FFN hidden dim
    dropout     : dropout rate
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int,
        pred_len: int,
        patch_len: int  = 16,
        stride: int     = 8,
        d_model: int    = 128,
        n_heads: int    = 8,
        n_layers: int   = 4,
        d_ff: int       = 256,
        dropout: float  = 0.1,
    ):
        super().__init__()
        self.n_features = n_features
        self.pred_len   = pred_len

        # Shared patch embedder (weights reused across channels)
        self.patch_embed = PatchEmbedding(seq_len, patch_len, stride, d_model, dropout)
        num_patches      = self.patch_embed.num_patches

        self.pos_enc = PositionalEncoding(d_model, max_len=num_patches + 1, dropout=dropout)

        self.encoder = nn.Sequential(
            *[TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

        # Flatten all patches and channels → pred_len
        encoder_out_dim = num_patches * d_model * n_features
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(encoder_out_dim, pred_len),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, seq_len, n_features)

        Returns
        -------
        pred : (B, pred_len)
        """
        B, L, F = x.shape
        assert F == self.n_features, f"Expected {self.n_features} features, got {F}"

        # Channel-independence: reshape to (B*F, L) so each feature is independent
        x = x.permute(0, 2, 1).reshape(B * F, L)     # (B*F, L)

        # Patch embedding: (B*F, num_patches, d_model)
        x = self.patch_embed(x)

        # Positional encoding
        x = self.pos_enc(x)

        # Transformer encoder
        x = self.encoder(x)
        x = self.norm(x)

        # Reshape back: (B, F, num_patches, d_model) → (B, F*num_patches*d_model)
        x = x.reshape(B, F, x.shape[-2], x.shape[-1])

        # Prediction head
        pred = self.head(x)    # (B, pred_len)
        return pred


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_model(cfg: "Config") -> PatchTST:
    """Build a PatchTST model from a Config object."""
    mc = cfg.model
    dc = cfg.data
    return PatchTST(
        n_features = mc.n_features,
        seq_len    = dc.seq_len,
        pred_len   = dc.pred_len,
        patch_len  = mc.patch_len,
        stride     = mc.stride,
        d_model    = mc.d_model,
        n_heads    = mc.n_heads,
        n_layers   = mc.n_layers,
        d_ff       = mc.d_ff,
        dropout    = mc.dropout,
    )


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from config import get_config
    cfg = get_config()
    cfg.model.n_features = 12   # example: 5 OHLCV + 7 indicators

    model = build_model(cfg)
    total = sum(p.numel() for p in model.parameters())
    print(f"PatchTST  params: {total:,}")

    dummy = torch.randn(4, cfg.data.seq_len, cfg.model.n_features)
    out   = model(dummy)
    print(f"Input  shape: {dummy.shape}")
    print(f"Output shape: {out.shape}")   # expected (4, pred_len)
