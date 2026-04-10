"""
iTransformer for multi-step stock-price forecasting (default).
PatchTST kept below for reference.

iTransformer architecture overview
------------------------------------
Input:  (B, seq_len, n_features)
  1. Invert axes — treat each feature as a token with seq_len values.
  2. Linear embedding — project each feature's full time series to d_model.
  3. Transformer encoder — self-attention captures cross-variate correlations.
  4. Prediction head — flatten all feature tokens → linear → (B, pred_len).

Key difference vs PatchTST
---------------------------
PatchTST: channel-independent; patches along the time axis; no cross-feature info.
iTransformer: each feature is a token; attention operates across features; the
time dimension is compressed into the embedding at step 2.

References
----------
- Liu et al., "iTransformer: Inverted Transformers Are Effective for Time Series
  Forecasting", ICLR 2024.  https://arxiv.org/abs/2310.06625
- Nie et al., "A Time Series is Worth 64 Words", ICLR 2023.
  https://arxiv.org/abs/2211.14730
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Positional Encoding (kept for PatchTST)
# ---------------------------------------------------------------------------

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[: x.size(1)]
        return self.dropout(x)


# ---------------------------------------------------------------------------
# Shared Transformer Block (pre-norm, used by both architectures)
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attn  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                           batch_first=True)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# iTransformer
# ---------------------------------------------------------------------------

class iTransformer(nn.Module):
    """
    Inverted Transformer for multivariate time series forecasting.

    Treats each feature (variate) as a token. Self-attention across features
    captures cross-variate correlations; the time dimension is embedded into
    d_model by a linear projection.

    Parameters
    ----------
    n_features : number of input features (channels / variates)
    seq_len    : look-back window length
    pred_len   : forecast horizon (1 for next-day)
    d_model    : token embedding dimension
    n_heads    : attention heads
    n_layers   : transformer encoder depth
    d_ff       : FFN hidden dimension
    dropout    : dropout rate
    patch_len  : ignored (accepted for API compatibility with predict.py)
    stride     : ignored (accepted for API compatibility with predict.py)
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int,
        pred_len: int,
        d_model: int   = 128,
        n_heads: int   = 4,
        n_layers: int  = 4,
        d_ff: int      = 256,
        dropout: float = 0.1,
        patch_len: int = 8,   # ignored — kept for predict.py compatibility
        stride: int    = 2,   # ignored — kept for predict.py compatibility
    ):
        super().__init__()
        self.n_features = n_features
        self.pred_len   = pred_len

        # Embed each feature's full time series → d_model
        self.embedding = nn.Linear(seq_len, d_model)
        self.embed_drop = nn.Dropout(dropout)

        # Transformer encoder — attention across n_features tokens
        self.encoder = nn.Sequential(
            *[TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

        # Flatten all feature tokens → pred_len
        self.head = nn.Linear(d_model * n_features, pred_len)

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
        x    : (B, seq_len, n_features)

        Returns
        -------
        pred : (B, pred_len)
        """
        B, L, F = x.shape
        assert F == self.n_features, f"Expected {self.n_features} features, got {F}"

        # Invert: each feature becomes a token  (B, n_features, seq_len)
        x = x.permute(0, 2, 1)

        # Embed time series → d_model  (B, n_features, d_model)
        x = self.embedding(x)
        x = self.embed_drop(x)

        # Cross-variate self-attention  (B, n_features, d_model)
        x = self.encoder(x)
        x = self.norm(x)

        # Flatten and predict  (B, n_features * d_model) → (B, pred_len)
        x = x.reshape(B, -1)
        return self.head(x)


# predict.py does `from model import PatchTST` and constructs it with the same
# signature — alias so the class name matches what the checkpoint was saved with.
PatchTST = iTransformer


# ---------------------------------------------------------------------------
# PatchTSTOriginal (kept for reference / fallback)
# ---------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    def __init__(self, seq_len: int, patch_len: int, stride: int, d_model: int,
                 dropout: float = 0.1):
        super().__init__()
        self.patch_len   = patch_len
        self.stride      = stride
        self.num_patches = max(1, (seq_len - patch_len) // stride + 1)
        self.pad_len     = max(0, (self.num_patches - 1) * stride + patch_len - seq_len)
        self.projection  = nn.Linear(patch_len, d_model)
        self.dropout     = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_len > 0:
            x = F.pad(x, (self.pad_len, 0), mode="replicate")
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        return self.dropout(self.projection(x))


class PatchTSTOriginal(nn.Module):
    """Channel-independent PatchTST (original architecture, kept for reference)."""

    def __init__(
        self,
        n_features: int,
        seq_len: int,
        pred_len: int,
        patch_len: int  = 8,
        stride: int     = 2,
        d_model: int    = 128,
        n_heads: int    = 4,
        n_layers: int   = 4,
        d_ff: int       = 256,
        dropout: float  = 0.1,
    ):
        super().__init__()
        self.n_features = n_features
        self.pred_len   = pred_len

        self.patch_embed = PatchEmbedding(seq_len, patch_len, stride, d_model, dropout)
        num_patches      = self.patch_embed.num_patches

        self.pos_enc = PositionalEncoding(d_model, max_len=num_patches + 1, dropout=dropout)
        self.encoder = nn.Sequential(
            *[TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)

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
        B, L, F = x.shape
        assert F == self.n_features
        x = x.permute(0, 2, 1).reshape(B * F, L)
        x = self.patch_embed(x)
        x = self.pos_enc(x)
        x = self.encoder(x)
        x = self.norm(x)
        x = x.reshape(B, F, x.shape[-2], x.shape[-1])
        return self.head(x)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_model(cfg: "Config") -> nn.Module:
    """Build model from Config. Uses iTransformer by default."""
    mc = cfg.model
    dc = cfg.data
    model_type = getattr(mc, "model_type", "itransformer")

    if model_type == "patchtst":
        return PatchTSTOriginal(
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
    else:  # "itransformer" (default)
        return iTransformer(
            n_features = mc.n_features,
            seq_len    = dc.seq_len,
            pred_len   = dc.pred_len,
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
    cfg.model.n_features = 12

    model = build_model(cfg)
    total = sum(p.numel() for p in model.parameters())
    print(f"iTransformer params: {total:,}")

    dummy = torch.randn(4, cfg.data.seq_len, cfg.model.n_features)
    out   = model(dummy)
    print(f"Input  shape: {dummy.shape}")
    print(f"Output shape: {out.shape}")   # expected (4, pred_len)
