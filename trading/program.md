# autoresearch — trading

This is an autonomous experiment loop for improving the PatchTST stock-price transformer.

## Setup

To set up a new experiment session, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `apr9`). This is used only for labeling — there is no git branch requirement here.
2. **Read the in-scope files**: Read these files for full context before touching anything:
   - `config.py` — all hyperparameters (DataConfig, ModelConfig, TrainConfig). This is the primary file you modify.
   - `train.py` — training loop, optimizer, scheduler, evaluation. You may modify this too.
   - `model.py` — PatchTST architecture. Fair game for architectural experiments.
   - `data.py` — data loading, feature engineering, normalization. Read-only unless there is a compelling reason.
   - `predict.py` — backtesting and inference. Do not modify.
   - `benchmark.mjs` — the benchmark runner. Do not modify.
   - `results.tsv` — prior experiment log. Read this first to avoid re-running already-tried ideas.
3. **Verify the environment**: Check that `../.venv/bin/python` exists. If not, tell the human to create a venv and install `requirements.txt`.
4. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation loop.

## The benchmark objective

**The goal is to minimize MAE** (mean absolute error) on the backtest across the benchmark tickers (AAPL, MSFT, GOOGL by default).

Secondary metrics reported:
- **RMSE** — root mean squared error (penalizes large errors more)
- **MAPE** — mean absolute percentage error (scale-independent)

Lower is better for all three. MAE is the primary ranking criterion.

The benchmark is run via:

```
node benchmark.mjs
```

This runs every config in `CONFIGS`, trains the model for each, runs a backtest on each ticker, aggregates metrics, and logs to `results.tsv`.

For a quick single-config run (e.g. to test a modification):

```
python train.py [--arg value ...]
```

Train outputs `Test MSE` at the end. The benchmark then calls `predict.py --mode backtest` to get MAE/RMSE/MAPE.

## What you CAN modify

- `config.py` — the primary lever. Change hyperparameters: `seq_len`, `pred_len`, `patch_len`, `stride`, `d_model`, `n_heads`, `n_layers`, `d_ff`, `dropout`, `epochs`, `batch_size`, `lr`, `weight_decay`, `patience`, `lr_scheduler`.
- `train.py` — optimizer choice, loss function, scheduler behavior, gradient clipping, training loop logic.
- `model.py` — PatchTST architecture internals. Add/remove components, change attention mechanism, positional encoding, head design, etc.

## What you CANNOT modify

- `predict.py` — backtesting harness. The MAE/RMSE/MAPE computed here is the ground truth metric.
- `benchmark.mjs` — the experiment runner and logging framework.
- `data.py` — data loading and feature engineering (treat as fixed unless there is a critical bug).

## Output format

`train.py` prints a summary like:

```
  Test MSE  : 0.003412
  Test RMSE : 0.058413
  Best epoch: 23
```

`benchmark.mjs` prints per-ticker backtest results:

```
  AAPL   MAE=6.3873  RMSE=8.7440  MAPE=2.86%
  MSFT   MAE=...
  GOOGL  MAE=...
  ── Aggregate  MAE=6.3873  RMSE=8.7440  MAPE=2.86%
```

And a final summary table:

```
══════════════════════════════════════════════════════════════════════
  BENCHMARK SUMMARY
══════════════════════════════════════════════════════════════════════
  tag                      mae     rmse    mape%  status
  ───────────────────────────────────────────────────────
  small_patches          6.3873   8.7440    2.86  keep ◀ best
  baseline               6.9611   9.2031    3.05  keep
  ...
══════════════════════════════════════════════════════════════════════
```

## Logging results

Results are appended to `results.tsv` (tab-separated) automatically by `benchmark.mjs`. The schema is:

```
tag	mae	rmse	mape	status	description
```

- `tag` — short experiment identifier (e.g. `small_patches`, `wider_model`)
- `mae` — aggregate MAE across backtest tickers (4 decimal places), or `N/A` for crashes
- `rmse` — aggregate RMSE (4 decimal places), or `N/A` for crashes
- `mape` — aggregate MAPE % (2 decimal places), or `N/A` for crashes
- `status` — `keep`, `discard`, or `crash`
- `description` — short description of what was tried

Read `results.tsv` before experimenting to know what has already been tried.

## Known results so far

From `results.tsv` (best to worst by MAE):

| tag | MAE | MAPE% | status | notes |
|-----|-----|-------|--------|-------|
| small_patches | 6.3873 | 2.86 | keep | patch_len=8, stride=4 — **current best** |
| baseline | 6.9611 | 3.05 | keep | d_model=128, 4 layers, seq=60, pred=10 |
| more_epochs | 7.4771 | 3.29 | discard | epochs=100, patience=20 |
| higher_lr | 7.9051 | 3.48 | discard | lr=3e-3 |
| longer_context | 8.0120 | 3.45 | discard | seq_len=120 |
| baseline (run 1) | 8.0396 | 3.02 | keep | first run |
| wider_model | 8.1225 | 3.57 | discard | d_model=256 |
| deeper_model | 8.2453 | 3.63 | discard | 6 layers |
| longer_forecast | 10.4167 | 4.65 | discard | pred_len=20 |

Key takeaways:
- Finer patches (patch_len=8, stride=4) beat the default (patch_len=16, stride=8) significantly.
- Deeper/wider models did not help — may be overfitting or need more data/regularization.
- Longer context hurt — possibly too much noise beyond 60 days.
- Longer forecast horizon hurt — harder prediction task.
- More epochs with patience=20 did not help.

## Experiment ideas to try (prioritized)

1. **Even finer patches** — try patch_len=4, stride=2 or patch_len=6, stride=3. The trend so far favors smaller patches.
2. **Regularization tuning** — current best uses dropout=0.1; try 0.2 or 0.3 since wider/deeper models overfit.
3. **Cosine annealing with warm restarts** — swap `CosineAnnealingLR` for `CosineAnnealingWarmRestarts` in train.py.
4. **Lower weight decay** — try 1e-5 instead of 1e-4, since current regularization may be too strong.
5. **Larger batch size** — try batch_size=128 or 256 for smoother gradients.
6. **AdamW with different betas** — try (0.9, 0.95) instead of defaults.
7. **Different loss** — try Huber/smooth-L1 loss in train.py instead of MSE (more robust to outliers in stock prices).
8. **More tickers** — the default trains on 5 tickers (AAPL, MSFT, GOOGL, AMZN, TSLA); more data may generalize better.
9. **Patch overlap tuning** — stride < patch_len/2 for more overlap; stride = patch_len for no overlap.
10. **d_ff ratio** — default is d_ff=256 (2×d_model); try 4× (512) for more expressiveness at same depth.

## The experiment loop

The benchmark runner (`benchmark.mjs`) handles the full loop for the predefined CONFIGS list. For autonomous research beyond those configs, follow this loop:

LOOP FOREVER:

1. Read `results.tsv` — know what has been tried and what the current best MAE is.
2. Pick an experiment idea. Modify `config.py`, `train.py`, or `model.py` directly.
3. Do a quick sanity check: run `python train.py` and verify it completes without crashing and prints `Test MSE`.
4. If it crashes: diagnose from the stack trace. Fix typos/bugs immediately; abandon fundamentally broken ideas.
5. Run the full backtest for this config:
   ```
   python train.py [args] && python predict.py --mode backtest --ckpt ./checkpoints/best_model.pt
   ```
   Parse the aggregate MAE from stdout.
6. Record the result manually in `results.tsv` (since you're not going through benchmark.mjs for one-off runs):
   ```
   <tag>	<mae>	<rmse>	<mape>	keep|discard|crash	<description>
   ```
7. If MAE improved vs current best: keep the changes. If not: revert `config.py`/`train.py`/`model.py` to the last known-good state.
8. Repeat.

**Simplicity criterion**: All else being equal, simpler is better. A tiny MAE improvement that adds complexity is not worth it. Removing complexity with equal or better MAE is a win.

**Crashes**: Fix obvious bugs (typos, missing imports) and retry. Abandon ideas that are fundamentally broken (OOM, broken architecture).

**NEVER STOP**: Once the loop begins, do NOT pause to ask whether to continue. The user may be away. Keep iterating until manually interrupted. If you run out of obvious ideas, re-read `model.py` for architectural angles, try combining near-misses, or explore more aggressive hyperparameter changes.
