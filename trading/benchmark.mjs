/**
 * benchmark.mjs — Autonomous benchmarking loop for the PatchTST stock transformer.
 *
 * Mirrors the experiment loop in the original autoresearch/program.md:
 *   LOOP over configs → train → backtest → parse metrics → log to results.tsv → keep/discard
 *
 * Usage
 * -----
 *   node benchmark.mjs                        # run all default configs
 *   node benchmark.mjs --tickers AAPL NVDA    # override tickers for backtest
 *   node benchmark.mjs --configs-only         # just print the configs table, no runs
 *   node benchmark.mjs --baseline-only        # run only the baseline config
 *
 * Output
 * ------
 *   results.tsv        — tab-separated log (same schema as original autoresearch)
 *   checkpoints/       — one checkpoint per config (best_<tag>.pt)
 *   predictions/       — backtest plots for each ticker × config
 */

import { execSync, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, appendFileSync, writeFileSync, readFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------
const __dir = dirname(fileURLToPath(import.meta.url));
const RESULTS_TSV  = resolve(__dir, "results.tsv");
const CKPT_DIR     = resolve(__dir, "checkpoints");
const PRED_DIR     = resolve(__dir, "predictions");
const PYTHON       = resolve(__dir, "../.venv/bin/python");   // venv created by uv / configure_python_environment
const TRAIN_SCRIPT = resolve(__dir, "train.py");
const PRED_SCRIPT  = resolve(__dir, "predict.py");

// ---------------------------------------------------------------------------
// CLI args
// ---------------------------------------------------------------------------
const { values: args } = parseArgs({
  options: {
    tickers:        { type: "string",  multiple: true, default: ["AAPL", "MSFT", "GOOGL"] },
    "configs-only": { type: "boolean", default: false },
    "baseline-only":{ type: "boolean", default: false },
  },
  strict: false,
});

const BACKTEST_TICKERS = args.tickers;

// ---------------------------------------------------------------------------
// Experiment configurations
// Each entry mirrors one "experiment idea" an agent might try in autoresearch.
// Fields that are undefined are left at train.py defaults.
// ---------------------------------------------------------------------------
const CONFIGS = [
  {
    tag:         "baseline",
    description: "Default PatchTST — 4 layers, d_model=128, seq=60, pred=10",
    args: [],
  },
  {
    tag:         "deeper_model",
    description: "Deeper encoder: 6 layers instead of 4",
    args: ["--n-layers", "6"],
  },
  {
    tag:         "wider_model",
    description: "Wider model: d_model=256, d_ff implicitly 512",
    args: ["--d-model", "256", "--n-layers", "4"],
  },
  {
    tag:         "longer_context",
    description: "Longer look-back: seq_len=120 (2× default 60)",
    args: ["--seq-len", "120"],
  },
  {
    tag:         "longer_forecast",
    description: "Longer forecast horizon: pred_len=20",
    args: ["--pred-len", "20"],
  },
  {
    tag:         "small_patches",
    description: "Finer-grained patches: patch_len=8, stride=4",
    // patch-len and stride require a small config edit; pass via env to train.py
    // train.py reads PATCH_LEN / PATCH_STRIDE env vars if set
    args: [],
    env: { PATCH_LEN: "8", PATCH_STRIDE: "4" },
  },
  {
    tag:         "higher_lr",
    description: "Higher learning rate: 3e-3 instead of 1e-3",
    args: ["--lr", "3e-3"],
  },
  {
    tag:         "more_epochs",
    description: "More patience and epochs: epochs=100, patience=20",
    args: ["--epochs", "100", "--patience", "20"],
  },
];

// ---------------------------------------------------------------------------
// TSV helpers — same schema as original autoresearch/program.md
//   tag   mae   rmse   mape   status   description
// ---------------------------------------------------------------------------
const TSV_HEADER = "tag\tmae\trmse\tmape\tstatus\tdescription";

function ensureTsvHeader() {
  if (!existsSync(RESULTS_TSV)) {
    writeFileSync(RESULTS_TSV, TSV_HEADER + "\n", "utf8");
    console.log(`  Created ${RESULTS_TSV}`);
  }
}

function logResult({ tag, mae, rmse, mape, status, description }) {
  const maeStr  = isFinite(mae)  ? mae.toFixed(4)  : "N/A";
  const rmseStr = isFinite(rmse) ? rmse.toFixed(4) : "N/A";
  const mapeStr = isFinite(mape) ? mape.toFixed(2) : "N/A";
  const row = `${tag}\t${maeStr}\t${rmseStr}\t${mapeStr}\t${status}\t${description}`;
  appendFileSync(RESULTS_TSV, row + "\n", "utf8");
}

function readResults() {
  if (!existsSync(RESULTS_TSV)) return [];
  const lines = readFileSync(RESULTS_TSV, "utf8").trim().split("\n").slice(1); // skip header
  return lines.map(line => {
    const [tag, mae, rmse, mape, status, ...descParts] = line.split("\t");
    return { tag, mae: parseFloat(mae), rmse: parseFloat(rmse),
             mape: parseFloat(mape), status, description: descParts.join("\t") };
  });
}

// ---------------------------------------------------------------------------
// Run helpers
// ---------------------------------------------------------------------------
function run(cmd, extraEnv = {}) {
  const env = { ...process.env, ...extraEnv };
  const result = spawnSync(cmd[0], cmd.slice(1), {
    cwd: __dir,
    env,
    encoding: "utf8",
    maxBuffer: 10 * 1024 * 1024,
  });
  return {
    stdout:   (result.stdout || "").trim(),
    stderr:   (result.stderr || "").trim(),
    exitCode: result.status ?? 1,
  };
}

function pythonCmd(...args) {
  return [PYTHON, ...args];
}

// ---------------------------------------------------------------------------
// Metric parsing — from predict.py --mode backtest stdout
// ---------------------------------------------------------------------------
function parseBacktestMetrics(stdout) {
  const mae  = parseFloat(stdout.match(/MAE\s*:\s*([\d.]+)/)?.[1]  ?? "NaN");
  const rmse = parseFloat(stdout.match(/RMSE\s*:\s*([\d.]+)/)?.[1] ?? "NaN");
  const mape = parseFloat(stdout.match(/MAPE\s*:\s*([\d.]+)/)?.[1] ?? "NaN");
  return { mae, rmse, mape };
}

// Aggregate metrics across multiple tickers (mean)
function aggregateMetrics(perTicker) {
  const valid = perTicker.filter(m => isFinite(m.mae));
  if (valid.length === 0) return { mae: NaN, rmse: NaN, mape: NaN };
  return {
    mae:  valid.reduce((s, m) => s + m.mae,  0) / valid.length,
    rmse: valid.reduce((s, m) => s + m.rmse, 0) / valid.length,
    mape: valid.reduce((s, m) => s + m.mape, 0) / valid.length,
  };
}

// ---------------------------------------------------------------------------
// Single experiment
// ---------------------------------------------------------------------------
async function runExperiment(cfg, baseline) {
  const ckptPath = resolve(CKPT_DIR, `best_${cfg.tag}.pt`);
  const predDir  = resolve(PRED_DIR, cfg.tag);

  console.log(`\n${"─".repeat(60)}`);
  console.log(`  [${cfg.tag}] ${cfg.description}`);
  console.log(`${"─".repeat(60)}`);

  // ── 1. Train ──────────────────────────────────────────────────────────────
  console.log("  → Training …");
  const trainCmd = pythonCmd(
    TRAIN_SCRIPT,
    "--device", "auto",
    ...cfg.args,
    // Route checkpoint to a per-config path so configs don't overwrite each other.
    // train.py uses --save-path to determine checkpoint location.
    // We inject via env var SAVE_PATH (train.py checks os.environ.get("SAVE_PATH")).
  );

  const trainEnv = {
    ...(cfg.env ?? {}),
    SAVE_PATH: ckptPath,
  };

  mkdirSync(CKPT_DIR, { recursive: true });
  mkdirSync(predDir,  { recursive: true });

  const trainResult = run(trainCmd, trainEnv);
  const trainOk     = trainResult.exitCode === 0;

  if (!trainOk) {
    console.error("  ✗ Training CRASHED");
    console.error(trainResult.stderr.slice(-800));
    logResult({ ...cfg, mae: NaN, rmse: NaN, mape: NaN,
                status: "crash", description: cfg.description });
    return null;
  }

  // Extract training metrics from stdout
  const testMseMatch = trainResult.stdout.match(/Test MSE\s*:\s*([\d.]+)/);
  const testMse      = testMseMatch ? parseFloat(testMseMatch[1]) : NaN;
  console.log(`  ✓ Train done  test_mse=${isFinite(testMse) ? testMse.toFixed(6) : "N/A"}`);

  // ── 2. Backtest each ticker ───────────────────────────────────────────────
  console.log(`  → Backtesting (${BACKTEST_TICKERS.join(", ")}) …`);
  const perTicker = [];

  for (const ticker of BACKTEST_TICKERS) {
    const predCmd = pythonCmd(
      PRED_SCRIPT,
      "--ticker", ticker,
      "--mode",   "backtest",
      "--ckpt",   ckptPath,
      "--out-dir", predDir,
      "--device", "auto",
    );

    const predResult = run(predCmd);
    if (predResult.exitCode !== 0) {
      console.warn(`    [WARN] backtest failed for ${ticker}: ${predResult.stderr.slice(-200)}`);
      perTicker.push({ mae: NaN, rmse: NaN, mape: NaN });
      continue;
    }

    const m = parseBacktestMetrics(predResult.stdout);
    perTicker.push(m);
    console.log(`    ${ticker.padEnd(6)} MAE=${m.mae.toFixed(4)}  RMSE=${m.rmse.toFixed(4)}  MAPE=${m.mape.toFixed(2)}%`);
  }

  const { mae, rmse, mape } = aggregateMetrics(perTicker);
  console.log(`  ── Aggregate  MAE=${mae.toFixed(4)}  RMSE=${rmse.toFixed(4)}  MAPE=${mape.toFixed(2)}%`);

  // ── 3. Keep / discard decision ────────────────────────────────────────────
  let status = "keep";
  if (baseline && isFinite(baseline.mae)) {
    // Keep if aggregate MAE improves by >0.5% (meaningful improvement threshold)
    const improvement = (baseline.mae - mae) / baseline.mae;
    if (improvement < -0.005) {
      status = "discard";
      console.log(`  ✗ Discarding — MAE regressed by ${(-improvement * 100).toFixed(2)}% vs baseline`);
    } else if (improvement > 0.005) {
      console.log(`  ✓ Keeping    — MAE improved by ${(improvement * 100).toFixed(2)}% vs baseline`);
    } else {
      console.log(`  ~ Keeping    — MAE within ±0.5% of baseline (no meaningful change)`);
    }
  }

  logResult({ tag: cfg.tag, mae, rmse, mape, status, description: cfg.description });
  return { tag: cfg.tag, mae, rmse, mape, status };
}

// ---------------------------------------------------------------------------
// Print summary table
// ---------------------------------------------------------------------------
function printSummary() {
  const rows = readResults();
  if (rows.length === 0) {
    console.log("  (no results yet)");
    return;
  }
  const best = rows
    .filter(r => r.status !== "crash" && isFinite(r.mae))
    .sort((a, b) => a.mae - b.mae)[0];

  console.log(`\n${"═".repeat(70)}`);
  console.log("  BENCHMARK SUMMARY");
  console.log(`${"═".repeat(70)}`);
  console.log(`  ${"tag".padEnd(20)} ${"mae".padStart(8)} ${"rmse".padStart(8)} ${"mape%".padStart(8)}  status`);
  console.log(`  ${"─".repeat(55)}`);
  for (const r of rows) {
    const marker = best && r.tag === best.tag ? " ◀ best" : "";
    const mae  = isFinite(r.mae)  ? r.mae.toFixed(4)  : "  crash";
    const rmse = isFinite(r.rmse) ? r.rmse.toFixed(4) : "  crash";
    const mape = isFinite(r.mape) ? r.mape.toFixed(2) : "  crash";
    console.log(`  ${r.tag.padEnd(20)} ${mae.padStart(8)} ${rmse.padStart(8)} ${mape.padStart(8)}  ${r.status}${marker}`);
  }
  console.log(`${"═".repeat(70)}`);
  if (best) {
    console.log(`  Best config: [${best.tag}]  MAE=${best.mae.toFixed(4)}  MAPE=${best.mape.toFixed(2)}%`);
  }
  console.log();
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
(async () => {
  console.log(`\n${"═".repeat(60)}`);
  console.log("  PatchTST Stock Transformer — Benchmark");
  console.log(`  Tickers : ${BACKTEST_TICKERS.join(", ")}`);
  console.log(`  Configs : ${CONFIGS.length}`);
  console.log(`${"═".repeat(60)}`);

  // Validate python and scripts exist
  if (!existsSync(PYTHON)) {
    console.error(`[ERROR] Python not found at ${PYTHON}`);
    console.error("  → Run: configure_python_environment from VS Code or create .venv manually");
    process.exit(1);
  }

  // Print config table if requested
  if (args["configs-only"]) {
    console.log("\nConfigs:");
    CONFIGS.forEach((c, i) =>
      console.log(`  ${String(i+1).padStart(2)}. [${c.tag}] ${c.description}`)
    );
    process.exit(0);
  }

  ensureTsvHeader();

  const configsToRun = args["baseline-only"]
    ? CONFIGS.slice(0, 1)
    : CONFIGS;

  let baseline = null;

  for (const cfg of configsToRun) {
    const result = await runExperiment(cfg, baseline);
    // First completed run becomes the baseline
    if (baseline === null && result && result.status !== "crash") {
      baseline = result;
    }
  }

  printSummary();
})();
