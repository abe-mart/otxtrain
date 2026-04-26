#!/usr/bin/env bash
# train_cli.sh — OTX instance segmentation training via CLI
#
# Self-contained: sets up the environment, generates the dataset,
# applies Windows patches, then launches training.
#
# Usage:
#   bash train_cli.sh [--epochs N] [--batch-size N] [--data-root PATH] [--out PATH]
#
# Defaults: 3 epochs, batch 4, data/coco_seg, outputs/cli_<timestamp>

set -euo pipefail

# ── Parse arguments ───────────────────────────────────────────────────────────
EPOCHS=3
BATCH_SIZE=4
DATA_ROOT="data/coco_seg"
WORK_DIR="outputs/cli_$(date +%Y%m%d_%H%M%S)"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --epochs)     EPOCHS="$2";     shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --data-root)  DATA_ROOT="$2";  shift 2 ;;
        --out)        WORK_DIR="$2";   shift 2 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "=== OTX Instance Segmentation Training (CLI) ==="
echo "  Epochs:     $EPOCHS"
echo "  Batch size: $BATCH_SIZE"
echo "  Data root:  $DATA_ROOT"
echo "  Output dir: $WORK_DIR"
echo

# ── Step 1: Virtual environment ───────────────────────────────────────────────
if [ ! -d ".venv" ]; then
    echo "[1/4] Creating virtual environment..."
    uv venv
else
    echo "[1/4] Virtual environment already exists."
fi

# ── Step 2: Install dependencies ──────────────────────────────────────────────
echo "[2/4] Syncing dependencies (may download ~3.5 GB on first run)..."
uv sync

# ── Step 3: Apply Windows patches ────────────────────────────────────────────
echo "[3/4] Applying Windows compatibility patches..."
PYTHONUTF8=1 uv run python patch_otx_windows.py

# ── Step 4: Generate dataset if needed ───────────────────────────────────────
if [ ! -d "$DATA_ROOT" ]; then
    echo "[4/4] Generating synthetic COCO dataset at $DATA_ROOT..."
    PYTHONUTF8=1 uv run python make_dataset.py
else
    echo "[4/4] Dataset already exists at $DATA_ROOT — skipping generation."
fi

# ── Step 5: Train ─────────────────────────────────────────────────────────────
RECIPE=".venv/Lib/site-packages/otx/recipe/instance_segmentation/rtmdet_inst_tiny.yaml"

echo
echo "=== Starting training ==="
PYTHONUTF8=1 uv run otx train \
    --config "$RECIPE" \
    --data_root "$DATA_ROOT" \
    --max_epochs "$EPOCHS" \
    --data.train_subset.num_workers 0 \
    --data.val_subset.num_workers 0 \
    --data.train_subset.batch_size "$BATCH_SIZE" \
    --work_dir "$WORK_DIR"

echo
echo "=== Done. Outputs in: $WORK_DIR ==="
