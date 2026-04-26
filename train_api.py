"""
train_api.py — OTX instance segmentation training via Python API.

OTXEngine accepts the recipe YAML path and data root directory directly —
it auto-configures the model architecture, augmentations, and datamodule
from the recipe, and infers the number of classes from the dataset.

Usage:
    PYTHONUTF8=1 uv run python train_api.py
"""

import os
from pathlib import Path

# Must be set before importing OTX — prevents UnicodeEncodeError on Windows
# terminals that default to cp1252 (OTX uses Rich with box-drawing characters).
os.environ.setdefault("PYTHONUTF8", "1")

import otx
from otx.backend.native.engine import OTXEngine

# ── Config ────────────────────────────────────────────────────────────────────
RECIPE   = Path(otx.__file__).parent / "recipe/instance_segmentation/rtmdet_inst_tiny.yaml"
DATA_ROOT = Path("data/coco_seg")
WORK_DIR  = Path("outputs/api_run")
MAX_EPOCHS = 3

# ── Create engine ─────────────────────────────────────────────────────────────
# Passing the recipe YAML as `model` lets OTXEngine auto-configure the model,
# augmentation pipeline, and optimizer from the recipe file.
# Passing the data root as `data` lets it auto-detect the dataset format,
# subsets, and infer the number of classes from the annotations.
engine = OTXEngine(
    model=RECIPE,
    data=DATA_ROOT,
    work_dir=str(WORK_DIR),
)

# Windows: OTX recipes default to num_workers=8, which deadlocks on Windows
# (Python multiprocessing uses `spawn`, causing DataLoader worker deadlocks).
engine.datamodule.train_subset.num_workers = 0
engine.datamodule.val_subset.num_workers = 0

print(f"Task:       {engine.datamodule.task}")
print(f"Classes:    {engine.datamodule.label_info.label_names}")
print(f"Model:      {engine.model.__class__.__name__}")

# ── Train ─────────────────────────────────────────────────────────────────────
metrics = engine.train(max_epochs=MAX_EPOCHS)

print("\nTraining complete.")
print(f"Outputs:    {WORK_DIR.resolve()}")
