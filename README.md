# OTX Instance Segmentation — Setup & Training Guide

End-to-end setup of [OpenVINO Training Extensions (OTX) 2.6.0](https://github.com/openvinotoolkit/training_extensions) for instance segmentation on **Windows 11** using **uv**.

Covers every issue encountered when following the (out-of-date) official docs, so you can reproduce this on any Windows machine.

---

## What this repo does

Trains RTMDet-Inst-Tiny — a fast single-stage instance segmentation model — on a COCO-format dataset. Includes:

- A **synthetic dataset** generator for a quick smoke test with no data needed
- Scripts to **download COCO real data** or **prepare a Roboflow weed detection dataset**
- **Prediction, mAP evaluation** (supervision), and **visualization** utilities
- All **Windows-specific patches** for OTX 2.6.0

---

## Quick start (repeat on a new machine)

```bash
# Clone, then run the self-contained CLI script
git clone <this-repo> otxtrain && cd otxtrain
bash train_cli.sh
```

`train_cli.sh` handles venv creation, dependency install, Windows patches, dataset generation, and training.

---

## System requirements

| Component | Version used | Notes |
|-----------|-------------|-------|
| OS | Windows 11 | Linux also works; most issues below are Windows-specific |
| GPU | NVIDIA RTX 4070 (12 GB VRAM) | CUDA 12.8, driver 591.86 |
| Python | 3.11.11 (via uv) | OTX 2.6.0 supports 3.11 and 3.12 |
| uv | any recent | `pip install uv` or `winget install astral-sh.uv` |
| CUDA toolkit | 12.8 | Must match the `cu128` PyTorch wheel |

---

## Project files

| File | Purpose |
|------|---------|
| `pyproject.toml` | uv project config — deps, PyTorch index, overrides |
| `train_cli.sh` | Self-contained CLI training script (recommended entry point) |
| `train_api.py` | Training via OTX Python API (train only, no eval) |
| `run.py` | Train + evaluate + visualize on the synthetic dataset |
| `run_weed.py` | Train + evaluate + visualize on the weed dataset |
| `eval_weed.py` | Evaluate + visualize on weed dataset using an existing checkpoint |
| `map_utils.py` | Shared helpers: GT loading, OTX→supervision conversion, mAP, visualization |
| `make_dataset.py` | Generates a synthetic COCO-format dataset (`data/coco_seg/`) |
| `get_real_data.py` | Downloads ~60 COCO 2017 val images for quick real-data testing |
| `prepare_weed_dataset.py` | Prepares a Roboflow weed detection COCO export for OTX |
| `test_otx_metric.py` | Runs OTX's internal `engine.test()` — cross-check for external mAP |
| `patch_otx_windows.py` | Idempotent Windows compatibility patches for OTX 2.6.0 |

---

## `pyproject.toml` configuration

OTX 2.6.0 requires `torch==2.8.0` and `torchvision==0.23.0`, but these CUDA wheels aren't on PyPI — they're on PyTorch's own index. Without explicit routing, uv/pip installs CPU-only wheels silently.

```toml
[project]
name = "otxtrain"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "torch==2.8.0",
    "torchvision==0.23.0",
    "otx==2.6.0",
    "supervision",       # for mAP evaluation and visualization
]

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu128" }]
torchvision = [{ index = "pytorch-cu128" }]

[tool.uv]
override-dependencies = [
    "perf-analyzer; sys_platform == 'linux'",  # Linux-only wheel, skip on Windows
    "pyemd==1.0.0",                             # 1.1.0 has broken wheel metadata
]
```

**Key points:**
- Do **not** use `otx[cuda]` — in 2.6.0 that extra tries to install vanilla `torch` from PyPI (not found at that version)
- Install base `otx` and manage torch separately via `[tool.uv.sources]`
- `torch==2.8.0+cu128` is ~3.5 GB; first `uv sync` takes 15–20 minutes

---

## Installation

```bash
uv venv          # creates .venv/ pinned to Python 3.11 (reads .python-version)
uv sync          # installs ~170 packages including torch 2.8.0+cu128
```

Verify:
```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# Expected: 2.8.0+cu128 True

uv run otx --version
# Expected: otx 2.6.0
```

---

## Windows-specific issues and fixes

### Issue 1 — `perf-analyzer` Linux-only wheel

**Error:**
```
Distribution `perf-analyzer==2.59.1` can't be installed because it doesn't
have a source distribution or wheel for the current platform
```

**Root cause:** `tritonclient` (OTX dependency) depends on `perf-analyzer` which only publishes Linux wheels.

**Fix:** Gate `perf-analyzer` to Linux in the uv override:
```toml
override-dependencies = ["perf-analyzer; sys_platform == 'linux'"]
```

---

### Issue 2 — `pyemd==1.1.0` broken wheel metadata

**Error:**
```
× Failed to download and build `pyemd==1.1.0`
╰─▶ Package metadata version `0.0.0` does not match given version `1.1.0`
```

**Root cause:** The `pyemd 1.1.0` wheel declares itself as version `0.0.0` — a packaging bug. uv rejects it.

**Fix:** Pin `pyemd==1.0.0`:
```toml
override-dependencies = ["pyemd==1.0.0"]
```

---

### Issue 3 — `UnicodeEncodeError` when OTX prints its logo

**Error:**
```
UnicodeEncodeError: 'charmap' codec can't encode characters in position 1-7
```

**Root cause:** OTX uses Rich with box-drawing Unicode characters. Windows terminals default to cp1252.

**Fix:** Set `PYTHONUTF8=1` before any `otx` command:
```bash
PYTHONUTF8=1 uv run otx train ...
```
In Python scripts, set it before importing OTX:
```python
import os
os.environ.setdefault("PYTHONUTF8", "1")
```

---

### Issue 4 — `OSError: [WinError 1314]` in `engine.py` (symlink after training)

**Error:**
```
OSError: [WinError 1314] A required privilege is not held by the client:
'...checkpoints/epoch_002.ckpt' -> '...best_checkpoint.ckpt'
```

**Root cause:** OTX calls `Path.symlink_to()` to create a `best_checkpoint.ckpt` convenience link. Windows requires Developer Mode or admin rights for symlinks.

Note: training itself completes — this error is in post-training cleanup.

**Fix:** Patch `engine.py` to fall back to `shutil.copy2` on `OSError` (applied by `patch_otx_windows.py`):
```python
try:
    best_checkpoint_symlink.symlink_to(self.checkpoint)
except OSError:
    import shutil
    shutil.copy2(self.checkpoint, best_checkpoint_symlink)
```

---

### Issue 5 — `OSError: [WinError 1314]` in `cli.py` (`.latest` directory symlink)

**Error:**
```
OSError: [WinError 1314] ...'.latest\train'
```

**Root cause:** Same as Issue 4. The CLI creates a `.latest/train` symlink.

**Fix:** Patch `cli.py` to fall back to `shutil.copytree` (applied by `patch_otx_windows.py`):
```python
try:
    cache_dir.symlink_to(...)
except OSError:
    import shutil
    if work_dir.exists():
        shutil.copytree(work_dir, cache_dir, dirs_exist_ok=True)
```

Both patches are applied automatically by `patch_otx_windows.py`. Re-run it whenever you recreate the venv.

---

### Issue 6 — Training hangs with `num_workers > 0`

**Symptom:** Training freezes after the model summary, no progress.

**Root cause:** Python's `multiprocessing` uses `spawn` on Windows. DataLoader workers deadlock when importing OTX/CUDA modules before the main process is ready.

**Fix:** Always use `num_workers=0` on Windows:
```bash
otx train ... --data.train_subset.num_workers 0 --data.val_subset.num_workers 0
```
Or in Python:
```python
engine.datamodule.train_subset.num_workers = 0
engine.datamodule.val_subset.num_workers = 0
engine.datamodule.test_subset.num_workers = 0
```

---

## Running training

### Option A — CLI (recommended)

```bash
bash train_cli.sh                          # 3 epochs, batch 4, synthetic data
bash train_cli.sh --epochs 100
bash train_cli.sh --data-root path/to/data --epochs 50
```

The script uses the full RTMDet recipe YAML with production-grade augmentations.

### Option B — Python API (train only)

```bash
PYTHONUTF8=1 uv run python train_api.py
```

### Option C — Python API (train + eval + visualize)

```bash
PYTHONUTF8=1 uv run python run.py          # synthetic data
PYTHONUTF8=1 uv run python run_weed.py    # weed dataset (requires data/weed_seg/)
```

---

## Prediction, evaluation, and visualization

`eval_weed.py` runs the full post-training pipeline on the weed test set using an existing checkpoint:

```bash
PYTHONUTF8=1 uv run python eval_weed.py
```

**What it does:**
1. Finds the latest checkpoint under `outputs/weed_run/`
2. Runs `engine.predict()` on the test set
3. Computes mask mAP50-95 using `supervision.metrics.MeanAveragePrecision`
4. Saves side-by-side annotated images to `outputs/weed_run/predictions/`
5. Runs a single-image prediction demo

**Results on weed dataset** (RTMDet-Inst-Tiny, 50 epochs):

| Metric | Value |
|--------|-------|
| mAP50-95 (supervision) | 0.340 |
| mAP50 (supervision) | 0.450 |
| mAP50 (OTX internal / pycocotools) | 0.391 |

The difference between supervision and pycocotools mAP50 is expected — they use different class-averaging methods. Both correctly reflect the model's performance.

To cross-check using OTX's internal metric (identical to pycocotools):
```bash
PYTHONUTF8=1 uv run python test_otx_metric.py
```

---

## Gotcha — Datumaro dataset ordering

**When matching `engine.predict()` outputs to ground-truth, do not sort COCO images alphabetically.**

Datumaro (OTX's internal data library) builds its item dict by iterating the JSON `images` array via `pop()`, which reverses the array before insertion. Since Python dicts preserve insertion order, Datumaro's iteration order is the **reverse of the JSON array** — neither alphabetical nor by image ID.

`engine.predict()` returns results in this same reversed order. If you sort the GT alphabetically, every prediction is matched against the wrong image, giving near-zero external mAP even when OTX's internal `engine.test()` reports mAP50 ≈ 0.39. The problem is most visible when images have different sizes (a mixed dataset where a 568×568 prediction is compared against a 416×416 GT mask gives near-zero IoU).

**The fix** — read the actual ordering from the engine's Datumaro dataset at runtime (`map_utils.get_datumaro_ordered_image_ids`):

```python
# Wrong — alphabetical sort does not match Datumaro's order
sorted_imgs = sorted(coco["images"], key=lambda img: img["file_name"])

# Correct — derive ordering from the engine itself
image_ids = get_datumaro_ordered_image_ids(engine, test_ann)
gt_detections, img_meta = load_coco_gt(test_ann, image_ids)
```

This is implemented in `map_utils.py` and used by all scripts in this repo.

---

## Using a real dataset

OTX expects [COCO instance segmentation format](https://cocodataset.org/#format-data):

```
your_dataset/
├── annotations/
│   ├── instances_train.json
│   └── instances_val.json
│   └── instances_test.json    (optional, needed for eval_weed.py)
└── images/
    ├── train/
    ├── val/
    └── test/
```

```bash
bash train_cli.sh --data-root your_dataset --epochs 100
```

### Weed detection dataset (Roboflow)

1. Export the dataset from Roboflow in **COCO Segmentation** format
2. Unzip into `data/weed detection.coco-segmentation/`
3. Run the preparation script:

```bash
PYTHONUTF8=1 uv run python prepare_weed_dataset.py
```

This fixes duplicate categories (Roboflow sometimes exports the same class twice with different IDs), drops unannotated images (OTX crashes during validation if there are images with no GT), and produces the OTX-compatible split at `data/weed_seg/`.

Then train:
```bash
bash train_cli.sh --data-root data/weed_seg --epochs 50
PYTHONUTF8=1 uv run python eval_weed.py
```

### Small COCO real-data test (person/cat/dog)

```bash
uv run python get_real_data.py    # downloads ~60 images, ~30-60 MB
bash train_cli.sh --data-root data/coco_real --epochs 10
```

---

## Output structure

```
outputs/
└── weed_run/
    ├── checkpoints/
    │   └── epoch_050.ckpt
    ├── best_checkpoint.ckpt   # copy of best checkpoint (patched from symlink)
    └── predictions/
        ├── test_IMG-*.jpg     # side-by-side original vs annotated
        └── single_image_demo.jpg
```

---

## Available models

```bash
uv run otx find --task INSTANCE_SEGMENTATION
```

| Model | Recipe file | Notes |
|-------|------------|-------|
| RTMDet-Inst-Tiny | `rtmdet_inst_tiny.yaml` | **Fastest** — used in this guide |
| MaskRCNN-R50 | `maskrcnn_r50.yaml` | Default when using `--task` auto-config |
| MaskRCNN-EfficientNetB2b | `maskrcnn_efficientnetb2b.yaml` | Lighter backbone |
| MaskRCNN-SwinT | `maskrcnn_swint.yaml` | Transformer backbone, highest accuracy |

Change the `--config` path in `train_cli.sh` to switch models.

---

## Reproducing on a new machine — checklist

```
[ ] Install uv        pip install uv  OR  winget install astral-sh.uv
[ ] Install NVIDIA driver with CUDA 12.x support
[ ] git clone <this-repo> && cd otxtrain
[ ] bash train_cli.sh   ← handles everything from here
```

Manual steps (if not using `train_cli.sh`):
```bash
uv venv
uv sync                                      # ~15-20 min first time (3.5 GB torch)
uv run python patch_otx_windows.py          # apply Windows symlink fixes
uv run python make_dataset.py               # generate synthetic COCO dataset
PYTHONUTF8=1 uv run otx train \
    --config .venv/Lib/site-packages/otx/recipe/instance_segmentation/rtmdet_inst_tiny.yaml \
    --data_root data/coco_seg \
    --max_epochs 3 \
    --data.train_subset.num_workers 0 \
    --data.val_subset.num_workers 0 \
    --data.train_subset.batch_size 4 \
    --work_dir outputs/manual_run
```
