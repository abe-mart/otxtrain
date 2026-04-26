"""
test_otx_metric.py — Run OTX's internal test evaluation on the weed test set.
This uses OTX's own pycocotools-based metric, giving the authoritative test mAP.
"""
import os
os.environ.setdefault("PYTHONUTF8", "1")
from pathlib import Path

import otx
from otx.backend.native.engine import OTXEngine

RECIPE    = Path(otx.__file__).parent / "recipe/instance_segmentation/rtmdet_inst_tiny.yaml"
DATA_ROOT = Path("data/weed_seg")
WORK_DIR  = Path("outputs/weed_run")


def find_checkpoint(work_dir):
    for pat in ["best_checkpoint.ckpt", "checkpoints/epoch_*.ckpt"]:
        hits = sorted(work_dir.glob(pat), key=lambda p: p.stat().st_mtime)
        if hits:
            return hits[-1]
    raise FileNotFoundError

def main():
    checkpoint = find_checkpoint(WORK_DIR)
    print(f"Checkpoint: {checkpoint}")

    engine = OTXEngine(model=RECIPE, data=DATA_ROOT, work_dir=str(WORK_DIR))
    engine.datamodule.train_subset.num_workers = 0
    engine.datamodule.val_subset.num_workers   = 0
    engine.datamodule.test_subset.num_workers  = 0

    print(f"Classes: {engine.datamodule.label_info.label_names}")
    print(f"Test images: {len(list(engine.datamodule.subsets.get('test', [])))} (approx)")

    print("\nRunning OTX test evaluation ...")
    metrics = engine.test(checkpoint=checkpoint)
    print(f"\nOTX test metrics: {metrics}")


if __name__ == "__main__":
    main()
