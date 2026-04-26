"""
run_weed.py — Train on the weed dataset, then predict, evaluate, and visualize.

Usage:
    PYTHONUTF8=1 uv run python run_weed.py
"""

import os
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("PYTHONUTF8", "1")

import otx
from otx.backend.native.engine import OTXEngine

from map_utils import (
    annotate_image, compute_map_supervision, get_datumaro_ordered_image_ids,
    load_coco_gt, otx_batch_to_sv,
)

RECIPE     = Path(otx.__file__).parent / "recipe/instance_segmentation/rtmdet_inst_tiny.yaml"
DATA_ROOT  = Path("data/weed_seg")
WORK_DIR   = Path("outputs/weed_run")
VIZ_OUT    = WORK_DIR / "predictions"
MAX_EPOCHS = 50


def main():
    VIZ_OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PHASE 1: TRAINING")
    print("=" * 60)

    engine = OTXEngine(model=RECIPE, data=DATA_ROOT, work_dir=str(WORK_DIR))
    engine.datamodule.train_subset.num_workers = 0
    engine.datamodule.val_subset.num_workers   = 0
    engine.datamodule.test_subset.num_workers  = 0

    label_names = engine.datamodule.label_info.label_names
    print(f"Classes: {label_names}")
    print(f"Model:   {engine.model.__class__.__name__}")
    print(f"Epochs:  {MAX_EPOCHS}\n")

    engine.train(max_epochs=MAX_EPOCHS)
    checkpoint = Path(engine.checkpoint)
    print(f"\nBest checkpoint: {checkpoint}")

    print("\n" + "=" * 60)
    print("PHASE 2: PREDICTION & EVALUATION")
    print("=" * 60)

    # GT must be in Datumaro's iteration order — see map_utils for details
    test_ann = DATA_ROOT / "annotations" / "instances_test.json"
    image_ids = get_datumaro_ordered_image_ids(engine, test_ann)
    gt_detections, img_meta = load_coco_gt(test_ann, image_ids)
    print(f"Test images: {len(image_ids)}")

    batches = engine.predict(checkpoint=checkpoint)
    pred_detections = [det for b in batches for det in otx_batch_to_sv(b)]

    result = compute_map_supervision(pred_detections, gt_detections)
    print(f"\nmAP50-95: {result['map50_95']:.4f}")
    print(f"mAP50:    {result['map50']:.4f}")
    print(f"mAP75:    {result['map75']:.4f}")

    print("\n" + "=" * 60)
    print("PHASE 3: VISUALIZATION")
    print("=" * 60)

    saved = 0
    for img_id, pred_det in zip(image_ids[:20], pred_detections[:20]):
        meta = img_meta[img_id]
        img_path = DATA_ROOT / "images" / "test" / meta["file_name"]
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        annotated = annotate_image(image, pred_det, label_names)
        cv2.imwrite(str(VIZ_OUT / f"test_{meta['file_name']}"),
                    np.concatenate([image, annotated], axis=1))
        saved += 1
    print(f"Saved {saved} annotated images to {VIZ_OUT}/")

    print("\nDone.")


if __name__ == "__main__":
    main()
