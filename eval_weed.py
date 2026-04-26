"""
eval_weed.py — Predict, evaluate, and visualize on the weed dataset using an
existing checkpoint (does not train).

Usage:
    PYTHONUTF8=1 uv run python eval_weed.py
"""

import json
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("PYTHONUTF8", "1")

import otx
import supervision as sv
from otx.backend.native.engine import OTXEngine
from otx.config.data import SamplerConfig, SubsetConfig
from otx.data.module import OTXDataModule
from otx.types import OTXTaskType

from map_utils import (
    annotate_image, compute_map_supervision, get_datumaro_ordered_image_ids,
    load_coco_gt, otx_batch_to_sv, resize_detections,
)

RECIPE    = Path(otx.__file__).parent / "recipe/instance_segmentation/rtmdet_inst_tiny.yaml"
DATA_ROOT = Path("data/weed_seg")
WORK_DIR  = Path("outputs/weed_run")
VIZ_OUT   = WORK_DIR / "predictions"


def find_checkpoint(work_dir: Path) -> Path:
    for pat in ["best_checkpoint.ckpt", "checkpoints/epoch_*.ckpt"]:
        hits = sorted(work_dir.glob(pat), key=lambda p: p.stat().st_mtime)
        if hits:
            return hits[-1]
    raise FileNotFoundError(f"No checkpoint found under {work_dir}")


def predict_single_image(engine: OTXEngine, img_path: Path, checkpoint: Path) -> sv.Detections:
    """Predict on one image by wrapping it in a temporary single-image COCO dataset."""
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        (tmp / "images" / "test").mkdir(parents=True)
        shutil.copy(img_path, tmp / "images" / "test" / img_path.name)
        cats = [{"id": i + 1, "name": n}
                for i, n in enumerate(engine.datamodule.label_info.label_names)]
        coco = {
            "info": {}, "licenses": [],
            "images": [{"id": 1, "file_name": img_path.name, "width": w, "height": h}],
            "annotations": [], "categories": cats,
        }
        (tmp / "annotations").mkdir()
        with open(tmp / "annotations" / "instances_test.json", "w") as f:
            json.dump(coco, f)
        sampler = SamplerConfig(class_path="torch.utils.data.SequentialSampler")
        test_cfg = SubsetConfig(subset_name="test", batch_size=1, num_workers=0,
                                transforms=engine.datamodule.val_subset.transforms,
                                sampler=sampler)
        single_dm = OTXDataModule(
            task=OTXTaskType.INSTANCE_SEGMENTATION, data_format="coco_instances",
            data_root=str(tmp), train_subset=test_cfg, val_subset=test_cfg,
            test_subset=test_cfg, include_polygons=True,
            input_size=engine.datamodule.input_size,
        )
        batches = engine.predict(checkpoint=checkpoint, datamodule=single_dm)
    dets = [d for b in batches for d in otx_batch_to_sv(b)]
    return dets[0] if dets else sv.Detections.empty()


def main():
    VIZ_OUT.mkdir(parents=True, exist_ok=True)

    checkpoint = find_checkpoint(WORK_DIR)
    print(f"Checkpoint: {checkpoint}")

    engine = OTXEngine(model=RECIPE, data=DATA_ROOT, work_dir=str(WORK_DIR))
    engine.datamodule.train_subset.num_workers = 0
    engine.datamodule.val_subset.num_workers   = 0
    engine.datamodule.test_subset.num_workers  = 0

    label_names = engine.datamodule.label_info.label_names
    print(f"Classes: {label_names}")

    # GT must be loaded in Datumaro's iteration order — see map_utils for details
    test_ann = DATA_ROOT / "annotations" / "instances_test.json"
    image_ids = get_datumaro_ordered_image_ids(engine, test_ann)
    gt_detections, img_meta = load_coco_gt(test_ann, image_ids)
    print(f"Test images: {len(image_ids)}")

    print("Running prediction ...")
    batches = engine.predict(checkpoint=checkpoint)
    pred_detections = [d for b in batches for d in otx_batch_to_sv(b)]
    print(f"  Got {len(pred_detections)} results")

    if len(pred_detections) != len(gt_detections):
        print(f"  WARNING: {len(pred_detections)} preds vs {len(gt_detections)} GT")

    print("Computing mAP50-95 ...")
    result = compute_map_supervision(pred_detections, gt_detections)
    print(f"\nmAP50-95: {result['map50_95']:.4f}")
    print(f"mAP50:    {result['map50']:.4f}")
    print(f"mAP75:    {result['map75']:.4f}")

    print(f"\nSaving annotated images to {VIZ_OUT}/")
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
    print(f"  Saved {saved} images.")

    # Single-image demo
    first_path = DATA_ROOT / "images" / "test" / img_meta[image_ids[0]]["file_name"]
    single_det = predict_single_image(engine, first_path, checkpoint)
    image = cv2.imread(str(first_path))
    cv2.imwrite(str(VIZ_OUT / "single_image_demo.jpg"),
                annotate_image(image, single_det, label_names))
    print(f"Single-image demo: {len(single_det)} object(s) → {VIZ_OUT}/single_image_demo.jpg")

    print("\nDone.")


if __name__ == "__main__":
    main()
