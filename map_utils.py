"""
map_utils.py — Shared helpers for OTX instance segmentation evaluation.

Covers:
  - GT loading from COCO JSON in Datumaro's iteration order
  - OTX batch → supervision Detections conversion
  - Mask / box resizing for variable-size images
  - Visualization (annotated overlays)
  - mAP50-95 computation via supervision (primary) or pycocotools (reference)
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from supervision.metrics import MeanAveragePrecision, MetricTarget


# ── GT loading ────────────────────────────────────────────────────────────────

def polygon_to_mask(flat_poly: list, h: int, w: int) -> np.ndarray:
    pts = np.array([float(v) for v in flat_poly], dtype=np.int32).reshape(-1, 1, 2)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def get_datumaro_ordered_image_ids(engine, ann_path: Path) -> list[int]:
    """Return COCO image IDs in Datumaro's actual iteration order.

    Datumaro's COCO extractor builds its item dict by iterating the JSON
    images array with pop() (i.e. in reverse), so its iteration order is
    the reverse of the JSON images array — NOT alphabetical order.

    engine.predict() produces results in this same order, so GT must be
    aligned to it or every prediction gets matched to the wrong image.
    """
    with open(ann_path) as f:
        coco = json.load(f)
    stem_to_id = {img["file_name"].rsplit(".", 1)[0]: img["id"] for img in coco["images"]}

    test_ds = engine.datamodule.test_dataloader().dataset
    dm_subset = test_ds.dm_subset
    ordered_ids = []
    for i in range(len(dm_subset)):
        item_id = dm_subset[i].id
        img_id = stem_to_id.get(item_id)
        if img_id is not None:
            ordered_ids.append(img_id)
        else:
            print(f"  WARNING: Datumaro item '{item_id}' not in COCO JSON")
    return ordered_ids


def load_coco_gt(ann_path: Path, image_ids: list[int]) -> tuple[list[sv.Detections], dict]:
    """Load GT detections from a COCO JSON in the given image_id order.

    Returns (gt_detections, img_meta) where img_meta maps image_id → {height, width, file_name}.
    Always call get_datumaro_ordered_image_ids() first and pass the result here.
    """
    with open(ann_path) as f:
        coco = json.load(f)
    img_meta = {img["id"]: img for img in coco["images"]}
    anns_by_img: dict[int, list] = {img["id"]: [] for img in coco["images"]}
    for ann in coco["annotations"]:
        anns_by_img[ann["image_id"]].append(ann)

    gt_list: list[sv.Detections] = []
    for img_id in image_ids:
        meta = img_meta[img_id]
        h, w = meta["height"], meta["width"]
        anns = anns_by_img[img_id]
        if not anns:
            gt_list.append(sv.Detections.empty())
            continue
        xyxy, masks, class_ids = [], [], []
        for ann in anns:
            x, y, bw, bh = [float(v) for v in ann["bbox"]]
            xyxy.append([x, y, x + bw, y + bh])
            seg = ann.get("segmentation", [])
            masks.append(
                polygon_to_mask(seg[0], h, w) if seg and seg[0]
                else np.zeros((h, w), dtype=bool)
            )
            class_ids.append(ann["category_id"] - 1)
        gt_list.append(sv.Detections(
            xyxy=np.array(xyxy, dtype=np.float32),
            mask=np.stack(masks),
            class_id=np.array(class_ids, dtype=int),
        ))
    return gt_list, img_meta


# ── OTX → supervision conversion ─────────────────────────────────────────────

def otx_batch_to_sv(batch) -> list[sv.Detections]:
    """Convert one OTXPredBatch into a list of sv.Detections (one per image)."""
    results = []
    for i in range(batch.batch_size):
        bboxes = batch.bboxes[i].cpu().numpy().astype(np.float32)
        masks  = batch.masks[i].cpu().numpy().astype(bool)
        scores = batch.scores[i].cpu().numpy().astype(np.float32)
        labels = batch.labels[i].cpu().numpy().astype(int)
        results.append(
            sv.Detections(xyxy=bboxes, mask=masks, confidence=scores, class_id=labels)
            if len(bboxes) else sv.Detections.empty()
        )
    return results


# ── Mask / box resizing ───────────────────────────────────────────────────────

def resize_detections(detections: sv.Detections, target_h: int, target_w: int) -> sv.Detections:
    """Resize detection masks and scale boxes to (target_h, target_w).

    OTX outputs masks in model-space (e.g. 640×640). Call this to bring them
    into the original image coordinate space before visualization or mAP.
    """
    if detections.mask is None or len(detections) == 0:
        return detections
    mask_h, mask_w = detections.mask.shape[1], detections.mask.shape[2]
    if (mask_h, mask_w) == (target_h, target_w):
        return detections
    resized = np.stack([
        cv2.resize(m.astype(np.uint8), (target_w, target_h),
                   interpolation=cv2.INTER_NEAREST).astype(bool)
        for m in detections.mask
    ])
    sx, sy = target_w / mask_w, target_h / mask_h
    new_xyxy = detections.xyxy.copy()
    new_xyxy[:, [0, 2]] *= sx
    new_xyxy[:, [1, 3]] *= sy
    return sv.Detections(xyxy=new_xyxy, mask=resized,
                         confidence=detections.confidence, class_id=detections.class_id)


# ── Visualization ─────────────────────────────────────────────────────────────

def annotate_image(image: np.ndarray, detections: sv.Detections,
                   label_names: list[str]) -> np.ndarray:
    """Draw masks, boxes, and labels on image. Resizes detections if needed."""
    img_h, img_w = image.shape[:2]
    detections = resize_detections(detections, img_h, img_w)
    annotated = sv.MaskAnnotator(opacity=0.45).annotate(image.copy(), detections)
    annotated = sv.BoxAnnotator(thickness=2).annotate(annotated, detections)
    if detections.class_id is not None and len(detections.class_id):
        conf = detections.confidence if detections.confidence is not None else [None] * len(detections)
        text = [
            f"{label_names[c]} {s:.2f}" if s is not None else label_names[c]
            for c, s in zip(detections.class_id, conf)
        ]
        annotated = sv.LabelAnnotator(text_scale=0.5, text_thickness=1).annotate(
            annotated, detections, labels=text)
    return annotated


# ── mAP computation ───────────────────────────────────────────────────────────

def compute_map_supervision(
    pred_detections: list[sv.Detections],
    gt_detections: list[sv.Detections],
) -> dict:
    """Compute mask mAP50-95 using supervision's MeanAveragePrecision.

    Pred masks are resized to match each GT image's dimensions, so datasets
    with variable image sizes (different images at different resolutions) are
    handled correctly.

    Returns dict with keys: map50_95, map50, map75.
    """
    metric = MeanAveragePrecision(metric_target=MetricTarget.MASKS)
    for pred, gt in zip(pred_detections, gt_detections):
        if gt.mask is not None and len(gt) > 0:
            gt_h, gt_w = gt.mask.shape[1], gt.mask.shape[2]
            pred = resize_detections(pred, gt_h, gt_w)
        metric.update(predictions=pred, targets=gt)
    result = metric.compute()
    return {
        "map50_95": float(result.map50_95),
        "map50":    float(result.map50),
        "map75":    float(result.map75),
    }


def compute_map_pycocotools(
    pred_detections: list[sv.Detections],
    image_ids: list[int],
    img_meta: dict[int, dict],
    ann_path: Path,
) -> dict:
    """Compute mask mAP50-95 using pycocotools COCOeval (reference implementation).

    Matches OTX's internal metric. Useful for cross-checking supervision results.
    Returns dict with keys: map50_95, map50, map75, map_small, map_medium, map_large.
    """
    import pycocotools.mask as mask_util
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    results = []
    for img_id, det in zip(image_ids, pred_detections):
        if len(det) == 0:
            continue
        meta = img_meta[img_id]
        img_h, img_w = meta["height"], meta["width"]
        for j in range(len(det)):
            mask = det.mask[j] if det.mask is not None else None
            if mask is None:
                continue
            score = float(det.confidence[j]) if det.confidence is not None else 1.0
            label = int(det.class_id[j]) + 1
            mask_h, mask_w = mask.shape
            if (mask_h, mask_w) != (img_h, img_w):
                mask = cv2.resize(mask.astype(np.uint8), (img_w, img_h),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
            rle = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("utf-8")
            results.append({"image_id": img_id, "category_id": label,
                            "segmentation": rle, "score": score})

    if not results:
        return {"map50_95": 0.0, "map50": 0.0, "map75": 0.0}

    coco_gt = COCO(str(ann_path))
    tmp_path = Path("outputs") / "_tmp_coco_results.json"
    tmp_path.parent.mkdir(exist_ok=True)
    with open(tmp_path, "w") as f:
        json.dump(results, f)
    coco_dt = coco_gt.loadRes(str(tmp_path))
    tmp_path.unlink(missing_ok=True)

    evaluator = COCOeval(coco_gt, coco_dt, iouType="segm")
    evaluator.params.imgIds = sorted(image_ids)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    stats = evaluator.stats
    return {
        "map50_95":   float(stats[0]),
        "map50":      float(stats[1]),
        "map75":      float(stats[2]),
        "map_small":  float(stats[3]),
        "map_medium": float(stats[4]),
        "map_large":  float(stats[5]),
    }
