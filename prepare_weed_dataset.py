"""
prepare_weed_dataset.py — Convert the Roboflow weed detection COCO export
into an OTX-compatible train/val/test split.

Input layout (Roboflow COCO segmentation export):
  data/weed detection.coco-segmentation/
    train/
      _annotations.coco.json
      *.jpg  (1096 images)

Output layout (OTX coco_instances format):
  data/weed_seg/
    annotations/
      instances_train.json
      instances_val.json
      instances_test.json
    images/
      train/
      val/
      test/

Also fixes the duplicate category issue in the Roboflow export
(category IDs 0 and 2 are both named "weed").
"""

import json
import random
import shutil
from pathlib import Path

SRC_DIR    = Path("data/weed detection.coco-segmentation/train")
SRC_JSON   = SRC_DIR / "_annotations.coco.json"
DST_ROOT   = Path("data/weed_seg")

TRAIN_FRAC = 0.80
VAL_FRAC   = 0.10
# remaining → test
SEED       = 42


def fix_categories(categories: list[dict]) -> tuple[list[dict], dict[int, int]]:
    """Deduplicate categories and return (clean_cats, old_id→new_id mapping)."""
    seen_names: dict[str, int] = {}
    id_remap: dict[int, int] = {}
    clean: list[dict] = []
    next_id = 1  # OTX expects 1-indexed categories

    for cat in sorted(categories, key=lambda c: c["id"]):
        name = cat["name"].strip().lower()
        if name in seen_names:
            id_remap[cat["id"]] = seen_names[name]
        else:
            seen_names[name] = next_id
            id_remap[cat["id"]] = next_id
            clean.append({"id": next_id, "name": cat["name"].strip(), "supercategory": "none"})
            next_id += 1

    return clean, id_remap


def split_indices(n: int, train_frac: float, val_frac: float, seed: int):
    idx = list(range(n))
    random.seed(seed)
    random.shuffle(idx)
    n_train = max(1, int(n * train_frac))
    n_val   = max(1, int(n * val_frac))
    return (
        idx[:n_train],
        idx[n_train:n_train + n_val],
        idx[n_train + n_val:],
    )


def sanitize_ann(ann: dict, id_remap: dict[int, int]) -> dict:
    """Fix Roboflow's mixed int/string bbox values and coerce all numerics."""
    a = dict(ann)
    a["category_id"] = id_remap[a["category_id"]]
    # bbox: [x, y, w, h] — some values exported as strings by Roboflow
    if "bbox" in a:
        a["bbox"] = [float(v) for v in a["bbox"]]
    # segmentation polygon points may also be strings
    if "segmentation" in a and isinstance(a["segmentation"], list):
        a["segmentation"] = [
            [float(v) for v in seg] if isinstance(seg, list) else seg
            for seg in a["segmentation"]
        ]
    if "area" in a:
        a["area"] = float(a["area"])
    return a


def build_subset(
    images: list[dict],
    annotations: list[dict],
    categories: list[dict],
    img_indices: list[int],
    id_remap: dict[int, int],
) -> dict:
    # Sort by filename stem for deterministic output ordering.
    subset_imgs = sorted([images[i] for i in img_indices],
                         key=lambda img: img["file_name"].rsplit(".", 1)[0])
    subset_ids  = {img["id"] for img in subset_imgs}
    subset_anns = [
        sanitize_ann(a, id_remap)
        for a in annotations
        if a["image_id"] in subset_ids
    ]
    return {
        "info": {"description": "Weed Detection dataset (Roboflow)"},
        "licenses": [],
        "images": subset_imgs,
        "annotations": subset_anns,
        "categories": categories,
    }


def main():
    print(f"Reading {SRC_JSON} ...")
    with open(SRC_JSON, encoding="utf-8") as f:
        coco = json.load(f)

    images      = coco["images"]
    annotations = coco["annotations"]
    categories  = coco["categories"]

    print(f"  {len(images)} images, {len(annotations)} annotations, "
          f"{len(categories)} raw categories")

    # ── Fix categories ────────────────────────────────────────────────────────
    clean_cats, id_remap = fix_categories(categories)
    print(f"  Clean categories: {[c['name'] for c in clean_cats]} "
          f"(id_remap: {id_remap})")

    # ── Drop images with no annotations (OTX crashes on empty GT during val) ──
    ann_img_ids = {a["image_id"] for a in annotations}
    images_with_anns = [img for img in images if img["id"] in ann_img_ids]
    n_dropped = len(images) - len(images_with_anns)
    if n_dropped:
        print(f"  Dropped {n_dropped} images with no annotations.")
    images = images_with_anns

    # ── Split images ──────────────────────────────────────────────────────────
    train_idx, val_idx, test_idx = split_indices(
        len(images), TRAIN_FRAC, VAL_FRAC, SEED
    )
    print(f"  Split: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")

    subsets = {
        "train": build_subset(images, annotations, clean_cats, train_idx, id_remap),
        "val":   build_subset(images, annotations, clean_cats, val_idx,   id_remap),
        "test":  build_subset(images, annotations, clean_cats, test_idx,  id_remap),
    }

    # ── Copy images + write annotation JSONs ──────────────────────────────────
    ann_dir = DST_ROOT / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    for name, subset in subsets.items():
        img_dir = DST_ROOT / "images" / name
        img_dir.mkdir(parents=True, exist_ok=True)

        ann_path = ann_dir / f"instances_{name}.json"
        with open(ann_path, "w", encoding="utf-8") as f:
            json.dump(subset, f)

        n_copied = 0
        for img_meta in subset["images"]:
            src = SRC_DIR / img_meta["file_name"]
            dst = img_dir / img_meta["file_name"]
            if dst.exists():
                n_copied += 1
                continue
            if src.exists():
                shutil.copy2(src, dst)
                n_copied += 1
            else:
                print(f"  WARNING: source image not found: {src}")

        print(f"  {name}: {n_copied}/{len(subset['images'])} images copied → "
              f"{img_dir}, {len(subset['annotations'])} annotations → {ann_path}")

    print(f"\nDone. Dataset at {DST_ROOT.resolve()}")


if __name__ == "__main__":
    main()
