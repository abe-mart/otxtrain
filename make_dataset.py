"""
Generates a minimal synthetic COCO-format instance segmentation dataset
compatible with OTX 2.x (datumaro coco_instances format).

Layout produced:
  data/coco_seg/
    annotations/
      instances_train.json
      instances_val.json
      instances_test.json
    images/
      train/   (16 640x480 images)
      val/     (4 640x480 images)
      test/    (8 640x480 images)
"""

import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DATASET_ROOT = Path("data/coco_seg")
CATEGORIES = [{"id": 1, "name": "object", "supercategory": "none"}]
IMG_W, IMG_H = 640, 480
N_TRAIN, N_VAL, N_TEST = 1000, 200, 10


def make_random_polygon(cx, cy, radius, n_pts=8):
    angles = sorted(random.uniform(0, 2 * np.pi) for _ in range(n_pts))
    pts = [
        (
            cx + random.uniform(0.5, 1.0) * radius * np.cos(a),
            cy + random.uniform(0.5, 1.0) * radius * np.sin(a),
        )
        for a in angles
    ]
    flat = [v for p in pts for v in p]
    xs = flat[0::2]
    ys = flat[1::2]
    return flat, [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def make_subset(subset_name: str, start_id: int, count: int):
    img_dir = DATASET_ROOT / "images" / subset_name
    img_dir.mkdir(parents=True, exist_ok=True)

    images, annotations = [], []
    ann_id = start_id * 100

    for i in range(count):
        img_id = start_id + i
        fname = f"{img_id:04d}.jpg"
        img_path = img_dir / fname

        arr = np.random.randint(60, 200, (IMG_H, IMG_W, 3), dtype=np.uint8)
        pil_img = Image.fromarray(arr)
        draw = ImageDraw.Draw(pil_img)

        n_objects = random.randint(1, 3)
        ann_list = []
        for _ in range(n_objects):
            cx = random.randint(80, IMG_W - 80)
            cy = random.randint(80, IMG_H - 80)
            r = random.randint(40, 80)
            poly, bbox = make_random_polygon(cx, cy, r)
            poly_int = [int(round(v)) for v in poly]
            poly_int[0::2] = [max(0, min(IMG_W, x)) for x in poly_int[0::2]]
            poly_int[1::2] = [max(0, min(IMG_H, y)) for y in poly_int[1::2]]
            draw.polygon(
                list(zip(poly_int[0::2], poly_int[1::2])),
                fill=tuple(random.randint(100, 255) for _ in range(3)),
            )
            area = abs(bbox[2] * bbox[3])
            if area < 100:
                continue
            ann_list.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "segmentation": [poly_int],
                    "bbox": [round(v, 1) for v in bbox],
                    "area": round(area, 1),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        if not ann_list:
            poly = [60, 60, 160, 60, 160, 160, 60, 160]
            ann_list.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "segmentation": [poly],
                    "bbox": [60.0, 60.0, 100.0, 100.0],
                    "area": 10000.0,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        pil_img.save(img_path, "JPEG", quality=90)
        images.append(
            {"id": img_id, "file_name": fname, "width": IMG_W, "height": IMG_H}
        )
        annotations.extend(ann_list)

    coco_dict = {
        "info": {"description": "Synthetic OTX test dataset", "version": "1.0"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": CATEGORIES,
    }
    ann_dir = DATASET_ROOT / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    out_path = ann_dir / f"instances_{subset_name}.json"
    with open(out_path, "w") as f:
        json.dump(coco_dict, f, indent=2)

    print(
        f"  {subset_name}: {count} images, {len(annotations)} annotations -> {out_path}"
    )


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    print(f"Generating synthetic COCO dataset at {DATASET_ROOT.resolve()}...")
    make_subset("train", start_id=1, count=N_TRAIN)
    make_subset("val", start_id=N_TRAIN + 1, count=N_VAL)
    make_subset("test", start_id=N_TRAIN + N_VAL + 1, count=N_TEST)
    print("Done.")
