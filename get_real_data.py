"""
get_real_data.py — Download a small COCO 2017 val subset for real-data testing.

Downloads ~50 images across 3 categories (person, cat, dog) from the official
COCO CDN and saves them in OTX-compatible COCO-format layout:

  data/coco_real/
    annotations/
      instances_train.json   (80% of downloaded images)
      instances_val.json     (10%)
      instances_test.json    (10%)
    images/
      train/
      val/
      test/

Total download: ~30–60 MB (50 images + annotations JSON from 241 MB zip,
extracted on the fly without saving the zip).

Usage:
    uv run python get_real_data.py
"""

import io
import json
import os
import random
import urllib.request
import zipfile
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
OUTPUT_ROOT   = Path("data/coco_real")
N_IMAGES      = 60          # total images to download (train+val+test)
CATEGORIES    = {"person": 1, "cat": 17, "dog": 18}   # COCO category IDs
SEED          = 42

COCO_ANN_URL  = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG_URL  = "http://images.cocodataset.org/val2017/{:012d}.jpg"


def download_annotations_json() -> dict:
    """Stream the annotations zip and extract only instances_val2017.json."""
    print("Downloading COCO 2017 val annotations zip (~241 MB)...")
    print("(This is a one-time download; only the instances JSON is extracted.)")
    with urllib.request.urlopen(COCO_ANN_URL) as resp:
        data = resp.read()
    print("  Extracting instances_val2017.json ...")
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        with zf.open("annotations/instances_val2017.json") as f:
            return json.load(f)


def filter_coco(coco: dict, target_cat_ids: set[int], max_images: int) -> dict:
    """Keep only images that have at least one annotation from target categories."""
    cat_ids = target_cat_ids

    # Filter annotations to target categories
    anns = [a for a in coco["annotations"] if a["category_id"] in cat_ids]
    img_ids_with_ann = sorted({a["image_id"] for a in anns})

    random.seed(SEED)
    random.shuffle(img_ids_with_ann)
    chosen_ids = set(img_ids_with_ann[:max_images])

    filtered_imgs = [img for img in coco["images"] if img["id"] in chosen_ids]
    filtered_anns = [a for a in anns if a["image_id"] in chosen_ids]

    # Remap categories to only include our target ones, keeping original IDs
    orig_cats = {c["id"]: c for c in coco["categories"]}
    kept_cats = [orig_cats[cid] for cid in sorted(cat_ids) if cid in orig_cats]

    return {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "images": filtered_imgs,
        "annotations": filtered_anns,
        "categories": kept_cats,
    }


def split_coco(coco: dict, train_frac=0.8, val_frac=0.1) -> tuple[dict, dict, dict]:
    """Split a filtered COCO dict into train / val / test by image."""
    imgs = list(coco["images"])
    random.seed(SEED)
    random.shuffle(imgs)
    n = len(imgs)
    n_train = max(1, int(n * train_frac))
    n_val   = max(1, int(n * val_frac))

    splits = {
        "train": imgs[:n_train],
        "val":   imgs[n_train:n_train + n_val],
        "test":  imgs[n_train + n_val:],
    }
    ann_by_img = {}
    for a in coco["annotations"]:
        ann_by_img.setdefault(a["image_id"], []).append(a)

    results = {}
    for name, split_imgs in splits.items():
        split_ids = {img["id"] for img in split_imgs}
        split_anns = [a for img_id, anns in ann_by_img.items() if img_id in split_ids for a in anns]
        results[name] = {
            "info": coco["info"], "licenses": coco["licenses"],
            "images": split_imgs, "annotations": split_anns,
            "categories": coco["categories"],
        }
    return results["train"], results["val"], results["test"]


def download_images(coco_subset: dict, img_dir: Path, subset_name: str) -> None:
    """Download images listed in a COCO dict into img_dir."""
    img_dir.mkdir(parents=True, exist_ok=True)
    imgs = coco_subset["images"]
    print(f"  Downloading {len(imgs)} {subset_name} images ...")
    for i, meta in enumerate(imgs):
        dest = img_dir / meta["file_name"]
        if dest.exists():
            continue
        url = COCO_IMG_URL.format(meta["id"])
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as e:
            print(f"    WARNING: failed to download {meta['file_name']}: {e}")
        if (i + 1) % 10 == 0:
            print(f"    {i+1}/{len(imgs)}")


def save_json(coco: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(coco, f)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # Check if already downloaded
    meta_path = OUTPUT_ROOT / "annotations" / "instances_train.json"
    if meta_path.exists():
        print(f"Dataset already exists at {OUTPUT_ROOT}. Delete it to re-download.")
        with open(meta_path) as f:
            m = json.load(f)
        print(f"  Train: {len(m['images'])} images, {len(m['annotations'])} annotations")
        return

    cat_ids = set(CATEGORIES.values())

    # ── 1. Download and extract annotations ──────────────────────────────────
    full_coco = download_annotations_json()
    print(f"  Full val2017: {len(full_coco['images'])} images, "
          f"{len(full_coco['annotations'])} annotations")

    # ── 2. Filter to target categories + max images ───────────────────────────
    filtered = filter_coco(full_coco, cat_ids, N_IMAGES)
    print(f"  Filtered: {len(filtered['images'])} images, "
          f"{len(filtered['annotations'])} annotations")

    # ── 3. Split into train / val / test ─────────────────────────────────────
    train_coco, val_coco, test_coco = split_coco(filtered)
    print(f"  Split: train={len(train_coco['images'])}, "
          f"val={len(val_coco['images'])}, test={len(test_coco['images'])}")

    # ── 4. Save annotation JSONs ─────────────────────────────────────────────
    ann_dir = OUTPUT_ROOT / "annotations"
    save_json(train_coco, ann_dir / "instances_train.json")
    save_json(val_coco,   ann_dir / "instances_val.json")
    save_json(test_coco,  ann_dir / "instances_test.json")
    print("  Saved annotation JSONs.")

    # ── 5. Download images ────────────────────────────────────────────────────
    print("\nDownloading images ...")
    download_images(train_coco, OUTPUT_ROOT / "images" / "train", "train")
    download_images(val_coco,   OUTPUT_ROOT / "images" / "val",   "val")
    download_images(test_coco,  OUTPUT_ROOT / "images" / "test",  "test")

    print(f"\nDone. Dataset at {OUTPUT_ROOT.resolve()}")
    cats = {c["id"]: c["name"] for c in train_coco["categories"]}
    print(f"Categories: {cats}")


if __name__ == "__main__":
    main()
