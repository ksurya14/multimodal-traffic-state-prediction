"""
data/bdd_weather_loader.py
===========================
Loads the BDD100K Weather Classification dataset from Kaggle:
  kaggle.com/datasets/marquis03/bdd100k-weather-classification

Expected folder structure after download + unzip:
  bdd_weather/
    train/
      clear/       *.jpg
      foggy/       *.jpg
      overcast/    *.jpg
      partly cloudy/ *.jpg
      rainy/       *.jpg
      snowy/       *.jpg
      unknown/     *.jpg   (skipped)
    val/
      (same subfolders)
    test/
      (same subfolders)

How it works:
  1. Walk each weather subfolder
  2. Run YOLOv8 on each image → bounding boxes
  3. Compute density features from boxes (same function as UA-DETRAC loader)
  4. Assign weather label from folder name
  5. Assign congestion label from vehicle count
  6. Save bdd_features.parquet

Usage:
  python data/bdd_weather_loader.py \
      --bdd_dir  "C:/path/to/bdd_weather" \
      --processed_dir dataset/processed \
      --max_per_class 5000
"""

import argparse
import math
import json
import time
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm

# ── Weather folder → internal label ──────────────────────────────────────────
FOLDER_TO_WEATHER = {
    "clear":        "sunny",
    "foggy":        "foggy",
    "overcast":     "cloudy",
    "partly cloudy":"cloudy",
    "rainy":        "rainy",
    "snowy":        "snowy",
    "unknown":      None,          # skip
}

# ── Class weights (same as detrac_loader) ────────────────────────────────────
CLASS_WEIGHTS = {"car": 1.0, "motorcycle": 0.5, "bus": 2.5, "truck": 2.0}

# YOLO COCO class IDs → our vehicle classes
YOLO_VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def count_to_label(count, free_max=5, mod_max=15):
    if count <= free_max:  return "Free"
    if count <= mod_max:   return "Moderate"
    return "Congested"


# ── Density features (identical to detrac_loader) ────────────────────────────

def compute_density_features(boxes, classes,
                               img_w=1280, img_h=720,
                               out_h=128, out_w=128, sigma=15):
    """
    boxes   : list of [x, y, w, h] in pixel coords (x,y = top-left)
    classes : list of str class names
    Returns 7-dim feature vector.
    """
    sx, sy = out_w / img_w, out_h / img_h
    dm = np.zeros((out_h, out_w), dtype=np.float32)
    wc = 0.0

    for box, cls in zip(boxes, classes):
        x, y, w, h = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        cw  = CLASS_WEIGHTS.get(cls, 1.0)
        wc += cw
        cx  = (x + w / 2) * sx
        cy  = (y + h / 2) * sy
        amp = (w * h) / (img_w * img_h) * cw
        r   = int(3 * sigma)
        x0, x1 = max(0, int(cx) - r), min(out_w, int(cx) + r + 1)
        y0, y1 = max(0, int(cy) - r), min(out_h, int(cy) + r + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        xx, yy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        dm[y0:y1, x0:x1] += amp * np.exp(
            -((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))

    if dm.max() > 0:
        dm /= dm.max()

    peak = float(dm.max())
    mean = float(dm.mean())
    std  = float(dm.std())
    thr  = 0.5 * peak
    hdr  = float(np.mean(dm > thr))

    flat = dm.flatten()
    nz   = flat[flat > 1e-8]
    ent  = float(-np.sum((nz / nz.sum()) * np.log(nz / nz.sum() + 1e-10))) \
           if len(nz) > 0 else 0.0

    return np.array([peak, mean, std, hdr, ent,
                     len(boxes) / 50.0,
                     wc / 100.0], dtype=np.float32)


# ── YOLO detection ────────────────────────────────────────────────────────────

def load_yolo():
    """Load YOLOv8m model (cached after first call)."""
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8m.pt")
        print("  ✓ YOLOv8m loaded")
        return model
    except ImportError:
        raise ImportError("ultralytics not installed. Run: pip install ultralytics")


def detect_vehicles(yolo_model, img_path: Path, conf=0.25):
    """
    Run YOLO on one image.
    Returns (boxes, classes) where boxes = [[x,y,w,h], ...] in pixel coords.
    """
    import cv2
    img = cv2.imread(str(img_path))
    if img is None:
        return [], []

    ih, iw = img.shape[:2]
    results = yolo_model(img, conf=conf, iou=0.45, verbose=False)

    boxes, classes = [], []
    for box in results[0].boxes:
        cls_id = int(box.cls.item())
        if cls_id not in YOLO_VEHICLE_CLASSES:
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        bw, bh = x2 - x1, y2 - y1
        area_frac = (bw * bh) / (iw * ih)
        aspect    = bw / max(bh, 1)

        # Geometric FP filter (same as dashboard)
        if area_frac > 0.12:  continue   # too large
        if aspect < 0.25:     continue   # pole / thin object
        if (y1 / ih) < 0.35 and area_frac > 0.04:
            continue                      # sky object

        boxes.append([x1, y1, bw, bh])
        classes.append(YOLO_VEHICLE_CLASSES[cls_id])

    return boxes, classes


# ── Main processing function ──────────────────────────────────────────────────

def build_bdd_features(bdd_dir: Path,
                        processed_dir: Path,
                        max_per_class: int = 5000,
                        conf: float = 0.25,
                        free_max: int = 5,
                        mod_max:  int = 15,
                        seed: int = 42,
                        splits: list = None):
    """
    Walk BDD weather folders, run YOLO, compute features, save parquet.

    Parameters
    ----------
    bdd_dir       : root folder containing train/ val/ test/ subfolders
    processed_dir : where to save bdd_features.parquet
    max_per_class : max images per (split, weather) to keep (for speed)
    conf          : YOLO confidence threshold
    splits        : which splits to process, default ['train','val']
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits = splits or ["train", "val"]

    yolo = load_yolo()

    all_records = []
    rng = np.random.default_rng(seed)

    for split in splits:
        split_dir = bdd_dir / split
        if not split_dir.exists():
            print(f"  ⚠ Split folder not found: {split_dir} — skipping")
            continue

        print(f"\n  Processing split: {split}")

        for weather_folder in sorted(split_dir.iterdir()):
            if not weather_folder.is_dir():
                continue

            folder_name = weather_folder.name.lower()
            weather_label = FOLDER_TO_WEATHER.get(folder_name)
            if weather_label is None:
                print(f"    Skipping folder: {weather_folder.name}")
                continue

            # Collect image paths
            img_paths = list(weather_folder.glob("*.jpg")) + \
                        list(weather_folder.glob("*.png")) + \
                        list(weather_folder.glob("*.jpeg"))

            if not img_paths:
                print(f"    No images in {weather_folder}")
                continue

            # Subsample if too many
            if len(img_paths) > max_per_class:
                indices   = rng.choice(len(img_paths), max_per_class, replace=False)
                img_paths = [img_paths[i] for i in indices]

            print(f"    {weather_label:10s} ({folder_name}) → {len(img_paths):,} images")

            for img_path in tqdm(img_paths,
                                  desc=f"    {weather_label}",
                                  leave=False):
                try:
                    boxes, classes = detect_vehicles(yolo, img_path, conf=conf)
                except Exception as e:
                    continue

                vehicle_count = len(boxes)
                feats = compute_density_features(boxes, classes)

                # Time proxy: BDD is dashcam/real-world, use noon as default
                hour  = 12.0
                t_sin = math.sin(2 * math.pi * hour / 24)
                t_cos = math.cos(2 * math.pi * hour / 24)

                all_records.append({
                    "sequence":         f"bdd_{weather_label}_{img_path.stem}",
                    "frame":            0,
                    "weather":          weather_label,
                    "scene_type":       "urban",     # BDD is mostly urban/highway
                    "vehicle_count":    vehicle_count,
                    "congestion_label": count_to_label(vehicle_count, free_max, mod_max),
                    "image_path":       str(img_path),
                    "boxes_json":       json.dumps(boxes),
                    "classes_json":     json.dumps(classes),
                    "hour":             round(hour, 3),
                    "time_sin":         round(t_sin, 6),
                    "time_cos":         round(t_cos, 6),
                    "feat_peak":        float(feats[0]),
                    "feat_mean":        float(feats[1]),
                    "feat_std":         float(feats[2]),
                    "feat_hdr":         float(feats[3]),
                    "feat_entropy":     float(feats[4]),
                    "feat_vc":          float(feats[5]),
                    "feat_wc":          float(feats[6]),
                    "split":            split,
                    "source":           "bdd100k",
                })

    if not all_records:
        raise RuntimeError("No records processed. Check bdd_dir path.")

    df = pd.DataFrame(all_records)

    out_path = processed_dir / "bdd_features.parquet"
    df.to_parquet(out_path, index=False)

    print(f"\n  ✓ BDD100K features saved → {out_path}")
    print(f"  Total frames : {len(df):,}")
    print(f"\n  Weather distribution:")
    wc = df.groupby(["split", "weather"])["frame"].count().unstack(fill_value=0)
    print(wc.to_string())
    print(f"\n  Label distribution:")
    lc = df.groupby(["split", "congestion_label"])["frame"].count().unstack(fill_value=0)
    print(lc.to_string())

    return df


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build BDD100K weather features")
    parser.add_argument("--bdd_dir",       required=True,
                        help="Root of BDD100K weather classification dataset (contains train/val/test)")
    parser.add_argument("--processed_dir", default="dataset/processed",
                        help="Where to save bdd_features.parquet")
    parser.add_argument("--max_per_class", default=5000, type=int,
                        help="Max images per (split, weather) folder")
    parser.add_argument("--conf",          default=0.25, type=float,
                        help="YOLO confidence threshold")
    parser.add_argument("--free_max",      default=5,  type=int)
    parser.add_argument("--mod_max",       default=15, type=int)
    parser.add_argument("--splits",        nargs="+", default=["train", "val"],
                        choices=["train", "val", "test"])
    args = parser.parse_args()

    bdd_dir       = Path(args.bdd_dir)
    processed_dir = Path(args.processed_dir)

    if not bdd_dir.exists():
        raise FileNotFoundError(
            f"\nBDD directory not found: {bdd_dir.resolve()}\n"
            f"Download from: https://www.kaggle.com/datasets/marquis03/bdd100k-weather-classification\n"
            f"Then unzip and pass the root folder as --bdd_dir\n"
        )

    print(f"\nBDD100K Weather Feature Builder")
    print(f"  BDD dir       : {bdd_dir.resolve()}")
    print(f"  Output dir    : {processed_dir.resolve()}")
    print(f"  Max per class : {args.max_per_class}")
    print(f"  Splits        : {args.splits}")

    build_bdd_features(
        bdd_dir       = bdd_dir,
        processed_dir = processed_dir,
        max_per_class = args.max_per_class,
        conf          = args.conf,
        free_max      = args.free_max,
        mod_max       = args.mod_max,
        splits        = args.splits,
    )