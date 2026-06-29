"""
data/yolo_feature_extractor.py
==============================
Runs YOLOv8 on actual UA-DETRAC frames and replaces/augments the
GT-annotation-based density features with YOLO-detected ones.

This is separate from detrac_loader.py because:
  1. It's slow (needs GPU / forward passes)
  2. It's optional – training can use GT-annotation features directly
  3. It produces better features at inference time on new images

Usage (after detrac_loader.py has run):
  python data/yolo_feature_extractor.py \
      --parquet ./dataset/processed/features.parquet \
      --output  ./dataset/processed/yolo_features.parquet \
      --model   yolov8m.pt \
      --device  cuda

The output parquet has the same schema as features.parquet but with
YOLO-detected bounding boxes replacing the GT boxes, and recomputed
density features.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

# COCO vehicle class IDs: car=2, motorcycle=3, bus=5, truck=7
COCO_VEHICLE_IDS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
CLASS_WEIGHTS    = {"car": 1.0, "motorcycle": 0.5, "bus": 2.5, "truck": 2.0}


def compute_density_features(boxes, classes, img_w, img_h,
                              out_h=128, out_w=128, sigma=15):
    sx = out_w / img_w; sy = out_h / img_h
    dm = np.zeros((out_h, out_w), dtype=np.float32)
    wc = 0.0
    for box, cls in zip(boxes, classes):
        x, y, w, h = box
        cw = CLASS_WEIGHTS.get(cls, 1.0); wc += cw
        cx = (x + w / 2) * sx; cy = (y + h / 2) * sy
        amp = (w * h) / (img_w * img_h) * cw
        r = int(3 * sigma)
        x0, x1 = max(0, int(cx)-r), min(out_w, int(cx)+r+1)
        y0, y1 = max(0, int(cy)-r), min(out_h, int(cy)+r+1)
        if x0 >= x1 or y0 >= y1: continue
        xx, yy = np.meshgrid(np.arange(x0,x1), np.arange(y0,y1))
        dm[y0:y1, x0:x1] += amp * np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*sigma**2))
    if dm.max() > 0: dm /= dm.max()
    peak = float(dm.max()); mean = float(dm.mean()); std = float(dm.std())
    thr  = 0.5*peak; hdr = float(np.mean(dm > thr))
    flat = dm.flatten(); nz = flat[flat>1e-8]
    ent  = float(-np.sum((nz/nz.sum())*np.log(nz/nz.sum()+1e-10))) if len(nz)>0 else 0.0
    return np.array([peak, mean, std, hdr, ent, len(boxes)/50.0, wc/100.0], dtype=np.float32)


def run_yolo_on_parquet(parquet_path: str, output_path: str,
                        model_name: str = "yolov8m.pt",
                        device: str = "auto",
                        confidence: float = 0.30,
                        iou: float = 0.45,
                        skip_missing: bool = True):
    """
    For every row in the parquet that has a valid image_path,
    run YOLOv8 detection and recompute density features.
    Rows without images keep their GT features.
    """
    from ultralytics import YOLO

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading YOLOv8 model: {model_name} on {device}")
    model = YOLO(model_name)

    df = pd.read_parquet(parquet_path)
    has_image = df["image_path"].notna() & (df["image_path"] != "")
    print(f"Rows with images: {has_image.sum():,} / {len(df):,}")

    new_rows = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="YOLO inference"):
        img_path = row.get("image_path", "")
        if not img_path or not Path(img_path).exists():
            new_rows.append(row.to_dict())
            continue

        img = cv2.imread(img_path)
        if img is None:
            new_rows.append(row.to_dict())
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_h, img_w = img.shape[:2]

        # YOLO inference
        results = model(img_rgb, conf=confidence, iou=iou,
                        classes=list(COCO_VEHICLE_IDS.keys()),
                        device=device, verbose=False)

        boxes, classes = [], []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls.item())
                if cls_id not in COCO_VEHICLE_IDS:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                boxes.append([x1, y1, x2-x1, y2-y1])
                classes.append(COCO_VEHICLE_IDS[cls_id])

        feats = compute_density_features(boxes, classes, img_w, img_h)

        row_dict = row.to_dict()
        row_dict.update({
            "boxes_json":    json.dumps(boxes),
            "classes_json":  json.dumps(classes),
            "vehicle_count": len(boxes),
            "feat_peak":     float(feats[0]),
            "feat_mean":     float(feats[1]),
            "feat_std":      float(feats[2]),
            "feat_hdr":      float(feats[3]),
            "feat_entropy":  float(feats[4]),
            "feat_vc":       float(feats[5]),
            "feat_wc":       float(feats[6]),
        })
        new_rows.append(row_dict)

    out_df = pd.DataFrame(new_rows)
    out_df.to_parquet(output_path, index=False)
    print(f"\n✓ YOLO features saved: {output_path}")
    return out_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet",    default="./dataset/processed/features.parquet")
    parser.add_argument("--output",     default="./dataset/processed/yolo_features.parquet")
    parser.add_argument("--model",      default="yolov8m.pt")
    parser.add_argument("--device",     default="auto")
    parser.add_argument("--confidence", default=0.30, type=float)
    parser.add_argument("--iou",        default=0.45, type=float)
    args = parser.parse_args()

    run_yolo_on_parquet(args.parquet, args.output, args.model,
                        args.device, args.confidence, args.iou)
