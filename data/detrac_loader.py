"""
data/detrac_loader.py
=====================
Parses UA-DETRAC annotation XMLs into a processed features.parquet.

Usage:
    python data/detrac_loader.py --dataset_dir dataset --processed_dir dataset/processed

The script searches RECURSIVELY inside dataset_dir for all *.xml files,
so it works regardless of how the zips were extracted.

Expected XML structure (either flat or nested):
    dataset/
    ├── DETRAC-Train-Annotations-XML/
    │   ├── MVI_20011.xml
    │   └── MVI_20012.xml ...
    └── DETRAC-Test-Annotations-XML/
        ├── MVI_39031.xml
        └── MVI_39032.xml ...
"""

import os
import sys
import math
import json
import zipfile
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# ── Label maps ────────────────────────────────────────────────────────────────

WEATHER_MAP = {
    "Sunny": "sunny",   "sunny": "sunny",
    "Cloudy": "cloudy", "cloudy": "cloudy",
    "Rainy": "rainy",   "rainy": "rainy",
    "Night": "night",   "night": "night",
}

SCENE_MAP = {
    "highway": "highway",       "Highway": "highway",
    "expressway": "highway",
    "intersection": "intersection", "Intersection": "intersection",
    "urban": "urban",           "Urban": "urban",
}

VEHICLE_TYPE_MAP = {
    "Car": "car",   "car": "car",
    "Van": "car",
    "Bus": "bus",   "bus": "bus",
    "Truck": "truck", "truck": "truck",
    "Others": "car",
}

CLASS_WEIGHTS = {"car": 1.0, "motorcycle": 0.5, "bus": 2.5, "truck": 2.0}


def count_to_label(count, free_max=5, mod_max=15):
    if count <= free_max:   return "Free"
    if count <= mod_max:    return "Moderate"
    return "Congested"


# ── Density features ──────────────────────────────────────────────────────────

def compute_density_features(boxes, classes,
                              img_w=960, img_h=540,
                              out_h=128, out_w=128, sigma=15):
    """
    Build a Gaussian density map from bounding boxes and return 7 features:
      [peak, mean, std, high_density_frac, spatial_entropy,
       vehicle_count_norm, weighted_count_norm]
    """
    sx, sy = out_w / img_w, out_h / img_h
    dm = np.zeros((out_h, out_w), dtype=np.float32)
    wc = 0.0

    for box, cls in zip(boxes, classes):
        x, y, w, h = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        cw = CLASS_WEIGHTS.get(cls, 1.0)
        wc += cw
        cx = (x + w / 2) * sx
        cy = (y + h / 2) * sy
        amp = (w * h) / (img_w * img_h) * cw
        r = int(3 * sigma)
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
    if len(nz) > 0:
        p   = nz / nz.sum()
        ent = float(-np.sum(p * np.log(p + 1e-10)))
    else:
        ent = 0.0

    return np.array([peak, mean, std, hdr, ent,
                     len(boxes) / 50.0,
                     wc / 100.0], dtype=np.float32)


# ── XML parsing ───────────────────────────────────────────────────────────────

def parse_sequence_xml(xml_path: Path):
    """Parse one UA-DETRAC sequence XML. Returns (seq_name, weather, scene, frames)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    seq_name = root.get("name", xml_path.stem)
    weather, scene = "sunny", "urban"

    sa = root.find("sequence_attribute")
    if sa is not None:
        weather = WEATHER_MAP.get(sa.get("weather", "Sunny"), "sunny")
        scene   = SCENE_MAP.get(sa.get("scene", "urban"), "urban")

    frames = []
    for frame_elem in root.findall("frame"):
        frame_num   = int(frame_elem.get("num", 0))
        target_list = frame_elem.find("target_list")

        boxes, classes = [], []
        if target_list is not None:
            for target in target_list.findall("target"):
                box_e = target.find("box")
                att_e = target.find("attribute")
                if box_e is None:
                    continue
                bx = float(box_e.get("left",  0))
                by = float(box_e.get("top",   0))
                bw = float(box_e.get("width", 0))
                bh = float(box_e.get("height",0))
                v_type = "car"
                if att_e is not None:
                    v_type = VEHICLE_TYPE_MAP.get(
                        att_e.get("vehicle_type", "Car"), "car")
                boxes.append([bx, by, bw, bh])
                classes.append(v_type)

        frames.append({"frame": frame_num, "boxes": boxes, "classes": classes,
                       "vehicle_count": len(boxes)})
    return seq_name, weather, scene, frames


# ── Zip extraction ────────────────────────────────────────────────────────────

def extract_zips(dataset_dir: Path):
    for zp in dataset_dir.glob("*.zip"):
        print(f"  Extracting {zp.name} ...")
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(dataset_dir)
        print(f"  ✓ Extracted")


# ── Find ALL xml files anywhere inside dataset_dir ───────────────────────────

def find_all_xmls(dataset_dir: Path):
    """
    Recursively find every .xml file under dataset_dir.
    Works regardless of how the zips were extracted.
    """
    xmls = list(dataset_dir.rglob("*.xml"))
    return xmls


# ── Main build function ───────────────────────────────────────────────────────

def build_metadata(dataset_dir: Path, processed_dir: Path,
                   free_max=5, mod_max=15, seed=42):
    """
    Parse all XMLs found under dataset_dir, compute density features,
    create train/val/test split, and save features.parquet.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)

    xml_files = find_all_xmls(dataset_dir)

    if not xml_files:
        raise FileNotFoundError(
            f"\n{'='*60}\n"
            f"No XML files found inside: {dataset_dir.resolve()}\n"
            f"{'='*60}\n"
            f"Expected folders like:\n"
            f"  {dataset_dir}/DETRAC-Train-Annotations-XML/MVI_20011.xml\n"
            f"  {dataset_dir}/DETRAC-Test-Annotations-XML/MVI_39031.xml\n\n"
            f"Download from: https://detrac-db.rit.albany.edu/download\n"
        )

    print(f"  Found {len(xml_files)} XML files under {dataset_dir.resolve()}")

    # Parse all XMLs
    all_records = []
    for xml_path in tqdm(xml_files, desc="  Parsing XMLs"):
        try:
            seq_name, weather, scene, frame_records = parse_sequence_xml(xml_path)
        except Exception as e:
            print(f"  ⚠  Skipping {xml_path.name}: {e}")
            continue

        seq_max = max((r["frame"] for r in frame_records), default=1)

        for rec in frame_records:
            feats = compute_density_features(rec["boxes"], rec["classes"])

            # Sinusoidal time proxy (frame position → hour 7–9 AM)
            hour  = 7.0 + (rec["frame"] / max(seq_max, 1)) * 2.0
            t_sin = math.sin(2 * math.pi * hour / 24)
            t_cos = math.cos(2 * math.pi * hour / 24)

            all_records.append({
                "sequence":         seq_name,
                "frame":            rec["frame"],
                "weather":          weather,
                "scene_type":       scene,
                "vehicle_count":    rec["vehicle_count"],
                "congestion_label": count_to_label(rec["vehicle_count"],
                                                   free_max, mod_max),
                "image_path":       "",          # no images needed
                "boxes_json":       json.dumps(rec["boxes"]),
                "classes_json":     json.dumps(rec["classes"]),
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
            })

    if not all_records:
        raise RuntimeError("Parsed 0 frames. Check XML format.")

    df = pd.DataFrame(all_records)

    # Stratified sequence-level split (group by sequence, not frame)
    seq_meta = df.groupby("sequence").agg(
        weather=("weather", "first"),
        scene=("scene_type", "first")
    ).reset_index()
    # Use tolist() to avoid pyarrow/pandas arrow-backed array issues
    seq_meta = seq_meta.copy()
    seq_meta["stratum"] = seq_meta["weather"].tolist()
    seq_meta["stratum"] = [w + "_" + s for w, s in
                           zip(seq_meta["weather"].tolist(),
                               seq_meta["scene"].tolist())]
    strat_counts = Counter(seq_meta["stratum"].tolist())
    use_strat = min(strat_counts.values()) >= 2

    # Convert to plain Python lists to avoid pyarrow/pandas indexing issues
    all_seqs  = seq_meta["sequence"].tolist()
    all_strat = seq_meta["stratum"].tolist() if use_strat else None

    train_s, temp_s = train_test_split(
        all_seqs, test_size=0.30,
        stratify=all_strat,
        random_state=seed)
    val_s, test_s = train_test_split(temp_s, test_size=0.50, random_state=seed)

    smap = {s: "train" for s in train_s}
    smap.update({s: "val"   for s in val_s})
    smap.update({s: "test"  for s in test_s})
    df["split"] = df["sequence"].map(smap)

    # Save
    meta_path    = processed_dir / "metadata.csv"
    parquet_path = processed_dir / "features.parquet"
    df.to_csv(meta_path, index=False)
    df.to_parquet(parquet_path, index=False)

    print(f"\n  ✓ {len(df):,} frames from {df['sequence'].nunique()} sequences")
    print(f"  ✓ Saved: {parquet_path}")
    print(f"\n  Split summary:")
    print(df.groupby(["split", "weather"])["frame"]
            .count().unstack(fill_value=0).to_string())
    print(f"\n  Label distribution:")
    print(df.groupby(["split", "congestion_label"])["frame"]
            .count().unstack(fill_value=0).to_string())

    return df


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build UA-DETRAC processed dataset")
    parser.add_argument("--dataset_dir",   default="./dataset",
                        help="Folder containing the XML files (searched recursively)")
    parser.add_argument("--processed_dir", default="./dataset/processed")
    parser.add_argument("--free_max",      default=5,  type=int)
    parser.add_argument("--mod_max",       default=15, type=int)
    parser.add_argument("--seed",          default=42, type=int)
    args = parser.parse_args()

    dataset_dir   = Path(args.dataset_dir)
    processed_dir = Path(args.processed_dir)

    print(f"\nUA-DETRAC dataset builder")
    print(f"  Searching for XMLs in : {dataset_dir.resolve()}")
    print(f"  Output to             : {processed_dir.resolve()}")

    extract_zips(dataset_dir)          # extract any zips first
    build_metadata(dataset_dir, processed_dir,
                   args.free_max, args.mod_max, args.seed)