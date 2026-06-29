"""
data/combine_datasets.py
=========================
Merges UA-DETRAC features.parquet and BDD100K bdd_features.parquet
into a single combined_features.parquet for multi-weather training.

UA-DETRAC provides:  sunny (138K frames, fixed elevated camera)
BDD100K provides:    foggy, cloudy, rainy, snowy (up to 30K frames per class)

The combined dataset has all 5+ weather conditions with proper
train/val/test splits maintained from each source.

Usage:
  python data/combine_datasets.py \
      --detrac_parquet  dataset/processed/features.parquet \
      --bdd_parquet     dataset/processed/bdd_features.parquet \
      --output_parquet  dataset/processed/combined_features.parquet
"""

import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


REQUIRED_COLS = [
    "sequence", "frame", "weather", "scene_type",
    "vehicle_count", "congestion_label", "image_path",
    "boxes_json", "classes_json", "hour", "time_sin", "time_cos",
    "feat_peak", "feat_mean", "feat_std", "feat_hdr",
    "feat_entropy", "feat_vc", "feat_wc", "split",
]


def combine(detrac_path: Path,
            bdd_path: Path,
            output_path: Path,
            seed: int = 42):
    """
    Load both parquets, validate columns, add source tag,
    balance if needed, concatenate, and save.
    """

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"\n  Loading UA-DETRAC  : {detrac_path}")
    df_det = pd.read_parquet(detrac_path)
    df_det["source"] = "ua_detrac"
    print(f"    Rows: {len(df_det):,}  |  Weathers: {df_det['weather'].unique().tolist()}")

    print(f"\n  Loading BDD100K    : {bdd_path}")
    df_bdd = pd.read_parquet(bdd_path)
    df_bdd["source"] = "bdd100k"
    print(f"    Rows: {len(df_bdd):,}  |  Weathers: {df_bdd['weather'].unique().tolist()}")

    # ── Ensure same columns ───────────────────────────────────────────────────
    for col in REQUIRED_COLS:
        for df, name in [(df_det, "UA-DETRAC"), (df_bdd, "BDD100K")]:
            if col not in df.columns:
                print(f"  ⚠  Missing column '{col}' in {name} — filling with default")
                if col == "image_path":
                    df[col] = ""
                elif col == "source":
                    df[col] = "unknown"
                else:
                    df[col] = 0

    # ── Print weather dist before combining ───────────────────────────────────
    print("\n  Weather distribution BEFORE combining:")
    print("  UA-DETRAC:")
    for w, c in sorted(Counter(df_det["weather"].tolist()).items()):
        print(f"    {w:15s} {c:>8,}")
    print("  BDD100K:")
    for w, c in sorted(Counter(df_bdd["weather"].tolist()).items()):
        print(f"    {w:15s} {c:>8,}")

    # ── Concatenate ───────────────────────────────────────────────────────────
    df_combined = pd.concat([df_det, df_bdd], ignore_index=True)

    # ── Re-split BDD100K sequences properly ──────────────────────────────────
    # UA-DETRAC already has correct train/val/test splits by sequence.
    # BDD100K splits are folder-based (train/val) — remap to match.
    # BDD100K "val" → keep as val, BDD100K "train" → split into train/test
    bdd_train_mask = (df_combined["source"] == "bdd100k") & \
                     (df_combined["split"] == "train")
    bdd_train_idx  = df_combined[bdd_train_mask].index.tolist()

    if len(bdd_train_idx) > 0:
        # 80% train, 20% test for BDD train split
        rng = np.random.default_rng(seed)
        rng.shuffle(bdd_train_idx)
        split_at = int(0.8 * len(bdd_train_idx))
        test_idx = bdd_train_idx[split_at:]
        df_combined.loc[test_idx, "split"] = "test"

    # ── Print final stats ─────────────────────────────────────────────────────
    print("\n  Combined dataset stats:")
    print(f"  Total frames : {len(df_combined):,}")

    print("\n  Frames per split:")
    for split in ["train", "val", "test"]:
        n = (df_combined["split"] == split).sum()
        print(f"    {split:5s}: {n:>8,}")

    print("\n  Weather × Split distribution:")
    wdist = df_combined.groupby(["split", "weather"])["frame"] \
                       .count().unstack(fill_value=0)
    print(wdist.to_string())

    print("\n  Label distribution:")
    ldist = df_combined.groupby(["split", "congestion_label"])["frame"] \
                       .count().unstack(fill_value=0)
    print(ldist.to_string())

    print("\n  Source distribution:")
    sdist = df_combined.groupby(["split", "source"])["frame"] \
                       .count().unstack(fill_value=0)
    print(sdist.to_string())

    # ── Save ──────────────────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_combined.to_parquet(output_path, index=False)
    print(f"\n  ✓ Saved combined dataset → {output_path}")

    return df_combined


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine UA-DETRAC + BDD100K features")
    parser.add_argument("--detrac_parquet",
                        default="dataset/processed/features.parquet",
                        help="Path to UA-DETRAC features.parquet")
    parser.add_argument("--bdd_parquet",
                        default="dataset/processed/bdd_features.parquet",
                        help="Path to BDD100K bdd_features.parquet")
    parser.add_argument("--output_parquet",
                        default="dataset/processed/combined_features.parquet",
                        help="Where to save combined_features.parquet")
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    detrac_path = Path(args.detrac_parquet)
    bdd_path    = Path(args.bdd_parquet)
    output_path = Path(args.output_parquet)

    if not detrac_path.exists():
        raise FileNotFoundError(
            f"UA-DETRAC parquet not found: {detrac_path}\n"
            f"Run first: python data/detrac_loader.py"
        )
    if not bdd_path.exists():
        raise FileNotFoundError(
            f"BDD100K parquet not found: {bdd_path}\n"
            f"Run first: python data/bdd_weather_loader.py --bdd_dir <path>"
        )

    combine(detrac_path, bdd_path, output_path, args.seed)