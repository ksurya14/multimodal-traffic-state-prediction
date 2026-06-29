"""
sigma_sensitivity.py
====================
Runs sigma sensitivity analysis for sigma in {10, 15, 20}.
Re-computes density features from stored boxes_json WITHOUT re-parsing XMLs.
Saves models and results with sigma suffix.

Usage:
    python sigma_sensitivity.py          # runs all 3 sigmas
    python sigma_sensitivity.py --sigma 10  # single sigma
"""
import sys, json, argparse, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import yaml


def compute_density_features(boxes_json: str, sigma: float) -> np.ndarray:
    import json as _json
    boxes = _json.loads(boxes_json) if isinstance(boxes_json, str) else []
    CLASS_WEIGHTS = {"car":1.0, "motorcycle":0.5, "bus":2.5, "truck":2.0}

    out_h, out_w = 128, 128
    dm = np.zeros((out_h, out_w), dtype=np.float32)
    wc = 0.0

    for box in boxes:
        if len(box) < 4: continue
        x, y, w, h = box[:4]
        cls = box[4] if len(box) > 4 else "car"
        cw  = CLASS_WEIGHTS.get(cls, 1.0); wc += cw
        cx  = (x + w/2) / 960 * out_w
        cy  = (y + h/2) / 540 * out_h
        amp = (w * h) / (960 * 540) * cw
        r   = int(3 * sigma)
        x0, x1 = max(0, int(cx)-r), min(out_w, int(cx)+r+1)
        y0, y1 = max(0, int(cy)-r), min(out_h, int(cy)+r+1)
        if x0 >= x1 or y0 >= y1: continue
        xx, yy = np.meshgrid(np.arange(x0,x1), np.arange(y0,y1))
        dm[y0:y1, x0:x1] += amp * np.exp(
            -((xx-cx)**2 + (yy-cy)**2) / (2*sigma**2))

    if dm.max() > 0: dm /= dm.max()
    peak = float(dm.max())
    mean = float(dm.mean())
    std  = float(dm.std())
    hdr  = float(np.mean(dm > 0.5*peak))
    flat = dm.flatten(); nz = flat[flat>1e-8]
    ent  = float(-np.sum((nz/nz.sum())*np.log(nz/nz.sum()+1e-10))) if len(nz)>0 else 0.0
    vc   = len(boxes) / 50.0
    return np.array([peak, mean, std, hdr, ent, vc, wc/100.0], dtype=np.float32)


def run_sigma(sigma: float, cfg: dict, epochs: int):
    from scripts.train import train

    processed_dir = Path(cfg["paths"]["processed_dir"])
    results_dir   = Path(cfg["paths"]["results_dir"])
    ckpt_dir      = Path(cfg["paths"]["checkpoint_dir"])
    sigma_tag     = f"sigma{int(sigma)}"

    print(f"\n{'='*60}")
    print(f"  SIGMA = {sigma}")
    print(f"{'='*60}")

    # ── Load existing parquet ─────────────────────────────────────────────────
    src = processed_dir / "features_sigma15.parquet"
    if not src.exists():
        src = processed_dir / "features.parquet"
    if not src.exists():
        print(f"  ERROR: features.parquet not found. Run main pipeline first.")
        return None

    df = pd.read_parquet(src)
    print(f"  Loaded {len(df)} frames from {src.name}")

    if "boxes_json" not in df.columns:
        print("  ERROR: boxes_json column not found.")
        return None

    # ── Recompute features with new sigma ─────────────────────────────────────
    sigma_parquet = processed_dir / f"features_{sigma_tag}.parquet"
    if sigma_parquet.exists():
        print(f"  Reusing cached {sigma_parquet.name}")
        df_sigma = pd.read_parquet(sigma_parquet)
    else:
        print(f"  Recomputing density features with sigma={sigma}...")
        feat_cols = ["feat_peak","feat_mean","feat_std","feat_hdr",
                     "feat_entropy","feat_vc","feat_wc"]
        new_feats = []
        for i, row in enumerate(df.itertuples()):
            if i % 20000 == 0:
                print(f"    {i}/{len(df)}...")
            new_feats.append(compute_density_features(row.boxes_json, sigma))
        new_feats = np.array(new_feats)
        df_sigma = df.copy()
        for j, col in enumerate(feat_cols):
            df_sigma[col] = new_feats[:, j]
        df_sigma.to_parquet(sigma_parquet, index=False)
        print(f"  Saved: {sigma_parquet}")

    # ── Swap in sigma parquet as working file ─────────────────────────────────
    working = processed_dir / "features.parquet"
    shutil.copy(sigma_parquet, working)
    print(f"  Using sigma={sigma} features for training")

    # ── Override epochs ───────────────────────────────────────────────────────
    cfg["training"]["epochs"] = epochs

    # ── Train B1, B2, B3 (skip if results already exist) ────────────────────
    summary = {}
    for variant in ["B1", "B2", "B3"]:
        out_json = results_dir / f"eval_{variant}_{sigma_tag}.json"

        # Load cached results if available
        if out_json.exists():
            with open(out_json) as f:
                result = json.load(f)
            summary[variant] = result.get("macro_f1", 0.0)
            print(f"{variant} (sigma={sigma}): loaded cached "
                  f"F1={summary[variant]:.4f} from {out_json.name}")
            continue

        print(f"Training {variant} (sigma={sigma}, epochs={epochs})...")
        result = train(cfg, variant=variant)
        summary[variant] = result.get("macro_f1", 0.0)

        # Save results with sigma tag
        with open(out_json, "w") as f:
            json.dump(result, f, indent=2, default=str)

        # Save checkpoints with sigma tag
        for prefix, ext in [("model", "pt"), ("rf", "pkl")]:
            src_ckpt = ckpt_dir / f"{prefix}_{variant}.{ext}"
            dst_ckpt = ckpt_dir / f"{prefix}_{variant}_{sigma_tag}.{ext}"
            if src_ckpt.exists():
                shutil.copy(src_ckpt, dst_ckpt)

        print(f"  {variant} Macro-F1: {summary[variant]:.4f}")
        print(f"  Saved: eval_{variant}_{sigma_tag}.json")
        print(f"  Saved: model_{variant}_{sigma_tag}.pt  rf_{variant}_{sigma_tag}.pkl")

    return summary


def restore_sigma15(cfg: dict):
    """Restore sigma=15 as the active working parquet."""
    processed_dir = Path(cfg["paths"]["processed_dir"])
    ckpt_dir      = Path(cfg["paths"]["checkpoint_dir"])
    working       = processed_dir / "features.parquet"
    backup        = processed_dir / "features_sigma15.parquet"

    if backup.exists():
        shutil.copy(backup, working)
        print(f"\n  Restored features_sigma15.parquet as active parquet")
    else:
        print(f"\n  WARNING: features_sigma15.parquet not found - cannot restore")

    # Restore main checkpoints (preserves correct feature dims: B2=5, B3=7)
    for variant in ["B2", "B3"]:
        for prefix, ext in [("model", "pt"), ("rf", "pkl")]:
            src_main = ckpt_dir / f"{prefix}_{variant}_main.{ext}"
            src15    = ckpt_dir / f"{prefix}_{variant}_sigma15.{ext}"
            dst      = ckpt_dir / f"{prefix}_{variant}.{ext}"
            # Prefer _main (correct feature dims), fall back to sigma15
            restore_src = src_main if src_main.exists() else src15
            if restore_src.exists():
                shutil.copy(restore_src, dst)
                print(f"  Restored {dst.name} from {restore_src.name}")


def print_comparison(all_summaries: dict):
    print(f"\n{'='*60}")
    print(f"  SIGMA SENSITIVITY COMPARISON")
    print(f"{'='*60}")
    print(f"  {'Variant':<8}", end="")
    for sigma in sorted(all_summaries.keys()):
        print(f"  sigma={int(sigma):>2}", end="")
    print()
    print(f"  {'-'*50}")
    for variant in ["B1", "B2", "B3"]:
        print(f"  {variant:<8}", end="")
        for sigma in sorted(all_summaries.keys()):
            f1 = all_summaries[sigma].get(variant, 0.0)
            print(f"  {f1:>9.4f}", end="")
        print()
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sigma",  type=float, default=None,
                        help="Single sigma value. If not set, runs all: 10, 15, 20")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--force",  action="store_true",
                        help="Force re-train even if cached results exist")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    processed_dir = Path(cfg["paths"]["processed_dir"])
    ckpt_dir      = Path(cfg["paths"]["checkpoint_dir"])

    # Backup sigma=15 parquet and checkpoints on first run
    working = processed_dir / "features.parquet"
    backup  = processed_dir / "features_sigma15.parquet"
    if not backup.exists() and working.exists():
        shutil.copy(working, backup)
        print(f"Backed up features.parquet → features_sigma15.parquet")

    # Backup main checkpoints (these are the ones to restore after sensitivity)
    # B2 uses spatial-only (5 features), B3 uses full (7 features)
    for variant in ["B2", "B3"]:
        for prefix, ext in [("model", "pt"), ("rf", "pkl")]:
            src = ckpt_dir / f"{prefix}_{variant}.{ext}"
            dst = ckpt_dir / f"{prefix}_{variant}_main.{ext}"
            if src.exists() and not dst.exists():
                shutil.copy(src, dst)
                print(f"Backed up {dst.name} (main checkpoint)")
            # Also backup as sigma15 for the comparison
            dst15 = ckpt_dir / f"{prefix}_{variant}_sigma15.{ext}"
            if src.exists() and not dst15.exists():
                shutil.copy(src, dst15)
                print(f"Backed up {dst15.name}")

    # Determine which sigmas to run
    sigmas = [args.sigma] if args.sigma else [10, 15, 20]

    all_summaries = {}
    for sigma in sigmas:
        if args.force:
            # Clear cached results for this sigma
            results_dir = Path(cfg["paths"]["results_dir"])
            for v in ["B1","B2","B3"]:
                p = results_dir / f"eval_{v}_sigma{int(sigma)}.json"
                if p.exists(): p.unlink()
        summary = run_sigma(float(sigma), cfg, args.epochs)
        if summary:
            all_summaries[float(sigma)] = summary

    # Restore sigma=15 as active
    restore_sigma15(cfg)

    # Print comparison table
    if len(all_summaries) > 1:
        print_comparison(all_summaries)

    print("\nDone. Checkpoints saved as:")
    for sigma in sigmas:
        for v in ["B1","B2","B3"]:
            print(f"  model_{v}_sigma{int(sigma)}.pt  rf_{v}_sigma{int(sigma)}.pkl")


if __name__ == "__main__":
    main()