"""
run_all.py
==========
Single entry-point for the complete pipeline.

Modes:
  1. UA-DETRAC only (original, sunny)
  2. UA-DETRAC + BDD100K weather (multi-weather, recommended)

Steps:
  1. Parse UA-DETRAC XMLs → dataset/processed/features.parquet
  2. (Optional) Process BDD100K weather folders → bdd_features.parquet
  3. (Optional) Combine both → combined_features.parquet
  4. Train B1 / B2 / B3
  5. Evaluate + plots
  6. Ablation comparison
  7. Final summary

Usage:

  # UA-DETRAC only (original behaviour):
  python run_all.py --epochs 5

  # UA-DETRAC + BDD100K multi-weather:
  python run_all.py --epochs 5 ^
      --bdd_dir "C:/path/to/bdd100k-weather-classification" ^
      --use_combined

  # Skip re-processing if already done:
  python run_all.py --skip_parse --skip_bdd --use_combined --epochs 5
"""

import sys
import json, os, json, argparse, time, shutil
from pathlib import Path
import yaml


def banner(msg):
    print(f"\n{'='*66}")
    print(f"  {msg}")
    print(f"{'='*66}")


def main():
    parser = argparse.ArgumentParser(
        description="MSML640 Traffic Prediction – Full Pipeline"
    )
    parser.add_argument("--config",         default="configs/config.yaml")
    parser.add_argument("--variants",       nargs="+", default=["B1","B2","B3","B4","B5"],
                        choices=["B1","B2","B3","B4","B5"])
    parser.add_argument("--epochs",         type=int, default=None)
    parser.add_argument("--skip_download",  action="store_true")
    parser.add_argument("--skip_parse",     action="store_true")
    parser.add_argument("--force_parse",    action="store_true",
                        help="Force re-parse even if features.parquet exists")
    parser.add_argument("--bdd_dir",        default=None,
                        help="Root folder of BDD100K weather classification dataset")
    parser.add_argument("--skip_bdd",       action="store_true",
                        help="Skip BDD processing if bdd_features.parquet exists")
    parser.add_argument("--force_bdd",      action="store_true",
                        help="Force re-process BDD even if bdd_features.parquet exists")
    parser.add_argument("--force_train",    action="store_true",
                        help="Force re-train even if checkpoints and results exist")
    parser.add_argument("--use_combined",   action="store_true",
                        help="Train on combined UA-DETRAC + BDD100K dataset")
    parser.add_argument("--max_per_class",  type=int, default=5000,
                        help="Max BDD images per weather folder (default 5000)")
    args = parser.parse_args()

    t_start = time.time()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs

    dataset_dir   = Path(cfg["paths"]["dataset_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    parquet_path  = processed_dir / "features.parquet"
    bdd_parquet   = processed_dir / "bdd_features.parquet"
    combined_path = processed_dir / "combined_features.parquet"

    # ── Step 1: Download ──────────────────────────────────────────────────────
    banner("STEP 1 — Download UA-DETRAC annotations")
    if args.skip_download:
        print("  Skipping (--skip_download)")
    else:
        from data.detrac_downloader import download_annotations
        ok = download_annotations(str(dataset_dir))
        if not ok:
            print("  ⚠  Auto-download failed. Download manually then use --skip_download")
            sys.exit(1)

    # ── Step 2: Parse UA-DETRAC ───────────────────────────────────────────────
    banner("STEP 2 — Parse UA-DETRAC XMLs → features.parquet")
    if parquet_path.exists() and (args.skip_parse or not args.force_parse):
        print(f"  Skipping (features.parquet exists — use --force_parse to re-parse)")
    else:
        from data.detrac_loader import extract_zips, build_metadata
        extract_zips(dataset_dir)
        df = build_metadata(
            dataset_dir, processed_dir,
            free_max=cfg["dataset"]["congestion_thresholds"]["free_max"],
            mod_max=cfg["dataset"]["congestion_thresholds"]["moderate_max"],
        )
        print(f"\n  UA-DETRAC: {len(df):,} frames | {df['sequence'].nunique()} sequences")

    print(f"\n  Using: {parquet_path}")

    # ── Step 3: Process BDD100K ───────────────────────────────────────────────
    banner("STEP 3 — Process BDD100K weather dataset")
    if args.bdd_dir is None:
        print("  Skipping (no --bdd_dir provided)")
        if args.use_combined and not bdd_parquet.exists():
            print("  ⚠  --use_combined requires --bdd_dir or existing bdd_features.parquet")
            sys.exit(1)
    else:
        bdd_dir = Path(args.bdd_dir)
        if not bdd_dir.exists():
            print(f"  ⚠  BDD dir not found: {bdd_dir}")
            sys.exit(1)
        if bdd_parquet.exists() and (args.skip_bdd or not args.force_bdd):
            print(f"  Skipping (bdd_features.parquet exists -- use --force_bdd to re-process)")
        else:
            from data.bdd_weather_loader import build_bdd_features
            df_bdd = build_bdd_features(
                bdd_dir       = bdd_dir,
                processed_dir = processed_dir,
                max_per_class = args.max_per_class,
                free_max      = cfg["dataset"]["congestion_thresholds"]["free_max"],
                mod_max       = cfg["dataset"]["congestion_thresholds"]["moderate_max"],
            )
            print(f"\n  BDD100K: {len(df_bdd):,} frames processed")

    # ── Step 4: Combine ───────────────────────────────────────────────────────
    banner("STEP 4 — Combine UA-DETRAC + BDD100K")
    if not args.use_combined:
        print("  Skipping (--use_combined not set, using UA-DETRAC only)")
    else:
        if combined_path.exists() and args.skip_bdd:
            print(f"  Skipping (combined_features.parquet exists)")
        else:
            from data.combine_datasets import combine
            df_combined = combine(
                detrac_path = parquet_path,
                bdd_path    = bdd_parquet,
                output_path = combined_path,
            )
            print(f"\n  Combined: {len(df_combined):,} frames total")

        # Point training at combined parquet by copying it as features.parquet
        # (train.py always reads <processed_dir>/features.parquet)
        print(f"\n  Using combined dataset for training")
        shutil.copy2(combined_path, parquet_path)
        print(f"  Copied combined_features.parquet → features.parquet")

    # ── Step 5: Train ─────────────────────────────────────────────────────────
    banner("STEP 5 — Train ablation variants")
    from scripts.train import train
    import json as _json
    results_dir = Path(cfg["paths"]["results_dir"])
    ckpt_dir    = Path(cfg["paths"]["checkpoint_dir"])
    all_results = {}

    for variant in args.variants:
        # Skip if results + checkpoints already exist
        result_exists = any(
            (results_dir / f"{p}{variant}.json").exists()
            for p in ["eval_", "results_"]
        )
        ckpt_exists = variant == "B1" or (ckpt_dir / f"model_{variant}.pt").exists()

        if result_exists and ckpt_exists and not args.force_train:
            for prefix in ["eval_", "results_"]:
                p = results_dir / f"{prefix}{variant}.json"
                if p.exists():
                    with open(p) as f:
                        result = _json.load(f)
                    print(f"  Skipping {variant} -- cached F1="
                          f"{result.get('macro_f1','N/A')} (use --force_train to retrain)")
                    all_results[variant] = result
                    break
            continue

        banner(f"Training variant {variant}")
        result = train(cfg, variant=variant)
        all_results[variant] = result

    # ── Step 6: Evaluate ──────────────────────────────────────────────────────
    banner("STEP 6 — Full evaluation + plots")
    from scripts.evaluate import evaluate
    plots_dir_check = Path(cfg["paths"]["plots_dir"])
    for variant in args.variants:
        if variant == "B1": continue

        # Skip if eval plots already exist and not force_train
        confusion_plot = plots_dir_check / f"confusion_{variant}.png"
        eval_json = results_dir / f"eval_{variant}.json"
        if confusion_plot.exists() and eval_json.exists() and not args.force_train:
            print(f"  Skipping {variant} evaluation -- plots and results exist "
                  f"(use --force_train to re-evaluate)")
            continue

        try:
            evaluate(cfg, variant)
        except FileNotFoundError as e:
            print(f"  ⚠ {e}")

    # ── Step 7: Ablation ──────────────────────────────────────────────────────
    banner("STEP 7 — Ablation comparison chart")
    from scripts.run_ablation import _plot_ablation, print_summary
    plots_dir = Path(cfg["paths"]["plots_dir"])
    plots_dir.mkdir(parents=True, exist_ok=True)
    _plot_ablation(all_results, args.variants, plots_dir)

    # ── Step 8: Summary ───────────────────────────────────────────────────────
    banner("STEP 8 — Final results summary")
    print_summary(all_results, args.variants)

    target = cfg["evaluation"]["target_macro_f1"]
    if "B3" in all_results and "B2" in all_results:
        b3 = all_results["B3"].get("macro_f1", 0)
        b2 = all_results["B2"].get("macro_f1", 0)
        print(f"  B3 vs B2 improvement : {b3-b2:+.4f} F1 (weather contribution)")
        print(f"  Target F1 >= {target} : {'✓  ACHIEVED' if b3>=target else '✗  not yet'}")

    mode = "UA-DETRAC + BDD100K (multi-weather)" if args.use_combined \
           else "UA-DETRAC only (sunny)"
    elapsed = time.time() - t_start
    print(f"\n  Dataset mode    : {mode}")
    print(f"  Total wall time : {elapsed/60:.1f} min")
    print(f"  Results  → {Path(cfg['paths']['results_dir']).resolve()}")
    print(f"  Plots    → {Path(cfg['paths']['plots_dir']).resolve()}")
    print(f"\n  Launch dashboard:")
    print(f"    python -m streamlit run dashboard\\app.py")


if __name__ == "__main__":
    main()