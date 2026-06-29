"""
scripts/run_ablation.py
=======================
Runs all ablation variants B1–B3 (B4/B5 if requested), produces:
  - Per-variant results JSON
  - Comparison bar chart (macro-F1)
  - Per-weather heatmap
  - Modality-dropout ΔF1 table

Usage:
  python scripts/run_ablation.py
  python scripts/run_ablation.py --variants B1 B2 B3
"""

import sys, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml

VARIANT_INFO = {
    "B1": {"name": "Rule-based",       "image": False, "weather": False},
    "B2": {"name": "Image-only",        "image": True,  "weather": False},
    "B3": {"name": "Core (+Weather)",   "image": True,  "weather": True},
    "B4": {"name": "+Scene Graph",      "image": True,  "weather": True},
    "B5": {"name": "+WG-Attention",     "image": True,  "weather": True},
}


def run_ablation(cfg: dict, variants: list) -> dict:
    from pathlib import Path
    results_dir = Path(cfg["paths"]["results_dir"])

    all_results = {}
    for v in variants:
        print(f"\n{'#'*62}")
        print(f"  ABLATION: {v} — {VARIANT_INFO[v]['name']}")
        print(f"{'#'*62}")

        # Load existing results instead of retraining
        loaded = False
        for prefix in ["eval_", "results_"]:
            p = results_dir / f"{prefix}{v}.json"
            if p.exists():
                with open(p) as f:
                    all_results[v] = json.load(f)
                print(f"  Loaded existing results from {p.name}")
                loaded = True
                break

        if not loaded:
            print(f"  No results found for {v} — running training...")
            from scripts.train import train
            result = train(cfg, variant=v)
            all_results[v] = result

    # ── Modality dropout ΔF1 (requires both B2 and B3) ─────────────────────
    if "B2" in all_results and "B3" in all_results:
        full_f1      = all_results["B3"]["macro_f1"]
        no_weather   = all_results["B2"]["macro_f1"]
        delta_weather = round(full_f1 - no_weather, 4)
        print(f"\n  Modality dropout ΔF1:")
        print(f"    Full model (B3) F1     : {full_f1:.4f}")
        print(f"    Without weather (B2)  F1: {no_weather:.4f}")
        print(f"    ΔF1_weather            : {delta_weather:+.4f}")
        all_results["modality_dropout"] = {
            "full_f1": full_f1,
            "f1_no_weather": no_weather,
            "delta_weather": delta_weather,
        }

    # ── Save summary ────────────────────────────────────────────────────────
    results_dir = Path(cfg["paths"]["results_dir"])
    with open(results_dir / "ablation_summary.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # ── Plots ────────────────────────────────────────────────────────────────
    plots_dir = Path(cfg["paths"]["plots_dir"]); plots_dir.mkdir(parents=True, exist_ok=True)
    _plot_ablation(all_results, variants, plots_dir)

    print_summary(all_results, variants)
    return all_results


def print_summary(all_results: dict, variants: list):
    print(f"\n{'='*62}")
    print("  ABLATION SUMMARY")
    print(f"{'='*62}")
    print(f"  {'Var':<5} {'Name':<22} {'Macro-F1':>10} {'Acc':>8}")
    print(f"  {'-'*48}")
    for v in variants:
        r = all_results.get(v, {})
        name = VARIANT_INFO.get(v, {}).get("name", v)
        f1  = r.get("macro_f1", 0) or 0
        acc = r.get("accuracy", 0) or 0
        print(f"  {v:<5} {name:<22} {f1:>10.4f} {acc:>8.4f}")

    print(f"\n  Per-weather Macro-F1:")
    print(f"  {'Var':<5} {'sunny':>8} {'cloudy':>8} {'rainy':>8}")
    print(f"  {'-'*40}")
    for v in variants:
        r = all_results.get(v, {}); pw = r.get("per_weather") or {}
        row = f"  {v:<5}"
        for w in ["sunny","cloudy","rainy"]:
            val = pw.get(w)
            row += f" {val:>8.4f}" if val else f"{'N/A':>9}"
        print(row)
    print(f"{'='*62}\n")


def _plot_ablation(all_results: dict, variants: list, plots_dir: Path):
    f1_scores = [all_results.get(v, {}).get("macro_f1", 0) or 0 for v in variants]
    colors    = ["#e74c3c","#e67e22","#2ecc71","#3498db","#9b59b6"][:len(variants)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: bar chart
    ax = axes[0]
    bars = ax.bar(variants, f1_scores, color=colors, edgecolor="black", linewidth=0.7, alpha=0.9)
    ax.axhline(0.80, color="red", linestyle="--", lw=1.5, label="Target F1=0.80")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Macro-averaged F1", fontsize=12)
    ax.set_title("Ablation Study: Macro-F1 by Variant", fontsize=13, fontweight="bold")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    for bar, f1 in zip(bars, f1_scores):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f"{f1:.3f}", ha="center", fontsize=9)

    # Right: per-weather heatmap
    ax2 = axes[1]
    weathers = ["sunny","cloudy","rainy"]
    matrix = []
    for v in variants:
        pw = all_results.get(v,{}).get("per_weather") or {}
        matrix.append([pw.get(w) or 0 for w in weathers])

    sns.heatmap(np.array(matrix, dtype=float),
                annot=True, fmt=".3f", cmap="RdYlGn",
                xticklabels=weathers, yticklabels=variants,
                vmin=0, vmax=1, ax=ax2)
    ax2.set_title("Macro-F1 by Variant × Weather", fontsize=13, fontweight="bold")

    plt.tight_layout()
    out = plots_dir / "ablation_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Ablation plot saved → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",   default="configs/config.yaml")
    parser.add_argument("--variants", nargs="+", default=["B1","B2","B3","B4","B5"],
                        choices=["B1","B2","B3","B4","B5"])
    args = parser.parse_args()
    with open(args.config) as f: cfg = yaml.safe_load(f)
    run_ablation(cfg, args.variants)