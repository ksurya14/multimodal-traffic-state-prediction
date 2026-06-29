"""
scripts/evaluate.py
===================
Full evaluation for ALL variants B1-B5:
  - Macro-F1, per-class precision/recall/F1
  - Per-weather breakdown (sunny/cloudy/rainy)
  - Per-scene breakdown
  - Confusion matrix plot
  - Training curves plot
  - Feature importance plot
  - Inference latency benchmark
  - Density map MSE/MAE vs GT vehicle counts
"""

import sys, json, argparse, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import yaml

from data.dataset import build_dataloaders
from models.fusion import MultimodalTrafficModel
from models.classifier import TrafficRFClassifier, RuleBasedClassifier
from evaluation.metrics import (classification_metrics, per_weather_metrics,
                                 per_scene_metrics, print_results)

LABEL_NAMES  = ["Free", "Moderate", "Congested"]
WEATHER_COLS = ["sunny", "cloudy", "rainy"]


def _load_model(cfg, variant, device):
    wenc = cfg["weather_encoder"]
    fus  = cfg["fusion"]
    wenc_cfg = {k: wenc[k] for k in
                ["input_dim","hidden_dim","output_dim","num_layers","dropout"]}
    # B2 uses 5 spatial-only features (no feat_vc/feat_wc)
    density_dim = cfg["fusion"]["density_feature_dim_B2"] if variant == "B2" \
              else cfg["fusion"]["density_feature_dim"]
    fus_cfg  = {"density_dim": density_dim,
                "weather_dim": wenc["output_dim"],
                "hidden_dims": fus["hidden_dims"],
                "output_dim":  fus["output_dim"],
                "dropout":     0.0}
    graph_cfg = {"node_dim":8,"hidden_dim":64,"n_heads":8,
                 "n_layers":3,"output_dim":32,"dropout":0.0,"gate_hidden":32}

    if variant == "B4":
        from models.b4_b5_model import B4Model
        return B4Model(3, wenc_cfg, fus_cfg, graph_cfg).to(device)
    elif variant == "B5":
        from models.b4_b5_model import B5Model
        return B5Model(3, wenc_cfg, fus_cfg, graph_cfg).to(device)
    else:
        return MultimodalTrafficModel(
            n_classes=3, use_weather=(variant!="B2"),
            weather_encoder_cfg=wenc_cfg, fusion_cfg=fus_cfg).to(device)


def _collect_features(model, loader, device, variant):
    model.eval()
    Xs, ys, ws, ss = [], [], [], []
    use_graph = variant in ("B4","B5")
    with torch.no_grad():
        for batch in loader:
            d = batch["density_features"].to(device)
            w = batch["weather_input"].to(device)
            if use_graph:
                out = model(d, w,
                            boxes_list=batch["boxes"],
                            classes_list=batch["classes"])
            else:
                out = model(d, w)
            Xs.append(out["fused"].cpu().numpy())
            ys.append(batch["label"].numpy())
            ws.extend([m["weather"]    for m in batch["meta"]])
            ss.extend([m["scene_type"] for m in batch["meta"]])
    return np.concatenate(Xs), np.concatenate(ys), ws, ss


def _density_mse(loader):
    """
    Density map MSE/MAE:
    Compare YOLO-derived vehicle count (feat_vc * 50)
    against GT vehicle count from annotations.
    Per-weather breakdown included.
    """
    pred, gt, ws = [], [], []
    for batch in loader:
        feats = batch["density_features"].numpy()
        for i, m in enumerate(batch["meta"]):
            # Use peak density as proxy (feat_vc removed to avoid leakage)
            pred.append(float(feats[i,0]) * 20.0)  # scale peak to count range
            gt.append(float(m["vehicle_count"]))
            ws.append(m["weather"])
    pred, gt = np.array(pred), np.array(gt)
    wa = np.array(ws)
    mse = float(np.mean((pred-gt)**2))
    mae = float(np.mean(np.abs(pred-gt)))
    pw  = {}
    for w in WEATHER_COLS:
        m = wa == w
        if m.sum() == 0: continue
        pw[w] = {"mse": float(np.mean((pred[m]-gt[m])**2)),
                 "mae": float(np.mean(np.abs(pred[m]-gt[m]))),
                 "n":   int(m.sum())}
    return {"overall_mse": mse, "overall_mae": mae, "per_weather": pw, "n": len(pred)}


def evaluate(cfg, variant="B3"):
    paths       = cfg["paths"]
    ckpt_dir    = Path(paths["checkpoint_dir"])
    results_dir = Path(paths["results_dir"]);   results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir   = Path(paths["plots_dir"]);     plots_dir.mkdir(parents=True, exist_ok=True)
    parquet     = Path(paths["processed_dir"]) / "features.parquet"
    device      = "cuda" if torch.cuda.is_available() else "cpu"
    use_weather = variant != "B2"
    load_boxes  = variant in ("B4","B5")

    print(f"\n{'='*62}")
    print(f"  Evaluating: {variant}   device: {device}")
    print(f"{'='*62}")

    if not parquet.exists():
        raise FileNotFoundError(f"features.parquet not found: {parquet}")

    _, _, test_dl = build_dataloaders(
        str(parquet), batch_size=128, num_workers=0,
        use_weather=use_weather, balanced=False,
        load_boxes=load_boxes,
        spatial_only=(variant=="B2"))

    # ── B1: rule-based ────────────────────────────────────────────────────────
    if variant == "B1":
        clf = RuleBasedClassifier()
        preds, labels, weathers, scenes = [], [], [], []
        for batch in test_dl:
            feats = batch["density_features"].numpy()
            ws    = [m["weather"]    for m in batch["meta"]]
            ss    = [m["scene_type"] for m in batch["meta"]]
            preds.extend(clf.predict(feats, ws).tolist())
            labels.extend(batch["label"].tolist())
            weathers.extend(ws); scenes.extend(ss)

        y_true, y_pred = np.array(labels), np.array(preds)
        metrics = classification_metrics(y_true, y_pred)
        pw      = per_weather_metrics(y_true, y_pred, weathers)
        ps      = per_scene_metrics(y_true, y_pred, scenes)
        print_results({**metrics,"per_weather":pw}, "B1 — Rule-based Test")

        _plot_confusion(np.array(metrics["confusion_matrix"]),
                        plots_dir/"confusion_B1.png", "B1")

        final = {"variant":"B1","macro_f1":metrics["macro_f1"],
                 "accuracy":metrics["accuracy"],
                 "per_class":metrics["per_class"],
                 "per_weather":{w:m.get("macro_f1") for w,m in pw.items()},
                 "per_scene":{s:m.get("macro_f1") for s,m in ps.items()}}
        with open(results_dir/"results_B1.json","w") as f:
            json.dump(final,f,indent=2,default=str)
        return final

    # ── B2-B5: learned model ──────────────────────────────────────────────────
    model_path = ckpt_dir / f"model_{variant}.pt"
    rf_path    = ckpt_dir / f"rf_{variant}.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"No checkpoint: {model_path}")
    if not rf_path.exists():
        raise FileNotFoundError(f"No RF checkpoint: {rf_path}")

    model = _load_model(cfg, variant, device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    rf = TrafficRFClassifier.load(rf_path)

    print("  Extracting features …")
    X_test, y_test, weathers, scenes = _collect_features(model, test_dl, device, variant)
    y_pred = rf.predict(X_test)

    metrics = classification_metrics(y_test, y_pred)
    pw      = per_weather_metrics(y_test, y_pred, weathers)
    ps      = per_scene_metrics(y_test, y_pred, scenes)
    print_results({**metrics,"per_weather":pw}, f"{variant} — Test Set")

    print("  Per-scene:")
    for s,m in ps.items():
        f1=m.get("macro_f1"); n=m.get("n",0)
        print(f"    {s:<15} {'F1='+f'{f1:.4f}':>10}  n={n}" if f1 else
              f"    {s:<15} N/A")

    # ── Density map MSE ───────────────────────────────────────────────────────
    print("\n  Density map MSE/MAE evaluation …")
    _, _, test_dl2 = build_dataloaders(
        str(parquet), batch_size=128, num_workers=0,
        use_weather=use_weather, balanced=False, load_boxes=False,
        spatial_only=(variant=="B2"))
    dm_metrics = _density_mse(test_dl2)
    print(f"    Overall MSE : {dm_metrics['overall_mse']:.4f}")
    print(f"    Overall MAE : {dm_metrics['overall_mae']:.4f}")
    for w, m in dm_metrics["per_weather"].items():
        print(f"    {w:<8} MSE={m['mse']:.4f}  MAE={m['mae']:.4f}  n={m['n']}")

    # ── Latency benchmark ─────────────────────────────────────────────────────
    print("\n  Latency benchmark (200 batches) …")
    lats = []
    model.eval()
    use_graph = variant in ("B4","B5")
    with torch.no_grad():
        for i, batch in enumerate(test_dl):
            if i >= 200: break
            t0 = time.perf_counter()
            d = batch["density_features"].to(device)
            w = batch["weather_input"].to(device)
            if use_graph:
                out = model(d, w,
                            boxes_list=batch["boxes"],
                            classes_list=batch["classes"])
            else:
                out = model(d, w)
            _ = rf.predict(out["fused"].cpu().numpy())
            lats.append((time.perf_counter()-t0)*1000/len(d))

    mean_ms = np.mean(lats); p95_ms = np.percentile(lats,95)
    print(f"    Mean latency : {mean_ms:.2f} ms/frame")
    print(f"    P95  latency : {p95_ms:.2f} ms/frame")
    print(f"    Target ≤ 2000 ms : {'✓' if mean_ms<2000 else '✗'}")

    # ── Save results ──────────────────────────────────────────────────────────
    final = {
        "variant":         variant,
        "macro_f1":        metrics["macro_f1"],
        "accuracy":        metrics["accuracy"],
        "per_class":       metrics["per_class"],
        "per_weather":     {w: m.get("macro_f1") for w,m in pw.items()},
        "per_scene":       {s: m.get("macro_f1") for s,m in ps.items()},
        "density_mse":     dm_metrics,
        "latency_mean_ms": round(mean_ms,3),
        "latency_p95_ms":  round(p95_ms,3),
    }
    with open(results_dir/f"eval_{variant}.json","w") as f:
        json.dump(final,f,indent=2,default=str)

    # ── Plots ─────────────────────────────────────────────────────────────────
    _plot_confusion(np.array(metrics["confusion_matrix"]),
                    plots_dir/f"confusion_{variant}.png", variant)
    _plot_per_weather(pw, plots_dir/f"per_weather_{variant}.png", variant)
    _plot_feature_importance(rf, plots_dir/f"rf_importance_{variant}.png", variant)

    hist_path = results_dir / f"results_{variant}.json"
    if hist_path.exists():
        with open(hist_path) as f:
            hd = json.load(f)
        if "history" in hd:
            _plot_training_curves(hd["history"],
                                  plots_dir/f"training_curves_{variant}.png", variant)

    print(f"\n  ✓ Confusion matrix → outputs/plots/confusion_{variant}.png")
    print(f"  ✓ Per-weather plot → outputs/plots/per_weather_{variant}.png")
    print(f"  ✓ Feature importance → outputs/plots/rf_importance_{variant}.png")
    print(f"  ✓ All results saved to {results_dir} and {plots_dir}")
    return final


# ── Plot helpers ──────────────────────────────────────────────────────────────

def _plot_confusion(cm, path, variant):
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
                ax=ax, linewidths=0.5)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.set_title(f"Congestion Classification — Confusion Matrix ({variant})",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()


def _plot_per_weather(pw, path, variant):
    weathers = [w for w in WEATHER_COLS if pw.get(w,{}).get("macro_f1")]
    if not weathers: return
    f1s = [pw[w]["macro_f1"] for w in weathers]
    ns  = [pw[w]["n"]        for w in weathers]
    colors = {"sunny":"#f59e0b","cloudy":"#6b7280","rainy":"#3b82f6"}
    fig, ax = plt.subplots(figsize=(7,4))
    bars = ax.bar(weathers, f1s,
                  color=[colors.get(w,"#94a3b8") for w in weathers],
                  edgecolor="none", width=0.45)
    ax.axhline(0.80, color="#ef4444", ls="--", lw=1.5, label="Target = 0.80")
    ax.set_ylim(0,1.08); ax.set_ylabel("Macro-F1", fontsize=10)
    ax.set_title(f"{variant} — Per-Weather Macro-F1", fontweight="bold")
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.2, lw=0.8)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    for bar,f1,n in zip(bars,f1s,ns):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.012,
                f"{f1:.3f}\n(n={n})", ha="center", fontsize=9, fontweight="600")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()


def _plot_feature_importance(rf, path, variant):
    try:
        imp   = rf.feature_importances()
        names = ["Peak","Mean","Std","HDR","Entropy","Veh Count","Wt Count"]
        # Pad/trim to match RF feature count
        n = len(imp)
        names = (names + [f"feat_{i}" for i in range(7,n)])[:n]
        order = np.argsort(imp)[::-1]
        fig, ax = plt.subplots(figsize=(8,4))
        ax.bar(range(n), imp[order],
               color="#3b82f6", edgecolor="none")
        ax.set_xticks(range(n))
        ax.set_xticklabels([names[i] for i in order],
                           rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("Importance"); ax.grid(axis="y", alpha=0.2, lw=0.8)
        ax.set_title(f"Random Forest Feature Importances ({variant})", fontweight="bold")
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    except Exception as e:
        print(f"  ⚠ Feature importance plot skipped: {e}")


def _plot_training_curves(history, path, variant):
    epochs = [h["epoch"] for h in history]
    losses = [h["loss"]   for h in history]
    f1s    = [h["val_f1"] for h in history]
    fig, (ax1,ax2) = plt.subplots(1,2,figsize=(12,4))
    ax1.plot(epochs, losses, color="#ef4444", lw=2)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title(f"{variant} — Training Loss", fontweight="bold")
    ax1.grid(alpha=0.2, lw=0.8)
    for sp in ["top","right"]: ax1.spines[sp].set_visible(False)
    ax2.plot(epochs, f1s, color="#22c55e", lw=2)
    ax2.axhline(0.80, color="#ef4444", ls="--", lw=1.5, label="Target=0.80")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Val Macro-F1")
    ax2.set_title(f"{variant} — Validation Macro-F1", fontweight="bold")
    ax2.legend(fontsize=9); ax2.grid(alpha=0.2, lw=0.8)
    ax2.set_ylim(0,1.05)
    for sp in ["top","right"]: ax2.spines[sp].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="configs/config.yaml")
    parser.add_argument("--variant", default="B3",
                        choices=["B1","B2","B3","B4","B5"])
    args = parser.parse_args()
    with open(args.config) as f: cfg = yaml.safe_load(f)
    evaluate(cfg, args.variant)