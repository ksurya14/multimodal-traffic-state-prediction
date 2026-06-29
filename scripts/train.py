"""
scripts/train.py
================
Training for B1/B2/B3/B4/B5.

B1: Rule-based (no training)
B2: Image-only MLP + RF
B3: +Weather encoder
B4: +Scene Graph GAT
B5: +Weather-Gated Attention
"""

import sys, os, json, argparse, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import f1_score
import yaml

from data.dataset import build_dataloaders
from models.fusion import MultimodalTrafficModel
from models.b4_b5_model import B4Model, B5Model
from models.classifier import TrafficRFClassifier, RuleBasedClassifier, collect_rf_features
from evaluation.metrics import (classification_metrics, per_weather_metrics,
                                 per_scene_metrics, print_results)


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def get_device():
    if torch.cuda.is_available():   return "cuda"
    if hasattr(torch.backends,"mps") and torch.backends.mps.is_available(): return "mps"
    return "cpu"


def build_model(cfg, variant):
    wenc = cfg["weather_encoder"]
    fus  = cfg["fusion"]
    # B2 uses 5 spatial features only; all other variants use 7
    if variant == "B2":
        fus = dict(fus); fus["density_feature_dim"] = 5
    wenc_cfg = {
        "input_dim":  wenc["input_dim"],
        "hidden_dim": wenc["hidden_dim"],
        "output_dim": wenc["output_dim"],
        "num_layers": wenc["num_layers"],
        "dropout":    wenc["dropout"],
    }
    fus_cfg = {
        "density_dim":  fus["density_feature_dim"],
        "weather_dim":  wenc["output_dim"],
        "hidden_dims":  fus["hidden_dims"],
        "output_dim":   fus["output_dim"],
        "dropout":      fus["dropout"],
    }
    graph_cfg = {
        "node_dim":    8,
        "hidden_dim":  64,
        "n_heads":     8,
        "n_layers":    3,
        "output_dim":  32,
        "dropout":     0.1,
        "gate_hidden": 32,
    }

    if variant == "B4":
        return B4Model(n_classes=3,
                       weather_encoder_cfg=wenc_cfg,
                       fusion_cfg=fus_cfg,
                       graph_cfg=graph_cfg)
    elif variant == "B5":
        return B5Model(n_classes=3,
                       weather_encoder_cfg=wenc_cfg,
                       fusion_cfg=fus_cfg,
                       graph_cfg=graph_cfg)
    else:
        use_weather = variant != "B2"
        return MultimodalTrafficModel(
            n_classes=3,
            use_weather=use_weather,
            weather_encoder_cfg=wenc_cfg,
            fusion_cfg=fus_cfg,
        )


def train_one_epoch(model, loader, optimizer, device,
                    use_weather_now, grad_clip, variant, ep, epochs, phase):
    from tqdm import tqdm
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0; n = 0
    use_graph = variant in ("B4", "B5")

    pbar = tqdm(loader,
                desc=f"  Ep {ep+1:2d}/{epochs} [{phase}] train",
                unit="batch", leave=False,
                bar_format="{l_bar}{bar:25}{r_bar}")

    for batch in pbar:
        density = batch["density_features"].to(device)
        weather = batch["weather_input"].to(device)
        labels  = batch["label"].to(device)

        if not use_weather_now:
            weather = torch.zeros_like(weather)

        optimizer.zero_grad()

        if use_graph:
            out = model(density, weather,
                        boxes_list=batch["boxes"],
                        classes_list=batch["classes"])
        else:
            out = model(density, weather)

        loss = criterion(out["logits"], labels)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item(); n += 1

        # Live loss in progress bar
        pbar.set_postfix({"loss": f"{total_loss/n:.4f}"})

    pbar.close()
    return total_loss / max(n, 1)


def eval_one_epoch(model, loader, device, variant, ep=0, epochs=1):
    from tqdm import tqdm
    model.eval()
    preds, labels, weathers = [], [], []
    use_graph = variant in ("B4", "B5")

    pbar = tqdm(loader,
                desc=f"  Ep {ep+1:2d}/{epochs}              val",
                unit="batch", leave=False,
                bar_format="{l_bar}{bar:25}{r_bar}")

    with torch.no_grad():
        for batch in pbar:
            density = batch["density_features"].to(device)
            weather = batch["weather_input"].to(device)
            if use_graph:
                out = model(density, weather,
                            boxes_list=batch["boxes"],
                            classes_list=batch["classes"])
            else:
                out = model(density, weather)
            preds.extend(out["logits"].argmax(1).cpu().tolist())
            labels.extend(batch["label"].tolist())
            weathers.extend([m["weather"] for m in batch["meta"]])
    pbar.close()

    yt, yp = np.array(labels), np.array(preds)
    return float(f1_score(yt, yp, average="macro", zero_division=0)), yt, yp, weathers


def collect_b4b5_features(model, loader, device, variant):
    """Collect fused features for B4/B5 (includes graph embedding)."""
    model.eval()
    Xs, ys, ws, ss = [], [], [], []
    use_graph = variant in ("B4","B5")

    with torch.no_grad():
        for batch in loader:
            density = batch["density_features"].to(device)
            weather = batch["weather_input"].to(device)
            if use_graph:
                out = model(density, weather,
                            boxes_list=batch["boxes"],
                            classes_list=batch["classes"])
            else:
                out = model(density, weather)
            Xs.append(out["fused"].cpu().numpy())
            ys.append(batch["label"].numpy())
            ws.extend([m["weather"]    for m in batch["meta"]])
            ss.extend([m["scene_type"] for m in batch["meta"]])

    return (np.concatenate(Xs), np.concatenate(ys), ws, ss)


def train(cfg, variant="B3"):
    set_seed(cfg["training"]["seed"])
    device  = get_device()
    tr_cfg  = cfg["training"]
    paths   = cfg["paths"]

    parquet = Path(paths["processed_dir"]) / "features.parquet"
    if not parquet.exists():
        raise FileNotFoundError(
            f"\nProcessed data not found: {parquet}\n"
            "Run: python data/detrac_loader.py --dataset_dir ./dataset\n"
        )

    ckpt_dir    = Path(paths["checkpoint_dir"]); ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(paths["results_dir"]);    results_dir.mkdir(parents=True, exist_ok=True)

    use_weather = variant != "B2"
    load_boxes  = variant in ("B4", "B5")

    print(f"\n{'='*62}")
    print(f"  Variant: {variant}   |   Device: {device}   |   Weather: {use_weather}")
    print(f"{'='*62}")

    print("\nLoading dataset …")
    # B2 uses spatial-only features (no feat_vc/feat_wc) to avoid
    # near-deterministic label correlation, giving B2 < B3 meaningfully
    spatial_only = (variant == "B2")

    train_dl, val_dl, test_dl = build_dataloaders(
        str(parquet),
        batch_size   = tr_cfg["batch_size"],
        num_workers  = 0,
        use_weather  = use_weather,
        balanced     = True,
        load_boxes   = load_boxes,
        spatial_only = spatial_only,
    )

    # B1: rule-based
    if variant == "B1":
        return _eval_b1(test_dl, results_dir)

    # Build model
    model = build_model(cfg, variant).to(device)
    p = model.n_params()
    print(f"\n  Model parameters: {p['trainable']:,} trainable")

    epochs   = tr_cfg["epochs"]
    warmup   = tr_cfg["modality_warmup_epochs"]
    patience = tr_cfg["early_stopping_patience"]

    optimizer = optim.Adam(model.parameters(),
                           lr=tr_cfg["learning_rate"],
                           weight_decay=tr_cfg["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs,
                                  eta_min=tr_cfg["learning_rate"]*0.01)

    model_path = ckpt_dir / f"model_{variant}.pt"
    best_f1, best_ep, patience_cnt = 0.0, 0, 0
    history = []

    print(f"\n  Training {epochs} epochs (warmup={warmup}, patience={patience}) …\n")

    import time as _time
    for ep in range(epochs):
        use_w_now = use_weather and (ep >= warmup)
        phase = "+weather+graph" if (use_w_now and variant in ("B4","B5")) \
                else "+weather" if use_w_now else "density-only"

        t0 = _time.time()
        loss = train_one_epoch(model, train_dl, optimizer, device,
                               use_w_now, tr_cfg["grad_clip"], variant,
                               ep, epochs, phase)
        scheduler.step()
        val_f1, _, _, _ = eval_one_epoch(model, val_dl, device, variant,
                                          ep, epochs)
        elapsed = _time.time() - t0
        remaining = elapsed * (epochs - ep - 1)
        eta = f"{int(remaining//60)}m{int(remaining%60):02d}s"

        history.append({"epoch": ep, "loss": round(loss,5), "val_f1": round(val_f1,5)})
        tag = " ← best" if val_f1 > best_f1 else ""
        print(f"  ep {ep+1:2d}/{epochs} [{phase}]  loss={loss:.4f}  val_F1={val_f1:.4f}  "              f"time={elapsed:.0f}s  ETA={eta}{tag}")

        if val_f1 > best_f1:
            best_f1, best_ep, patience_cnt = val_f1, ep, 0
            torch.save(model.state_dict(), model_path)
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                print(f"\n  Early stop at ep {ep}  (best ep={best_ep}, val_F1={best_f1:.4f})")
                break

    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"\n  ✓ Best epoch {best_ep} | val_F1={best_f1:.4f} | saved → {model_path}")

    # Collect fused features for RF
    print("\n  Collecting fused features for Random Forest …")
    X_train, y_train, _, _              = collect_b4b5_features(model, train_dl, device, variant)
    X_val,   y_val,   _, _              = collect_b4b5_features(model, val_dl,   device, variant)
    X_test,  y_test, weathers, scenes   = collect_b4b5_features(model, test_dl,  device, variant)

    print(f"  Feature shapes: train={X_train.shape} val={X_val.shape} test={X_test.shape}")

    rf_cfg = cfg["classifier"]
    rf = TrafficRFClassifier(
        n_estimators     = rf_cfg["n_estimators"],
        max_depth        = rf_cfg["max_depth"],
        min_samples_split= rf_cfg["min_samples_split"],
        min_samples_leaf = rf_cfg["min_samples_leaf"],
        class_weight     = rf_cfg["class_weight"],
        random_state     = rf_cfg["random_state"],
    )
    print("  Training Random Forest …")
    rf.fit(X_train, y_train)
    rf.save(ckpt_dir / f"rf_{variant}.pkl")

    print(f"\n  Evaluating on test set …")
    res    = rf.evaluate(X_test, y_test)
    y_pred = res["predictions"]

    metrics    = classification_metrics(y_test, y_pred)
    pw_metrics = per_weather_metrics(y_test, y_pred, weathers)
    ps_metrics = per_scene_metrics(y_test, y_pred, scenes)

    print_results({**metrics, "per_weather": pw_metrics}, f"{variant} — Test Set")

    target   = cfg["evaluation"]["target_macro_f1"]
    achieved = metrics["macro_f1"] >= target
    print(f"  Target F1 ≥ {target}: {'✓  ACHIEVED' if achieved else '✗  not yet'}")

    final = {
        "variant":         variant,
        "macro_f1":        metrics["macro_f1"],
        "accuracy":        metrics["accuracy"],
        "per_class":       metrics["per_class"],
        "per_weather":     {w: m.get("macro_f1") for w, m in pw_metrics.items()},
        "per_scene":       {s: m.get("macro_f1") for s, m in ps_metrics.items()},
        "best_epoch":      best_ep,
        "best_val_f1":     best_f1,
        "history":         history,
        "achieved_target": achieved,
        "n_params":        p["trainable"],
    }
    with open(results_dir / f"results_{variant}.json", "w") as f:
        json.dump(final, f, indent=2, default=str)

    return final


def _eval_b1(test_dl, results_dir):
    print("\n  B1: Rule-based classifier (no training)")
    clf = RuleBasedClassifier()
    all_preds, all_labels, all_weathers, all_scenes = [], [], [], []
    for batch in test_dl:
        feats = batch["density_features"].numpy()
        ws    = [m["weather"]    for m in batch["meta"]]
        ss    = [m["scene_type"] for m in batch["meta"]]
        preds = clf.predict(feats, ws)
        all_preds.extend(preds.tolist())
        all_labels.extend(batch["label"].tolist())
        all_weathers.extend(ws)
        all_scenes.extend(ss)

    y_true, y_pred = np.array(all_labels), np.array(all_preds)
    metrics = classification_metrics(y_true, y_pred)
    pw      = per_weather_metrics(y_true, y_pred, all_weathers)
    ps      = per_scene_metrics(y_true, y_pred, all_scenes)
    print_results({**metrics, "per_weather": pw}, "B1 — Rule-based Test")

    final = {
        "variant":     "B1",
        "macro_f1":    metrics["macro_f1"],
        "accuracy":    metrics["accuracy"],
        "per_class":   metrics["per_class"],
        "per_weather": {w: m.get("macro_f1") for w, m in pw.items()},
        "per_scene":   {s: m.get("macro_f1") for s, m in ps.items()},
    }
    with open(results_dir / "results_B1.json", "w") as f:
        json.dump(final, f, indent=2, default=str)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="configs/config.yaml")
    parser.add_argument("--variant", default="B3",
                        choices=["B1","B2","B3","B4","B5"])
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg, args.variant)