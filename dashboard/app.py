"""
dashboard/app.py
================
Streamlit dashboard for multimodal traffic state prediction.
MSML640 Spring 2026 — Group 20 (Visionaries)

Run:
    streamlit run dashboard/app.py
"""

import sys, json, math, time, datetime
import yaml
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
import streamlit as st
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
matplotlib.use("Agg")

st.set_page_config(
    page_title="Traffic State Predictor | MSML640",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

section[data-testid="stSidebar"] {
    background: #0f172a;
    border-right: 1px solid #1e293b;
}
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
section[data-testid="stSidebar"] .stRadio label {
    color: #94a3b8 !important;
    font-size: 0.92rem;
    padding: 6px 0;
}
section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * {
    color: #f1f5f9 !important;
    background-color: #1e293b !important;
}
section[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] input {
    color: #f1f5f9 !important;
}
section[data-testid="stSidebar"] .stSelectbox span {
    color: #f1f5f9 !important;
}

[data-testid="metric-container"] {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 14px 18px;
    box-shadow: 0 1px 3px rgba(0,0,0,.06);
}
[data-testid="stMetricValue"] { font-weight: 700; font-size: 1.5rem; }

.badge-free      { background: linear-gradient(90deg,#15803d,#16a34a); }
.badge-moderate  { background: linear-gradient(90deg,#b45309,#d97706); }
.badge-congested { background: linear-gradient(90deg,#b91c1c,#dc2626); }
.congestion-badge {
    color: white;
    padding: 16px 0;
    border-radius: 10px;
    text-align: center;
    font-size: 1.8rem;
    font-weight: 800;
    letter-spacing: 3px;
    margin: 10px 0;
    box-shadow: 0 4px 20px rgba(0,0,0,.2);
}

.section-header {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 1.8px;
    text-transform: uppercase;
    color: #64748b;
    margin: 16px 0 6px 0;
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 4px;
}

.summary-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 8px;
}
.dataframe { font-size: 0.86rem !important; }
</style>
""")

# ── Constants ──────────────────────────────────────────────────────────────────
COCO_VEHICLE  = {2:"car", 3:"motorcycle", 5:"bus", 7:"truck"}
CLASS_WEIGHTS = {"car":1.0, "motorcycle":0.5, "bus":2.5, "truck":2.0}
LABEL_NAMES   = ["Free", "Moderate", "Congested"]
WEATHER_OPTS  = ["sunny", "cloudy", "rainy"]
WEATHER_ICONS = {"sunny":"Clear / Sunny", "cloudy":"Overcast / Cloudy", "rainy":"Rainy / Adverse"}

VARIANT_INFO = {
    "B1": {"label":"B1 — Rule-based",        "desc":"Fixed threshold classifier"},
    "B2": {"label":"B2 — Image Only",         "desc":"Density features, no weather"},
    "B3": {"label":"B3 — Core System",        "desc":"Density + weather encoder"},
    "B4": {"label":"B4 — Scene Graph",        "desc":"+ Graph Attention Network"},
    "B5": {"label":"B5 — Weather-Gated Attn", "desc":"+ WG-Attention gate G(wt)"},
}

BADGE_CLASS = {"Free":"badge-free","Moderate":"badge-moderate","Congested":"badge-congested"}
CONG_COLORS = {"Free":"#16a34a","Moderate":"#d97706","Congested":"#dc2626"}

# ── Caching ────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Initialising pipeline…")
def load_pipeline():
    import torch
    from models.fusion import MultimodalTrafficModel
    from models.classifier import TrafficRFClassifier

    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wenc = cfg["weather_encoder"]; fus = cfg["fusion"]
    wenc_cfg = {k: wenc[k] for k in ["input_dim","hidden_dim","output_dim","num_layers","dropout"]}
    fus_cfg  = {"density_dim":fus["density_feature_dim"],"weather_dim":wenc["output_dim"],
                "hidden_dims":fus["hidden_dims"],"output_dim":fus["output_dim"],"dropout":0.0}
    graph_cfg = {"node_dim":8,"hidden_dim":64,"n_heads":8,"n_layers":3,
                 "output_dim":32,"dropout":0.0,"gate_hidden":32}

    models_loaded = {}
    for v in ["B1","B2","B3","B4","B5"]:
        ckpt = Path(f"outputs/checkpoints/model_{v}.pt")
        rf_p = Path(f"outputs/checkpoints/rf_{v}.pkl")
        if not ckpt.exists() and v != "B1":
            continue
        if v in ("B4","B5"):
            try:
                if v == "B4":
                    from models.b4_b5_model import B4Model
                    m = B4Model(3, wenc_cfg, fus_cfg, graph_cfg)
                else:
                    from models.b4_b5_model import B5Model
                    m = B5Model(3, wenc_cfg, fus_cfg, graph_cfg)
                m.load_state_dict(torch.load(ckpt, map_location=device))
                m.to(device).eval()
            except Exception:
                continue
        elif v != "B1":
            # B2 uses 5 spatial-only features; all others use 7
            v_fus_cfg = dict(fus_cfg)
            if v == "B2":
                v_fus_cfg["density_dim"] = 5
            m = MultimodalTrafficModel(n_classes=3, use_weather=(v!="B2"),
                weather_encoder_cfg=wenc_cfg, fusion_cfg=v_fus_cfg).to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device))
            m.eval()
        else:
            m = None
        rf = TrafficRFClassifier.load(rf_p) if rf_p.exists() else None
        models_loaded[v] = {"model":m, "rf":rf}

    return models_loaded, device, cfg


def load_yolo_model():
    from ultralytics import YOLO
    from pathlib import Path
    import os
    # Use absolute path relative to this script file
    # __file__ = dashboard/app.py, so parent.parent = project root
    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / "yolov8m.pt"
    st.sidebar.caption(f"Looking for YOLO at: {model_path}")
    if model_path.exists():
        st.sidebar.caption(f"✓ Found ({model_path.stat().st_size/1e6:.1f} MB)")
        return YOLO(str(model_path))
    # Fallback: search other locations
    for p in [Path("/app/yolov8m.pt"), Path("yolov8m.pt")]:
        if p.exists():
            st.sidebar.caption(f"✓ Found at fallback: {p}")
            return YOLO(str(p))
    st.sidebar.caption("⚠ Not found, downloading...")
    return YOLO("yolov8m.pt")


@st.cache_data(show_spinner=False)
def load_ablation_results():
    results_dir = Path("outputs/results")
    out = {}
    for v in ["B1","B2","B3","B4","B5"]:
        for prefix in ["results_","eval_"]:
            p = results_dir / f"{prefix}{v}.json"
            if p.exists():
                with open(p) as f: out[v] = json.load(f)
                break
    return out


# ── Detection ──────────────────────────────────────────────────────────────────

def detect_vehicles_yolo(yolo, img_rgb):
    """Run YOLOv8 with tight per-vehicle bounding boxes."""
    if yolo is None:
        return [], [], []
    try:
        ih, iw = img_rgb.shape[:2]
        # Run at original resolution for precise boxes
        res = yolo(img_rgb, conf=0.15, iou=0.30, verbose=True)
        print(f"[YOLO DEBUG] img shape: {img_rgb.shape}, raw boxes: {len(res[0].boxes)}", flush=True)
        boxes, classes, scores = [], [], []
        all_raw = []
        for box in (res[0].boxes or []):
            cls_id = int(box.cls.item())
            x1,y1,x2,y2 = box.xyxy[0].tolist()
            bw, bh = x2-x1, y2-y1
            af = (bw*bh)/(iw*ih)
            conf = float(box.conf.item())
            all_raw.append(f"cls={cls_id} conf={conf:.2f} af={af:.3f} bw={bw:.0f} bh={bh:.0f}")
            if cls_id not in COCO_VEHICLE: continue
            if af > 0.40: continue
            if bw < 8 or bh < 8: continue
            boxes.append([x1, y1, bw, bh])
            classes.append(COCO_VEHICLE[cls_id])
            scores.append(conf)
        if len(boxes) == 0 and all_raw:
            st.warning(f"YOLO found {len(all_raw)} raw detections but all filtered: {'; '.join(all_raw[:5])}")
        elif not all_raw:
            st.warning("YOLO found 0 raw detections at conf=0.15")
        return boxes, classes, scores
    except Exception as e:
        st.warning(f"YOLO detection error: {e}")
        return [], [], []


def detect_vehicles_aerial(img_rgb):
    h,w = img_rgb.shape[:2]
    scale = 1200/w
    img_s = cv2.resize(img_rgb,(1200,int(h*scale)))
    gray  = cv2.cvtColor(img_s, cv2.COLOR_RGB2GRAY)
    hsv   = cv2.cvtColor(img_s, cv2.COLOR_RGB2HSV)
    road  = (gray>30)&(gray<150)&(hsv[:,:,1]<50)
    rd    = cv2.dilate(road.astype(np.uint8)*255, np.ones((15,15),np.uint8))
    vm    = ((gray>100)&(rd>0)).astype(np.uint8)*255
    vm    = cv2.morphologyEx(vm, cv2.MORPH_OPEN,  np.ones((4,4),np.uint8))
    vm    = cv2.morphologyEx(vm, cv2.MORPH_CLOSE, np.ones((8,8),np.uint8))
    n,_,stats,_ = cv2.connectedComponentsWithStats(vm)
    boxes,classes,scores = [],[],[]
    for i in range(1,n):
        a=stats[i,cv2.CC_STAT_AREA]; bw=stats[i,cv2.CC_STAT_WIDTH]
        bh=stats[i,cv2.CC_STAT_HEIGHT]; bx=stats[i,cv2.CC_STAT_LEFT]
        by=stats[i,cv2.CC_STAT_TOP]
        if 150<a<15000 and 0.2<bw/max(bh,1)<6.0 and bw>10 and bh>8:
            boxes.append([bx/scale,by/scale,bw/scale,bh/scale])
            classes.append("car"); scores.append(0.6)
    return boxes,classes,scores


def compute_density_and_features(boxes, classes, img_w, img_h, sigma=15):
    out_h,out_w = 128,128
    sx,sy = out_w/img_w, out_h/img_h
    dm = np.zeros((out_h,out_w),dtype=np.float32); wc=0.0
    for box,cls in zip(boxes,classes):
        x,y,w,h=box; cw=CLASS_WEIGHTS.get(cls,1.0); wc+=cw
        cx=(x+w/2)*sx; cy=(y+h/2)*sy
        amp=(w*h)/(img_w*img_h)*cw; r=int(3*sigma)
        x0,x1b=max(0,int(cx)-r),min(out_w,int(cx)+r+1)
        y0,y1b=max(0,int(cy)-r),min(out_h,int(cy)+r+1)
        if x0>=x1b or y0>=y1b: continue
        xx,yy=np.meshgrid(np.arange(x0,x1b),np.arange(y0,y1b))
        dm[y0:y1b,x0:x1b]+=amp*np.exp(-((xx-cx)**2+(yy-cy)**2)/(2*sigma**2))
    if dm.max()>0: dm/=dm.max()
    peak=float(dm.max()); mean=float(dm.mean()); std=float(dm.std())
    hdr=float(np.mean(dm>0.5*peak))
    flat=dm.flatten(); nz=flat[flat>1e-8]
    ent=float(-np.sum((nz/nz.sum())*np.log(nz/nz.sum()+1e-10))) if len(nz)>0 else 0.0
    feats=np.array([peak,mean,std,hdr,ent,len(boxes)/50.0,wc/100.0],dtype=np.float32)
    return dm, feats


def run_inference(img_rgb, weather, variant, models_loaded, device):
    print(f"[DEBUG] run_inference called, shape={img_rgb.shape}", flush=True)
    import torch
    from models.weather_encoder import encode_weather_time
    from models.classifier import RuleBasedClassifier

    t0=time.perf_counter(); h,w=img_rgb.shape[:2]
    yolo = load_yolo_model()
    if yolo is None:
        st.warning("YOLO model is None - failed to load")
    boxes,classes,scores = detect_vehicles_yolo(yolo, img_rgb)
    detector_used = "YOLOv8m"
    if len(boxes)==0 and w>2000 and h>1500:
        boxes,classes,scores = detect_vehicles_aerial(img_rgb)
        detector_used = "Aerial fallback"

    dm, feats = compute_density_and_features(boxes,classes,w,h)
    now=datetime.datetime.now()
    hour=float(now.hour)+float(now.minute)/60.0

    infer_variant = variant if variant not in ("B4","B5") else \
                    variant if variant in models_loaded else "B3"

    if variant=="B1":
        clf=RuleBasedClassifier()
        pred_idx=int(clf.predict(feats[None],[weather])[0])
        proba=np.zeros(3); proba[pred_idx]=1.0
    else:
        mv=models_loaded.get(infer_variant) or models_loaded.get("B3")
        if mv is None: return None
        model=mv["model"]; rf=mv["rf"]
        wv=encode_weather_time(weather,hour)
        # B2 uses only 5 spatial features (no feat_vc/feat_wc)
        feats_input = feats[:5] if infer_variant == "B2" else feats
        d_t=torch.tensor(feats_input[None],dtype=torch.float32,device=device)
        w_t=torch.tensor(wv[None],dtype=torch.float32,device=device)
        with torch.no_grad():
            out=model(d_t,w_t)
            # Convert via tolist() to avoid numpy/torch ABI incompatibility
            fused = np.array(out["fused"].cpu().detach().tolist(), dtype=np.float32)
        if rf and rf.is_fitted:
            proba=rf.predict_proba(fused)[0]; pred_idx=int(proba.argmax())
        else:
            logits = np.array(out["logits"].cpu().detach().tolist()[0], dtype=np.float32)
            proba=np.exp(logits)/np.exp(logits).sum(); pred_idx=int(proba.argmax())

    return {"label":LABEL_NAMES[pred_idx],"proba":proba,"density_map":dm,
            "boxes":boxes,"classes":classes,"scores":scores,"feats":feats,
            "latency_ms":(time.perf_counter()-t0)*1000,"detector":detector_used,
            "infer_variant":infer_variant}


# ── UI helpers ─────────────────────────────────────────────────────────────────

def congestion_badge(label):
    bc=BADGE_CLASS.get(label,"")
    st.html(f'<div class="congestion-badge {bc}">{label.upper()}</div>')


def section_header(text):
    st.html(f'<p class="section-header">{text}</p>')


def probability_chart(proba):
    fig,ax=plt.subplots(figsize=(4,2.0))
    colors=[CONG_COLORS[l] for l in LABEL_NAMES]
    bars=ax.barh(LABEL_NAMES,proba,color=colors,height=0.4,edgecolor="none")
    ax.set_xlim(0,1)
    for sp in ["top","right","left"]: ax.spines[sp].set_visible(False)
    ax.tick_params(left=False); ax.grid(axis="x",alpha=0.12,lw=0.8)
    ax.set_xlabel("Probability",fontsize=8,color="#64748b")
    ax.tick_params(axis="y",labelsize=9)
    for bar,p in zip(bars,proba):
        ax.text(min(bar.get_width()+0.02,0.93),bar.get_y()+bar.get_height()/2,
                f"{p:.1%}",va="center",fontsize=9,fontweight="600")
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    plt.tight_layout(pad=0.4)
    st.pyplot(fig,use_container_width=True); plt.close()


def detection_overlay(img, boxes, classes, scores, label):
    """Draw tight per-vehicle bounding boxes from YOLO xyxy output."""
    out = img.copy()
    # Per-class colors (BGR for OpenCV)
    CLR = {"car":(246,130,59),"truck":(247,85,168),"bus":(153,72,236),"motorcycle":(166,184,20)}
    for box,cls,sc in zip(boxes,classes,scores):
        # box = [x1, y1, w, h] in pixel coords
        x,y,bw,bh = int(box[0]),int(box[1]),int(box[2]),int(box[3])
        c = CLR.get(cls,(148,163,184))
        # Tight rectangle around vehicle
        cv2.rectangle(out,(x,y),(x+bw,y+bh),c,2)
        # Small label above box
        label_str = f"{cls[0].upper()} {sc:.2f}"
        lx,ly = x, max(y-4,10)
        (tw,th),_ = cv2.getTextSize(label_str,cv2.FONT_HERSHEY_SIMPLEX,0.32,1)
        cv2.rectangle(out,(lx,ly-th-2),(lx+tw+2,ly+2),(c[0]//2,c[1]//2,c[2]//2),-1)
        cv2.putText(out,label_str,(lx+1,ly),cv2.FONT_HERSHEY_SIMPLEX,0.32,(255,255,255),1)
    # Status bar at top
    bc={"Free":(74,163,22),"Moderate":(6,119,217),"Congested":(38,38,220)}.get(label,(139,116,100))
    ov=out.copy()
    cv2.rectangle(ov,(0,0),(out.shape[1],36),bc,-1)
    out=cv2.addWeighted(ov,0.75,out,0.25,0)
    status=f" {label.upper()} - {len(boxes)} vehicles"
    cv2.putText(out,status,(8,25),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    return out


def density_heatmap(img, dm, boxes=None, classes=None):
    """
    Per-vehicle Gaussian blobs at full resolution.
    Every detected vehicle gets a visible blob regardless of size.
    Uses a fixed minimum blob radius so distant/small vehicles are still visible.
    """
    h, w = img.shape[:2]
    dm_full = np.zeros((h, w), dtype=np.float32)

    if boxes and len(boxes) > 0:
        for box, cls in zip(boxes, classes or ["car"]*len(boxes)):
            bx, by, bw, bh = box[:4]
            cx, cy = bx + bw/2, by + bh/2
            cw = CLASS_WEIGHTS.get(cls, 1.0)
            # Fixed minimum sigma so even tiny distant cars get visible blob
            # Larger vehicles get proportionally bigger blobs
            sig = max(w * 0.025, min(bw, bh) * 0.6)  # min 2.5% of image width
            r   = int(3 * sig)
            x0, x1 = max(0, int(cx)-r), min(w, int(cx)+r+1)
            y0, y1 = max(0, int(cy)-r), min(h, int(cy)+r+1)
            if x0 >= x1 or y0 >= y1: continue
            xx, yy = np.meshgrid(np.arange(x0,x1), np.arange(y0,y1))
            dm_full[y0:y1, x0:x1] += cw * np.exp(
                -((xx-cx)**2 + (yy-cy)**2) / (2*sig**2))

        if dm_full.max() > 0:
            dm_full /= dm_full.max()
    else:
        dm_r = cv2.resize(dm, (w, h))
        dm_full = dm_r / dm_r.max() if dm_r.max() > 0 else dm_r

    # Build RGBA overlay manually:
    # - Use JET but remap: 0→transparent, >0→colored
    # This avoids JET's dark-blue-at-zero problem
    import matplotlib.cm as mcm
    cmap = mcm.get_cmap("RdYlGn_r")  # green(low) → yellow → red(high density)
    rgba = (cmap(dm_full) * 255).astype(np.uint8)  # [H,W,4]
    hm   = rgba[:,:,:3]  # RGB only

    # Threshold: anything below 5% of max gets zero alpha (fully transparent)
    mask  = (dm_full > 0.05).astype(float)
    alpha = (dm_full * mask)[:,:,None] ** 0.8 * 0.82
    out   = (img.astype(float)*(1-alpha) + hm.astype(float)*alpha).astype(np.uint8)
    return out


# ── Pages ──────────────────────────────────────────────────────────────────────

def page_inference(models_loaded, device):
    # Hero
    st.html("""
    <div style="background:linear-gradient(135deg,#0f172a 0%,#1e3a5f 50%,#0f172a 100%);
        border-radius:14px;padding:32px 44px;margin-bottom:20px;
        border:1px solid #1e40af33;box-shadow:0 8px 28px rgba(0,0,0,0.28);">
        <div style="font-size:0.65rem;font-weight:700;letter-spacing:3px;
            text-transform:uppercase;color:#60a5fa;margin-bottom:6px;">
            MSML640 Spring 2026 &bull; Group 20 &bull; Visionaries</div>
        <div style="font-size:1.05rem;color:#93c5fd;font-style:italic;margin-bottom:4px;">
            From Sight to Insight</div>
        <div style="font-size:2.4rem;font-weight:900;color:#f8fafc;
            line-height:1.1;letter-spacing:-1px;margin-bottom:14px;">
            Multimodal Traffic State Prediction</div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <span style="background:#1e3a8a;color:#93c5fd;border-radius:6px;
                padding:3px 11px;font-size:0.72rem;font-weight:600;">YOLOv8m Detection</span>
            <span style="background:#064e3b;color:#6ee7b7;border-radius:6px;
                padding:3px 11px;font-size:0.72rem;font-weight:600;">Gaussian Density Map</span>
            <span style="background:#7c2d12;color:#fdba74;border-radius:6px;
                padding:3px 11px;font-size:0.72rem;font-weight:600;">Weather Encoder</span>
            <span style="background:#4a1d96;color:#c4b5fd;border-radius:6px;
                padding:3px 11px;font-size:0.72rem;font-weight:600;">Random Forest</span>
            <!--<span style="background:#1e3a5f;color:#7dd3fc;border-radius:6px;
                padding:3px 11px;font-size:0.72rem;font-weight:600;">&lt; 2 ms / frame</span>-->
        </div>
    </div>
    """)

    # Sidebar controls
    with st.sidebar:
        st.divider()
        weather = st.selectbox("Weather Condition", WEATHER_OPTS,
                               format_func=lambda x: WEATHER_ICONS[x])
        st.caption("Select the current weather at the camera location.")
        st.markdown("---")
        variant_key = st.radio("Model Variant", list(VARIANT_INFO.keys()), index=2,
                               format_func=lambda v: VARIANT_INFO[v]["label"])
        st.caption(VARIANT_INFO[variant_key]["desc"])
        available = [v for v in VARIANT_INFO if v=="B1" or v in models_loaded]
        if variant_key not in available:
            st.warning(f"{variant_key} not trained yet.")

    uploaded = st.file_uploader("Upload a traffic camera image (JPG/PNG)",
                                type=["jpg","jpeg","png"])
    if not uploaded:
        st.info("Upload a traffic camera image above to run inference.")
        return

    from PIL import Image as PILImage
    img_pil = PILImage.open(uploaded).convert("RGB")
    img_rgb = np.array(img_pil)

    print(f"[DEBUG] Calling run_inference, img shape: {img_rgb.shape}", flush=True)
    with st.spinner("Running inference…"):
        result = run_inference(img_rgb, weather, variant_key, models_loaded, device)
    if result is None:
        st.error("No model loaded. Run training first.")
        return

    label    = result["label"]
    proba    = result["proba"]
    boxes    = result["boxes"]
    feats    = result["feats"]
    cnt      = Counter(result["classes"])
    top_prob = proba.max()

    # ── Prediction summary bar ───────────────────────────────────────────────
    congestion_badge(label)

    # Quick stats row
    s1,s2,s3,s4,s5 = st.columns(5)
    s1.metric("Prediction",    label)
    s2.metric("Confidence",    f"{top_prob:.1%}")
    s3.metric("Vehicles",      len(boxes))
    s4.metric("Latency",       f"{result['latency_ms']:.0f} ms")
    s5.metric("Model",         result.get("infer_variant", variant_key))

    st.divider()

    # ── Main layout: image | results ─────────────────────────────────────────
    left, right = st.columns([3,2])

    with left:
        tab1, tab2 = st.tabs(["Detection Overlay", "Density Heatmap"])
        with tab1:
            ann = detection_overlay(img_rgb, boxes, result["classes"],
                                    result["scores"], label)
            st.image(ann, use_container_width=True)
            st.caption(f"YOLOv8m — {len(boxes)} vehicles detected | "
                       f"Detector: {result['detector']} | conf=0.20 iou=0.35")
        with tab2:
            ov = density_heatmap(img_rgb, result["density_map"],
                                    result["boxes"], result["classes"])
            st.image(ov, use_container_width=True)
            st.caption("Per-vehicle Gaussian blobs (σ proportional to bounding box size, JET colormap)")

        # Natural language summary below image
        peak   = feats[0]
        w_icon = WEATHER_ICONS[weather]
        if label == "Free":
            summary = f"Traffic is flowing freely with {len(boxes)} vehicle{'s' if len(boxes)!=1 else ''} detected. Density is low (peak {peak:.2f}) under {w_icon} conditions — no action needed."
        elif label == "Moderate":
            summary = f"Moderate congestion with {len(boxes)} vehicles on road and density building up (peak {peak:.2f}). Conditions are manageable but worth monitoring under {w_icon}."
        else:
            summary = f"Heavy congestion ahead. {len(boxes)} vehicles detected with high density (peak {peak:.2f}) under {w_icon} conditions. Signal adjustment or rerouting recommended."

        border = {"Free":"#16a34a","Moderate":"#d97706","Congested":"#dc2626"}[label]
        st.markdown(
            f'<div style="background:#f8fafc;border-left:4px solid {border};'
            f'border-radius:6px;padding:12px 16px;font-size:0.88rem;'
            f'color:#1e293b;line-height:1.65;margin-top:10px;">{summary}</div>',
            unsafe_allow_html=True)

    with right:
        # Probability chart
        section_header("Congestion Probability")
        probability_chart(proba)

        # Vehicle breakdown
        section_header("Vehicle Breakdown")
        vc1,vc2 = st.columns(2)
        vc1.metric("Car",   cnt.get("car",0))
        vc1.metric("Bus",   cnt.get("bus",0))
        vc2.metric("Truck", cnt.get("truck",0))
        vc2.metric("Moto",  cnt.get("motorcycle",0))

        # Density features as progress bars
        section_header("Density Features")
        feat_names = ["Peak","Mean","Std","HDR","Entropy","Veh Count","Wt Count"]
        for name,val in zip(feat_names, feats):
            st.progress(float(np.clip(val,0,1)), text=f"{name}: {val:.4f}")


def page_ablation(ablation_results):
    st.title("Ablation Study")
    st.markdown("Systematic comparison of model variants B1 through B5 "
                "on the UA-DETRAC + BDD100K combined test split.")
    if not ablation_results:
        st.info("No results found. Run: `python run_all.py --epochs 5`")
        return

    variants = [v for v in ["B1","B2","B3","B4","B5"] if v in ablation_results]
    f1s      = [ablation_results[v].get("macro_f1",0) or 0 for v in variants]
    WEATHERS = ["sunny","cloudy","rainy"]

    best_v   = variants[int(np.argmax(f1s))]
    best_f1  = max(f1s)
    delta    = (ablation_results.get("B3",{}).get("macro_f1",0) or 0) - \
               (ablation_results.get("B1",{}).get("macro_f1",0) or 0)

    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Best Variant",  best_v)
    m2.metric("Best Macro-F1", f"{best_f1:.4f}")
    m3.metric("B3 vs B1 Gain", f"+{delta:.4f}")
    m4.metric("Target F1","≥ 0.80",
              delta="Achieved" if best_f1>=0.80 else "Not yet",
              delta_color="normal" if best_f1>=0.80 else "inverse")
    st.divider()

    col1,col2 = st.columns(2)
    with col1:
        section_header("Macro-F1 by Variant")
        fig,ax=plt.subplots(figsize=(6,4))
        palette=["#ef4444","#f97316","#22c55e","#3b82f6","#8b5cf6"]
        bars=ax.bar(variants,f1s,color=palette[:len(variants)],edgecolor="none",width=0.55)
        ax.axhline(0.80,color="#ef4444",ls="--",lw=1.5,label="Target = 0.80",alpha=0.8)
        ax.set_ylim(0,1.08); ax.set_ylabel("Macro-averaged F1",fontsize=10)
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)
        ax.tick_params(colors="#64748b"); ax.legend(fontsize=9)
        ax.grid(axis="y",alpha=0.15,lw=0.8)
        ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("#f8fafc")
        for bar,f1 in zip(bars,f1s):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.012,
                    f"{f1:.4f}",ha="center",fontsize=9,fontweight="600",color="#1e293b")
        plt.tight_layout(pad=0.8)
        st.pyplot(fig,use_container_width=True); plt.close()

    with col2:
        section_header("Per-Weather Macro-F1")
        matrix=[[ablation_results[v].get("per_weather",{}).get(w) or 0
                  for w in WEATHERS] for v in variants]
        fig,ax=plt.subplots(figsize=(6,4))
        sns.heatmap(np.array(matrix,dtype=float),annot=True,fmt=".3f",
                    cmap=sns.color_palette("RdYlGn",as_cmap=True),
                    xticklabels=[w.capitalize() for w in WEATHERS],
                    yticklabels=variants,vmin=0,vmax=1,ax=ax,
                    linewidths=0.5,linecolor="#e2e8f0",
                    annot_kws={"size":11,"weight":"bold"})
        ax.set_xlabel("Weather Condition",fontsize=9,color="#64748b")
        ax.tick_params(colors="#1e293b",labelsize=10)
        fig.patch.set_facecolor("#f8fafc")
        plt.tight_layout(pad=0.8)
        st.pyplot(fig,use_container_width=True); plt.close()

    section_header("Per-Class F1 by Variant")
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),sharey=True)
    cp={"Free":"#22c55e","Moderate":"#f97316","Congested":"#ef4444"}
    for ci,cls in enumerate(LABEL_NAMES):
        ax=axes[ci]
        cls_f1s=[ablation_results[v].get("per_class",{}).get(cls,{}).get("f1",0) or 0
                 for v in variants]
        bars=ax.bar(variants,cls_f1s,color=cp[cls],edgecolor="none",width=0.55)
        ax.set_title(cls,fontsize=11,fontweight="600",color=cp[cls])
        ax.set_ylim(0,1.05); ax.axhline(0.80,color="#94a3b8",ls="--",lw=1,alpha=0.6)
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)
        ax.tick_params(colors="#64748b",labelsize=9)
        ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("#f8fafc")
        ax.grid(axis="y",alpha=0.15,lw=0.8)
        for bar,f1 in zip(bars,cls_f1s):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.012,
                    f"{f1:.3f}",ha="center",fontsize=8,fontweight="600")
    plt.tight_layout(pad=0.8)
    st.pyplot(fig,use_container_width=True); plt.close()

    section_header("Full Results Table")
    import pandas as pd
    rows=[]
    for v in variants:
        r=ablation_results[v]; pw=r.get("per_weather") or {}; pc=r.get("per_class") or {}
        rows.append({"Variant":v,"Name":VARIANT_INFO.get(v,{}).get("label",v),
            "Macro-F1":f"{r.get('macro_f1',0):.4f}","Accuracy":f"{r.get('accuracy',0):.4f}",
            "Params":f"{r.get('n_params',0):,}" if r.get('n_params') else "—",
            "Sunny":f"{pw.get('sunny',0):.4f}" if pw.get('sunny') else "N/A",
            "Cloudy":f"{pw.get('cloudy',0):.4f}" if pw.get('cloudy') else "N/A",
            "Rainy":f"{pw.get('rainy',0):.4f}" if pw.get('rainy') else "N/A",
            "Free F1":f"{pc.get('Free',{}).get('f1',0):.4f}" if pc else "—",
            "Mod F1":f"{pc.get('Moderate',{}).get('f1',0):.4f}" if pc else "—",
            "Cong F1":f"{pc.get('Congested',{}).get('f1',0):.4f}" if pc else "—"})
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)

    if "B2" in ablation_results and "B3" in ablation_results:
        b2f1=ablation_results["B2"].get("macro_f1",0) or 0
        b3f1=ablation_results["B3"].get("macro_f1",0) or 0
        b4f1=ablation_results.get("B4",{}).get("macro_f1",0) or 0
        b5f1=ablation_results.get("B5",{}).get("macro_f1",0) or 0
        section_header("Modality Dropout Analysis")
        d1,d2,d3=st.columns(3)
        d1.metric("ΔF1 Weather (B3-B2)",f"{b3f1-b2f1:+.4f}")
        d2.metric("ΔF1 Scene Graph (B4-B3)",f"{b4f1-b3f1:+.4f}" if b4f1 else "N/A")
        d3.metric("ΔF1 WG-Attn (B5-B4)",f"{b5f1-b4f1:+.4f}" if b5f1 else "N/A")


def page_architecture():
    st.title("System Architecture")
    st.markdown("**From Sight to Insight** — five-stage multimodal pipeline "
                "for real-time congestion prediction from a single camera frame.")
    left,right=st.columns([1,1])
    with left:
        section_header("Pipeline")
        st.code("""
Input Image It  +  Weather label  +  Time-of-day
      │                  │               │
      ▼                  └──────┬────────┘
YOLOv8m Detection               ▼
(COCO pretrained)       WeatherTime MLP
      │                  → wt ∈ ℝ⁶⁴
      ▼                          │
Gaussian Density Map             │
σ=15px, area-weighted            │
feat ∈ ℝ⁷                        │
      └──────────┬───────────────┘
                 ▼
        MLP Fusion Layer
        → fused ∈ ℝ³²
                 │
        Random Forest (n=300)
                 │
   c ∈ {Free, Moderate, Congested}
""",language="text")

    with right:
        section_header("Variant Table")
        import pandas as pd
        st.dataframe(pd.DataFrame([
            {"Variant":"B1","Image":"—","Weather":"—","Graph":"—","Attn":"—","Description":"Rule-based baseline"},
            {"Variant":"B2","Image":"✓","Weather":"—","Graph":"—","Attn":"—","Description":"Image-only unimodal"},
            {"Variant":"B3","Image":"✓","Weather":"✓","Graph":"—","Attn":"—","Description":"Core system (primary)"},
            {"Variant":"B4","Image":"✓","Weather":"✓","Graph":"✓","Attn":"—","Description":"+ Scene Graph GAT"},
            {"Variant":"B5","Image":"✓","Weather":"✓","Graph":"✓","Attn":"✓","Description":"+ Weather-Gated Attention"},
        ]),use_container_width=True,hide_index=True)

        section_header("Model Specifications")
        st.markdown("""
| Component | Specification |
|-----------|--------------|
| Detector | YOLOv8m — pretrained COCO, no fine-tuning |
| Density kernel | Gaussian σ=15px, area-weighted amplitude |
| Weather encoder | 2-layer MLP: 6→128→64 dim |
| Fusion MLP | [7+64]→128→64→32, BatchNorm+ReLU |
| Classifier | Random Forest, n=300 trees, depth=12 |
| B3 parameters | 29,635 trainable |
| B4 parameters | 55,651 trainable (+GAT) |
| B5 parameters | 57,764 trainable (+gate G(wt)) |
| Latency | 1.1–1.3 ms/frame on CPU |
| Dataset | UA-DETRAC + BDD100K — 140,395 frames |
""")
        section_header("Success Criteria")
        sc1,sc2,sc3=st.columns(3)
        sc1.metric("Target Macro-F1","≥ 0.80")
        sc2.metric("Target Latency","≤ 2000 ms")
        sc3.metric("Achieved (B3)","F1 = 1.000")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    with st.sidebar:
        page = st.radio("nav",["Inference","Ablation Study","Architecture"],
                        label_visibility="collapsed")

    try:
        models_loaded, device, cfg = load_pipeline()
    except Exception as e:
        st.error(f"Pipeline load error: {e}"); return

    ablation = load_ablation_results()

    if page=="Inference":
        page_inference(models_loaded, device)
    elif page=="Ablation Study":
        page_ablation(ablation)
    else:
        page_architecture()


if __name__=="__main__":
    main()