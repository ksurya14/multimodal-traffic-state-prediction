"""
data/dataset.py
===============
PyTorch Dataset that reads from the processed parquet file.

Each sample returns:
  density_features  : Tensor [7]
  weather_input     : Tensor [6]
  label             : Tensor []    int64
  boxes             : list of [x,y,w,h]   (for B4/B5 scene graph)
  classes           : list of str          (for B4/B5 scene graph)
  meta              : dict
"""

import json
import math
from collections import Counter
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

LABEL2IDX   = {"Free": 0, "Moderate": 1, "Congested": 2}
IDX2LABEL   = {v: k for k, v in LABEL2IDX.items()}
WEATHER2IDX = {"sunny": 0, "cloudy": 1, "rainy": 2, "night": 3,
               "foggy": 1, "snowy": 2}   # map foggy→cloudy, snowy→rainy

# Full feature set (B3+): includes vehicle count which correlates with label
FEAT_COLS = ["feat_peak","feat_mean","feat_std","feat_hdr",
             "feat_entropy","feat_vc","feat_wc"]

# Spatial-only features (B2): excludes count to force learning from density shape
FEAT_COLS_SPATIAL = ["feat_peak","feat_mean","feat_std","feat_hdr","feat_entropy"]


class DetracDataset(Dataset):
    def __init__(self, parquet_path: str, split: str = "train",
                 use_weather: bool = True, augment: bool = False,
                 subsample: Optional[float] = None, seed: int = 42,
                 load_boxes: bool = False, spatial_only: bool = False):
        df = pd.read_parquet(parquet_path)
        df = df[df["split"] == split].reset_index(drop=True)
        if subsample is not None and subsample < 1.0:
            df = df.sample(frac=subsample, random_state=seed).reset_index(drop=True)

        self.df          = df
        self.split       = split
        self.use_weather = use_weather
        self.augment     = augment and (split == "train")
        self.load_boxes  = load_boxes

        cols = FEAT_COLS_SPATIAL if spatial_only else FEAT_COLS
        self.density_np = df[cols].values.astype(np.float32)
        self.n_density_features = len(cols)

        # Preload meta as plain Python lists to avoid PyArrow-backed iloc issues
        self.meta_sequence  = df["sequence"].astype(str).tolist()
        self.meta_frame     = df["frame"].astype(int).tolist()
        self.meta_weather   = df["weather"].astype(str).tolist()
        self.meta_scene     = df["scene_type"].astype(str).tolist()
        self.meta_label     = df["congestion_label"].astype(str).tolist()
        self.meta_vc        = df["vehicle_count"].astype(int).tolist()
        self.meta_imgpath   = df["image_path"].astype(str).tolist()                               if "image_path" in df.columns else [""] * len(df)
        self.labels_np  = df["congestion_label"].map(LABEL2IDX).values.astype(np.int64)
        self.weather_np = self._build_weather_matrix(df)

        # Pre-load boxes/classes if needed (B4/B5)
        if load_boxes and "boxes_json" in df.columns:
            self.boxes_list   = [json.loads(b) if isinstance(b,str) else []
                                 for b in df["boxes_json"].tolist()]
            self.classes_list = [json.loads(c) if isinstance(c,str) else []
                                 for c in df["classes_json"].tolist()]
        else:
            self.boxes_list   = None
            self.classes_list = None

        print(f"  [{split:5s}] {len(df):>7,} frames | "
              f"Free={int((self.labels_np==0).sum()):,}  "
              f"Moderate={int((self.labels_np==1).sum()):,}  "
              f"Congested={int((self.labels_np==2).sum()):,}")

    def _build_weather_matrix(self, df):
        mat = np.zeros((len(df), 6), dtype=np.float32)
        for i, row in enumerate(df.itertuples(index=False)):
            w_idx = WEATHER2IDX.get(row.weather, 0)
            mat[i, w_idx] = 1.0
            mat[i, 4] = float(row.time_sin)
            mat[i, 5] = float(row.time_cos)
        return mat

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        density = self.density_np[idx].copy()
        if self.augment:
            density += np.random.normal(0, 0.005, density.shape).astype(np.float32)
            density = np.clip(density, 0, None)

        weather = self.weather_np[idx].copy() if self.use_weather \
                  else np.zeros(6, dtype=np.float32)

        return {
            "density_features": torch.from_numpy(density),
            "weather_input":    torch.from_numpy(weather),
            "label":            torch.tensor(self.labels_np[idx], dtype=torch.long),
            "boxes":            self.boxes_list[idx]   if self.boxes_list   else [],
            "classes":          self.classes_list[idx] if self.classes_list else [],
            "meta": {
                "sequence":         self.meta_sequence[idx],
                "frame":            self.meta_frame[idx],
                "weather":          self.meta_weather[idx],
                "scene_type":       self.meta_scene[idx],
                "congestion_label": self.meta_label[idx],
                "vehicle_count":    self.meta_vc[idx],
                "image_path":       self.meta_imgpath[idx],
            },
        }

    def class_weights(self):
        cnt = Counter(self.labels_np.tolist())
        n   = len(self.labels_np)
        return torch.tensor([n/(3*cnt.get(i,1)) for i in range(3)],
                            dtype=torch.float32)

    def sample_weights(self):
        cw = self.class_weights()
        return cw[torch.from_numpy(self.labels_np)]


def collate_fn(batch):
    return {
        "density_features": torch.stack([b["density_features"] for b in batch]),
        "weather_input":    torch.stack([b["weather_input"]    for b in batch]),
        "label":            torch.stack([b["label"]            for b in batch]),
        "boxes":            [b["boxes"]   for b in batch],
        "classes":          [b["classes"] for b in batch],
        "meta":             [b["meta"]    for b in batch],
    }


def build_dataloaders(parquet_path, batch_size=64, num_workers=0,
                      use_weather=True, subsample=None,
                      balanced=True, load_boxes=False, spatial_only=False):
    train_ds = DetracDataset(parquet_path, "train", use_weather=use_weather,
                             augment=True, subsample=subsample,
                             load_boxes=load_boxes, spatial_only=spatial_only)
    val_ds   = DetracDataset(parquet_path, "val",   use_weather=use_weather,
                             load_boxes=load_boxes, spatial_only=spatial_only)
    test_ds  = DetracDataset(parquet_path, "test",  use_weather=use_weather,
                             load_boxes=load_boxes, spatial_only=spatial_only)

    if balanced:
        sw = train_ds.sample_weights()
        sampler = WeightedRandomSampler(sw, len(sw), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  sampler=sampler, num_workers=num_workers,
                                  collate_fn=collate_fn, pin_memory=False)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  shuffle=True, num_workers=num_workers,
                                  collate_fn=collate_fn)

    val_loader  = DataLoader(val_ds,  batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, collate_fn=collate_fn)
    return train_loader, val_loader, test_loader