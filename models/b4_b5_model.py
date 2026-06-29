"""
models/b4_b5_model.py
=====================
B4: MultimodalTrafficModel + Scene Graph GAT
B5: B4 + Weather-Gated Cross-Attention

These variants extend B3 by adding inter-vehicle relationship
encoding via a 3-layer GAT over per-frame bounding boxes.

Since the dataset stores boxes_json per frame, we parse them
at training time to build the scene graph on the fly.
"""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.weather_encoder import WeatherTimeEncoder
from models.fusion import FusionMLP
from models.scene_graph import SceneGraphEncoder, WeatherGate, build_graph

CLASS2IDX = {"car": 0, "motorcycle": 1, "bus": 2, "truck": 3}


class B4Model(nn.Module):
    """
    B4: density + weather + scene graph → RF classifier
    Scene graph embedding (32-dim) is concatenated to fused features.
    """

    def __init__(self, n_classes=3,
                 weather_encoder_cfg=None,
                 fusion_cfg=None,
                 graph_cfg=None):
        super().__init__()

        wenc_cfg   = weather_encoder_cfg or {}
        self.weather_encoder = WeatherTimeEncoder(**wenc_cfg)
        self.weather_dim     = self.weather_encoder.output_dim

        fus_cfg = fusion_cfg or {}
        self.fusion = FusionMLP(**fus_cfg)

        gcfg = graph_cfg or {}
        self.graph_encoder = SceneGraphEncoder(
            node_dim   = gcfg.get("node_dim",   8),
            hidden_dim = gcfg.get("hidden_dim", 64),
            n_heads    = gcfg.get("n_heads",    8),
            n_layers   = gcfg.get("n_layers",   3),
            output_dim = gcfg.get("output_dim", 32),
            dropout    = gcfg.get("dropout",    0.1),
        )

        # Final head: fused (32) + graph (32) → n_classes
        fused_dim = self.fusion.output_dim + self.graph_encoder.output_dim
        self.head = nn.Linear(fused_dim, n_classes)

    def forward(self, density, weather_input,
                boxes_list=None, classes_list=None):
        """
        density       : [B, 7]
        weather_input : [B, 6]
        boxes_list    : list of B box lists (may be None → zero graph)
        classes_list  : list of B class lists
        """
        wemb  = self.weather_encoder(weather_input)
        fused = self.fusion(density, wemb)

        B = density.size(0)
        graph_embs = []
        for i in range(B):
            boxes   = boxes_list[i]   if boxes_list   else []
            classes = classes_list[i] if classes_list else []
            if boxes:
                nf, ei, ea, n_valid = build_graph(boxes, classes)
                nf = nf.to(density.device)
                ei = ei.to(density.device)
                g_emb = self.graph_encoder(nf, ei, n_valid)
            else:
                g_emb = torch.zeros(self.graph_encoder.output_dim,
                                    device=density.device)
            graph_embs.append(g_emb)

        graph_emb = torch.stack(graph_embs)       # [B, 32]
        combined  = torch.cat([fused, graph_emb], dim=-1)  # [B, 64]
        logits    = self.head(combined)

        return {"logits": logits, "fused": combined,
                "weather_emb": wemb}

    def n_params(self):
        total = sum(p.numel() for p in self.parameters())
        train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": train}


class B5Model(nn.Module):
    """
    B5: B4 + Weather-Gated Cross-Attention
    Gate G(wt) modulates GAT edge attention logits.
    Suppresses geometric edges under rainy/night conditions.
    """

    def __init__(self, n_classes=3,
                 weather_encoder_cfg=None,
                 fusion_cfg=None,
                 graph_cfg=None):
        super().__init__()

        wenc_cfg = weather_encoder_cfg or {}
        self.weather_encoder = WeatherTimeEncoder(**wenc_cfg)
        self.weather_dim     = self.weather_encoder.output_dim

        fus_cfg = fusion_cfg or {}
        self.fusion = FusionMLP(**fus_cfg)

        gcfg = graph_cfg or {}
        self.graph_encoder = SceneGraphEncoder(
            node_dim   = gcfg.get("node_dim",   8),
            hidden_dim = gcfg.get("hidden_dim", 64),
            n_heads    = gcfg.get("n_heads",    8),
            n_layers   = gcfg.get("n_layers",   3),
            output_dim = gcfg.get("output_dim", 32),
            dropout    = gcfg.get("dropout",    0.1),
        )

        # Weather gate: wt (64) → scalar gate per edge
        self.weather_gate = WeatherGate(
            weather_dim = self.weather_dim,
            hidden      = gcfg.get("gate_hidden", 32),
        )

        fused_dim = self.fusion.output_dim + self.graph_encoder.output_dim
        self.head = nn.Linear(fused_dim, n_classes)

    def forward(self, density, weather_input,
                boxes_list=None, classes_list=None):
        wemb  = self.weather_encoder(weather_input)
        fused = self.fusion(density, wemb)

        B = density.size(0)
        graph_embs = []
        for i in range(B):
            boxes   = boxes_list[i]   if boxes_list   else []
            classes = classes_list[i] if classes_list else []
            if boxes:
                nf, ei, ea, n_valid = build_graph(boxes, classes)
                nf = nf.to(density.device)
                ei = ei.to(density.device)
                # Weather gate modulates edge attention
                gate  = self.weather_gate(wemb[i], ei.size(1))
                g_emb = self.graph_encoder(nf, ei, n_valid, gate=gate)
            else:
                g_emb = torch.zeros(self.graph_encoder.output_dim,
                                    device=density.device)
            graph_embs.append(g_emb)

        graph_emb = torch.stack(graph_embs)
        combined  = torch.cat([fused, graph_emb], dim=-1)
        logits    = self.head(combined)

        return {"logits": logits, "fused": combined,
                "weather_emb": wemb}

    def n_params(self):
        total = sum(p.numel() for p in self.parameters())
        train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": train}