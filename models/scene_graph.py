"""
models/scene_graph.py
=====================
Extension B4: Scene Graph with Graph Attention Network (GAT)
Extension B5: Weather-Gated Cross-Attention

B4 encodes inter-vehicle relationships (relative position, scale ratio)
as graph edges processed by a 3-layer GAT.

B5 adds a learned gate G(wt) = σ(Wg·wt) that modulates attention
logits: suppresses unreliable geometric edges in rainy/night conditions.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

CLASS2IDX = {"car": 0, "motorcycle": 1, "bus": 2, "truck": 3}


# ── Node / edge construction ──────────────────────────────────────────────────

def build_graph(boxes: list, classes: list,
                img_w=960, img_h=540,
                max_nodes=30, edge_threshold=0.25
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """
    Build vehicle graph from bounding boxes.

    Node features (8-dim): [cx_norm, cy_norm, w_norm, h_norm, cls(4-hot)]
    Edge features (4-dim): [Δx, Δy, scale_ratio, euclidean_dist]

    Returns node_feats, edge_index, edge_attr, n_valid
    """
    n = min(len(boxes), max_nodes)
    node_f = torch.zeros(max_nodes, 8)

    for i in range(n):
        x, y, w, h = boxes[i][:4]
        cx, cy = (x + w/2)/img_w, (y + h/2)/img_h
        wn, hn = w/img_w, h/img_h
        cls_idx = CLASS2IDX.get(classes[i] if i < len(classes) else "car", 0)
        ohe = torch.zeros(4); ohe[cls_idx] = 1.0
        node_f[i] = torch.tensor([cx, cy, wn, hn, *ohe.tolist()])

    srcs, dsts, edge_attrs = [], [], []
    for i in range(n):
        for j in range(n):
            if i == j: continue
            ci, cj = node_f[i, :2], node_f[j, :2]
            dist = float(torch.norm(ci - cj))
            if dist > edge_threshold: continue
            dx = float(ci[0] - cj[0]); dy = float(ci[1] - cj[1])
            wi = float(node_f[i, 2]) + 1e-6
            wj = float(node_f[j, 2]) + 1e-6
            srcs.append(i); dsts.append(j)
            edge_attrs.append([dx, dy, wi/wj, dist])

    if not srcs:            # isolated → self-loops
        for i in range(n):
            srcs.append(i); dsts.append(i)
            edge_attrs.append([0.0, 0.0, 1.0, 0.0])

    edge_index = torch.tensor([srcs, dsts], dtype=torch.long)
    edge_attr  = torch.tensor(edge_attrs, dtype=torch.float32)
    return node_f, edge_index, edge_attr, n


# ── GAT layer ─────────────────────────────────────────────────────────────────

class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, n_heads=8, dropout=0.1, concat=True):
        super().__init__()
        self.n_heads = n_heads
        self.concat  = concat
        self.head_d  = (out_dim // n_heads) if concat else out_dim
        self.W = nn.Linear(in_dim, self.head_d * n_heads, bias=False)
        self.a = nn.Parameter(torch.empty(n_heads, 2 * self.head_d))
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a.data)

    def forward(self, x, edge_index, gate=None):
        N = x.size(0)
        h = self.W(x).view(N, self.n_heads, self.head_d)
        src, dst = edge_index[0], edge_index[1]
        cat = torch.cat([h[src], h[dst]], dim=-1)          # [E,H,2D]
        e   = F.leaky_relu((cat * self.a.unsqueeze(0)).sum(-1), 0.2)  # [E,H]
        if gate is not None:
            e = e * gate.unsqueeze(-1)

        # softmax per destination node
        exp_e = e.exp()
        denom = torch.zeros(N, self.n_heads, device=x.device)
        denom.scatter_add_(0, dst.unsqueeze(1).expand_as(exp_e), exp_e)
        alpha = exp_e / (denom[dst] + 1e-10)
        alpha = self.drop(alpha)

        out = torch.zeros(N, self.n_heads, self.head_d, device=x.device)
        out.scatter_add_(0,
            dst.unsqueeze(1).unsqueeze(2).expand_as(alpha.unsqueeze(-1) * h[src]),
            alpha.unsqueeze(-1) * h[src])

        return out.view(N, -1) if self.concat else out.mean(1)


# ── Scene graph encoder ───────────────────────────────────────────────────────

class SceneGraphEncoder(nn.Module):
    """3-layer GAT → mean pooling → graph embedding."""
    def __init__(self, node_dim=8, hidden_dim=64, n_heads=8,
                 n_layers=3, output_dim=32, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(node_dim, hidden_dim)
        self.gats = nn.ModuleList()
        for i in range(n_layers):
            concat = (i < n_layers - 1)
            out_d  = hidden_dim if concat else output_dim
            self.gats.append(GATLayer(hidden_dim, out_d, n_heads, dropout, concat))
        self.drop = nn.Dropout(dropout)
        self.output_dim = output_dim

    def forward(self, node_feats, edge_index, n_valid, gate=None):
        x = F.relu(self.proj(node_feats[:n_valid]))
        for gat in self.gats:
            x = F.elu(gat(x, edge_index, gate))
            x = self.drop(x)
        return x.mean(0)   # [output_dim]


# ── Weather-Gated Attention (B5) ──────────────────────────────────────────────

class WeatherGate(nn.Module):
    """G(wt) = σ(Wg·wt+bg) – scalar gate broadcast to all edges."""
    def __init__(self, weather_dim=64, hidden=32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(weather_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 1), nn.Sigmoid())

    def forward(self, weather_emb, n_edges):
        g = self.mlp(weather_emb.unsqueeze(0)).squeeze()   # scalar
        return g.expand(n_edges)
