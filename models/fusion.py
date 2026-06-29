"""
models/fusion.py
================
Multimodal MLP fusion:
  density_features [B,7] + weather_embedding [B,64]
  → concat [B,71]
  → MLP → fused [B,32]
  → linear → logits [B,3]

Trained end-to-end with cross-entropy.
Fused features also collected separately for Random Forest training.
"""

from typing import List, Optional

import torch
import torch.nn as nn

from models.weather_encoder import WeatherTimeEncoder


class FusionMLP(nn.Module):
    def __init__(self, density_dim=7, weather_dim=64,
                 hidden_dims: List[int] = None, output_dim=32, dropout=0.2):
        super().__init__()
        hidden_dims = hidden_dims or [128, 64]
        layers, in_d = [], density_dim + weather_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), nn.BatchNorm1d(h),
                       nn.ReLU(inplace=True), nn.Dropout(dropout)]
            in_d = h
        layers += [nn.Linear(in_d, output_dim), nn.LayerNorm(output_dim)]
        self.mlp = nn.Sequential(*layers)
        self.output_dim = output_dim
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, density: torch.Tensor, weather_emb: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([density, weather_emb], dim=-1))


class MultimodalTrafficModel(nn.Module):
    """
    Full pipeline:  WeatherEncoder → FusionMLP → ClassificationHead

    use_weather=False zeros the weather branch (B2 ablation).
    """
    def __init__(self, n_classes=3, use_weather=True,
                 weather_encoder_cfg: Optional[dict] = None,
                 fusion_cfg: Optional[dict] = None):
        super().__init__()
        self.use_weather = use_weather

        wenc_cfg = weather_encoder_cfg or {}
        self.weather_encoder = WeatherTimeEncoder(**wenc_cfg)
        self.weather_dim = self.weather_encoder.output_dim

        fus_cfg = fusion_cfg or {}
        self.fusion = FusionMLP(**fus_cfg)

        self.head = nn.Linear(self.fusion.output_dim, n_classes)

    def forward(self, density: torch.Tensor,
                weather_input: torch.Tensor) -> dict:
        if self.use_weather:
            wemb = self.weather_encoder(weather_input)
        else:
            wemb = torch.zeros(density.size(0), self.weather_dim,
                               device=density.device)
        fused  = self.fusion(density, wemb)
        logits = self.head(fused)
        return {"logits": logits, "fused": fused, "weather_emb": wemb}

    def n_params(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": train}