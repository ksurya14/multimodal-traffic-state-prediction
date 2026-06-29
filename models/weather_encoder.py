"""
models/weather_encoder.py
=========================
Two-layer MLP: [one-hot weather (4) | sin/cos time (2)] → wt ∈ R^64
"""

import math
import numpy as np
import torch
import torch.nn as nn

WEATHER2IDX = {"sunny": 0, "cloudy": 1, "rainy": 2, "night": 3}


class WeatherTimeEncoder(nn.Module):
    """
    Input:  x ∈ R^{B×6}  (4 one-hot + 2 sinusoidal)
    Output: wt ∈ R^{B×output_dim}
    """
    def __init__(self, input_dim=6, hidden_dim=128, output_dim=64,
                 num_layers=2, dropout=0.1):
        super().__init__()
        layers = []
        in_d = input_dim
        for _ in range(num_layers - 1):
            layers += [nn.Linear(in_d, hidden_dim),
                       nn.BatchNorm1d(hidden_dim),
                       nn.ReLU(inplace=True),
                       nn.Dropout(dropout)]
            in_d = hidden_dim
        layers += [nn.Linear(in_d, output_dim), nn.LayerNorm(output_dim)]
        self.mlp = nn.Sequential(*layers)
        self.output_dim = output_dim
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


# ── standalone helpers ────────────────────────────────────────────────────────

def encode_weather_time(weather: str, hour: float) -> np.ndarray:
    """Return 6-dim numpy vector for a single (weather, hour) pair."""
    v = np.zeros(6, dtype=np.float32)
    v[WEATHER2IDX.get(weather, 0)] = 1.0
    v[4] = math.sin(2 * math.pi * hour / 24)
    v[5] = math.cos(2 * math.pi * hour / 24)
    return v


def batch_encode(weathers: list, hours: list, device="cpu") -> torch.Tensor:
    arr = np.stack([encode_weather_time(w, h) for w, h in zip(weathers, hours)])
    return torch.tensor(arr, dtype=torch.float32, device=device)