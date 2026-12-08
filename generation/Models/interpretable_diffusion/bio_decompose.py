"""Bio-Decompose: gated spectrum and residual base-band paths of a decoder block."""
import math

import torch
from torch import nn
from einops import rearrange, reduce


def bio_decompose(x, proj, seasonal, trend_map):
    """Split decoder features [B,L,H] into trend [B,L,1] and season [B,L,H].

    DecoderBlock owns the three projections so historical state_dict keys
    and initialization order stay the same. Gradients flow through both uses
    of season in the original implementation.
    """
    x1, x2 = proj(x).chunk(2, dim=1)
    season = seasonal(x2)
    trend = trend_map(x1 - season)
    return trend, season


class FourierLayer(nn.Module):
    """
    Model seasonality of time series using the inverse DFT.
    支持两种模式：
        - 'gate': 原始门控模式（完整设计）
        - 'none': 无门控，保留所有频率（消融基线）
    """
    def __init__(self, d_model, low_freq=1, factor=1, mode='gate'):
        super().__init__()
        self.d_model = d_model
        self.factor = factor
        self.low_freq = low_freq
        self.mode = mode

        # 只有 mode='gate' 时才需要门控投影
        if mode == 'gate':
            self.gate_proj = nn.Linear(d_model, d_model)
        else:
            self.gate_proj = None

    def forward(self, x):
        """
        x: (b, t, d)
        """
        b, t, d = x.shape

        # ===== 1. FFT（两种模式共享）=====
        x_freq = torch.fft.rfft(x, dim=1)  # (b, f, d)

        # 去低频
        if t % 2 == 0:
            x_freq = x_freq[:, self.low_freq:-1]
        else:
            x_freq = x_freq[:, self.low_freq:]

        # ===== 2. 频率门控（核心差异）=====
        if self.mode == 'gate':
            gate = self.gate_proj(x.mean(dim=1))  # (b, d)
            gate = torch.sigmoid(gate)             # (b, d)
            gate = gate.unsqueeze(1)               # (b, 1, d)
            x_freq = x_freq * gate
        # else: mode == 'none'，不做任何处理，保持所有频率

        # ===== 3. IFFT（两种模式共享）=====
        full_freq = torch.zeros(
            b, t // 2 + 1, d,
            device=x.device,
            dtype=x_freq.dtype
        )

        if t % 2 == 0:
            full_freq[:, self.low_freq:-1] = x_freq
        else:
            full_freq[:, self.low_freq:] = x_freq

        x_time = torch.fft.irfft(full_freq, n=t, dim=1)
        return x_time


    def extrapolate(self, x_freq, f, t):
        x_freq = torch.cat([x_freq, x_freq.conj()], dim=1)
        f = torch.cat([f, -f], dim=1)
        t = rearrange(torch.arange(t, dtype=torch.float),
                      't -> () () t ()').to(x_freq.device)

        amp = rearrange(x_freq.abs(), 'b f d -> b f () d')
        phase = rearrange(x_freq.angle(), 'b f d -> b f () d')
        x_time = amp * torch.cos(2 * math.pi * f * t + phase)
        return reduce(x_time, 'b f t d -> b t d', 'sum')

    def topk_freq(self, x_freq):
        length = x_freq.shape[1]
        top_k = int(self.factor * math.log(length))
        values, indices = torch.topk(x_freq.abs(), top_k, dim=1, largest=True, sorted=True)
        mesh_a, mesh_b = torch.meshgrid(torch.arange(x_freq.size(0)), torch.arange(x_freq.size(2)), indexing='ij')
        index_tuple = (mesh_a.unsqueeze(1), indices, mesh_b.unsqueeze(1))
        x_freq = x_freq[index_tuple]
        return x_freq, index_tuple
