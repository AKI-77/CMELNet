"""Fixed-grid KAN matcher for the bounded local evidence descriptors."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SplineLinear(nn.Module):
    """SiLU base functions plus eight cubic B-splines per input channel."""

    def __init__(self, inputs, outputs):
        super().__init__()
        # Five intervals in [-1, 1], padded by three knots on either side.
        knots = torch.arange(-3, 9) * 0.4 - 1
        self.register_buffer("grid", knots.repeat(inputs, 1))
        self.base_weight = nn.Parameter(torch.empty(outputs, inputs))
        self.spline_weight = nn.Parameter(torch.empty(outputs, inputs, 8))
        self.spline_scaler = nn.Parameter(torch.empty(outputs, inputs))
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
            # Fit small random values at the six interior grid points.
            values = (torch.rand(6, inputs, outputs) - 0.5) * 0.1 / 5
            design = self.basis(self.grid.T[3:-3]).transpose(0, 1)
            coeff = torch.linalg.lstsq(design, values.transpose(0, 1)).solution
            self.spline_weight.copy_(coeff.permute(2, 0, 1))
            nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5))

    def basis(self, x):
        """Cox–de Boor recursion, from interval indicators up to degree 3."""
        x = x.unsqueeze(-1)
        left, right = self.grid.unfold(1, 2, 1).unbind(-1)
        b = ((left <= x) & (x < right)).to(x.dtype)
        for degree in (1, 2, 3):
            spans = self.grid.unfold(1, degree + 2, 1)
            a, b0 = spans[..., 0], spans[..., 1]
            c, d = spans[..., -2], spans[..., -1]
            b = (x - a) / (c - a) * b[..., :-1] + (d - x) / (d - b0) * b[..., 1:]
        return b

    def forward(self, x):
        weights = self.spline_weight * self.spline_scaler[..., None]
        spline = F.linear(self.basis(x).flatten(1), weights.flatten(1))
        return F.linear(F.silu(x), self.base_weight) + spline


class KANMatcher(nn.Module):
    """A single shared KAN layer; retain the training checkpoint key layout."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.layers = nn.Sequential(SplineLinear(inputs, outputs))

    def forward(self, x):
        return self.layers(x)
