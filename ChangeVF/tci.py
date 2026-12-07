import torch
from torch import nn
from torch.nn import functional as F
from ChangeVF.gcca import GCCA
from ChangeVF.sdra import SDRA


class GaussianLowPass(nn.Module):
    """Separate broad scene appearance from local object structure and texture."""

    def __init__(self, kernel_size=5, sigma=1.0):
        super().__init__()
        radius = kernel_size // 2
        coordinates = torch.arange(-radius, radius+1, dtype=torch.float32)
        yy, xx = torch.meshgrid(coordinates, coordinates, indexing='ij')
        kernel = torch.exp(-(xx.square()+yy.square())/(2*sigma**2))
        self.register_buffer('kernel', (kernel/kernel.sum())[None, None])
        self.kernel_size = kernel_size

    def forward(self, features):
        b, t, c, h, w = features.shape
        flat = features.reshape(b*t, c, h, w)
        pad = self.kernel_size // 2
        if pad:
            mode = 'reflect' if h > pad and w > pad else 'replicate'
            flat = F.pad(flat, (pad, pad, pad, pad), mode=mode)
        weight = self.kernel.to(flat).expand(c, 1, -1, -1)
        coarse = F.conv2d(flat, weight, groups=c).reshape(b, t, c, h, w)
        return coarse, features-coarse


class TCI(nn.Module):
    """Relate current content to coarse scene changes and fine detail changes before fusion."""

    def __init__(self, dim, num_heads=4, gaussian_kernel_size=5, gaussian_sigma=1.0,
                 window_size=16, block_size=(8, 8), grid_size=(4, 4),
                 dropout=0.0):
        super().__init__()
        self.dim = dim
        self.decomposition = GaussianLowPass(gaussian_kernel_size, gaussian_sigma)
        self.gcca = GCCA(dim, block_size, grid_size, dropout)
        self.sdra = SDRA(dim, num_heads, window_size)
        self.response_encoding = nn.Conv2d(2*dim, dim, 1, bias=True)

    @staticmethod
    def _flatten_time(feature):
        b, t, c, h, w = feature.shape
        return feature.reshape(b*t, c, h, w)

    @staticmethod
    def _restore_time(feature, b, t):
        _, c, h, w = feature.shape
        return feature.reshape(b, t, c, h, w)

    def forward_single(self, features):
        b, t, _, _, _ = features.shape
        coarse, detail = self.decomposition(features)
        coarse_prev = coarse[:, 1:-1]-coarse[:, :-2]
        coarse_next = coarse[:, 2:]-coarse[:, 1:-1]
        detail_prev = detail[:, 1:-1]-detail[:, :-2]
        detail_next = detail[:, 2:]-detail[:, 1:-1]
        coarse_response = self.gcca(self._flatten_time(coarse[:, 1:-1]),
                                             self._flatten_time(coarse_prev),
                                             self._flatten_time(coarse_next))
        detail_response = self.sdra(self._flatten_time(detail[:, 1:-1]),
                                             self._flatten_time(detail_next),
                                             self._flatten_time(detail_prev))
        encoded = self.response_encoding(torch.cat([coarse_response, detail_response], dim=1))
        encoded = self._restore_time(encoded, b, t-2)
        return encoded

    def forward(self, ir_features, vis_features):
        return (self.forward_single(ir_features),
                self.forward_single(vis_features))
