import math
import torch
from torch import nn
from torch.nn import functional as F
from ChangeVF.cross_gating import CrossGatingBlock


class GCCA(nn.Module):
    """Use nearby and distant spatial context to interpret broad appearance changes."""

    def __init__(self, dim, block_size=(8, 8), grid_size=(4, 4), dropout_rate=0.0):
        super().__init__()
        self.dim = dim
        self.block_size = tuple(block_size)
        self.grid_size = tuple(grid_size)
        self.cgb = CrossGatingBlock(
            x_features=dim, num_channels=dim, block_size=self.block_size,
            grid_size=self.grid_size, cin_y=dim, upsample_y=False,
            use_bias=True, use_global_mlp=True, dropout_rate=dropout_rate)
        self.out_proj = nn.Conv2d(3*dim, dim, 1, bias=True)

    def forward(self, current_coarse, previous_change, next_change):
        h, w = current_coarse.shape[-2:]
        multiple_h = math.lcm(self.block_size[0], self.grid_size[0])
        multiple_w = math.lcm(self.block_size[1], self.grid_size[1])
        pad_h, pad_w = (-h) % multiple_h, (-w) % multiple_w
        if pad_h or pad_w:
            previous_change = F.pad(previous_change, (0, pad_w, 0, pad_h), mode='replicate')
            next_change = F.pad(next_change, (0, pad_w, 0, pad_h), mode='replicate')
        previous, following = self.cgb(previous_change, next_change)
        combined = torch.cat([current_coarse, previous[..., :h, :w], following[..., :h, :w]], dim=1)
        return self.out_proj(combined)
