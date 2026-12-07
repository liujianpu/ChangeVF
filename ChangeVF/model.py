import torch
from torch import nn

from ChangeVF.backbone import FusionBackbone
from ChangeVF.tci import TCI


class ChangeVF(nn.Module):
    """Preserve complementary content and its distinct changes in a coherent sequence."""
    def __init__(self, dim=32, num_blocks=4, head=8, ffn_expansion_factor=2,
                 bias=False, LayerNorm_type='WithBias', tci=None):
        super().__init__()
        self.backbone = FusionBackbone(dim, num_blocks, head, ffn_expansion_factor,
                                   bias, LayerNorm_type)
        self.tci = TCI(dim=dim, **({} if tci is None else tci))

    def forward(self, infrared, visible):
        b, t, _, h, w = infrared.shape
        ir = self.backbone.encoder_1(infrared.reshape(b*t, 3, h, w))
        vis = self.backbone.encoder_2(visible.reshape(b*t, 3, h, w))
        c = ir.shape[1]
        ir, vis = self.tci(ir.reshape(b, t, c, h, w), vis.reshape(b, t, c, h, w))
        inputs = torch.cat([ir, vis], dim=2).reshape(b*(t-2), 2*c, h, w)
        return self.backbone.decoder(inputs).reshape(b, t-2, 3, h, w)
