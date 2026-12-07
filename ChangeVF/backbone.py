import torch
import torch.nn as nn
from ChangeVF.restormer import TransformerBlock


class FusionBackbone(nn.Module):
    """Encode complementary source content and reconstruct fused frames."""
    def __init__(
        self,
        dim=32,
        num_blocks=4,
        head=8,
        ffn_expansion_factor=2,
        bias=False,
        LayerNorm_type="WithBias"
    ):
        super(FusionBackbone, self).__init__()

        self.encoder_1 = nn.Sequential(
            nn.Conv2d(3, dim, kernel_size=3, stride=1, padding=1, bias=bias),
            *[
                TransformerBlock(
                    dim=dim,
                    num_heads=head,
                    ffn_expansion_factor=ffn_expansion_factor,
                    bias=bias,
                    LayerNorm_type=LayerNorm_type,
                )
                for _ in range(num_blocks)
            ],
        )

        self.encoder_2 = nn.Sequential(
            nn.Conv2d(3, dim, kernel_size=3, stride=1, padding=1, bias=bias),
            *[
                TransformerBlock(
                    dim=dim,
                    num_heads=head,
                    ffn_expansion_factor=ffn_expansion_factor,
                    bias=bias,
                    LayerNorm_type=LayerNorm_type,
                )
                for _ in range(num_blocks)
            ],
        )


        self.decoder = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, stride=1, padding=1, bias=bias),
            *[
                TransformerBlock(
                    dim=dim,
                    num_heads=head,
                    ffn_expansion_factor=ffn_expansion_factor,
                    bias=bias,
                    LayerNorm_type=LayerNorm_type,
                )
                for _ in range(num_blocks)
            ],
            nn.Conv2d(dim, 3, kernel_size=3, stride=1, padding=1, bias=bias),
            nn.Sigmoid(),
        )

    def forward(self, features1, features2):
        """
        features1, features2: [B, 3C, H, W]
        Output: [B, 3, H, W]
        """

        fused = torch.cat([features1, features2], dim=1)
        fused = self.decoder(fused)
        return fused
