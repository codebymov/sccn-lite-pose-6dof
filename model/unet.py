"""Lightweight UNet backbone used by both stages of the pose network."""

import torch.nn as nn

from .blocks import ConvBnRelu, DownBlock, UpBlock


class TinyUNet(nn.Module):
    """Lightweight UNet (~3M parameters).

    The encoder doubles the channel count at every stage
    (``in_ch -> base -> base*2 -> base*4 -> base*8``) and the decoder
    mirrors it. A 1x1 convolution maps the final features to ``out_ch``.

    Args:
        in_ch (int): Number of input channels. Defaults to 3.
        out_ch (int): Number of output channels. Defaults to 3.
        base (int): Channel width of the first encoder stage. Defaults to 32.
    """

    def __init__(self, in_ch=3, out_ch=3, base=32):
        """Build the encoder, bottleneck, decoder and output head."""
        super().__init__()
        b = base
        self.d1 = DownBlock(in_ch, b)
        self.d2 = DownBlock(b, b * 2)
        self.d3 = DownBlock(b * 2, b * 4)
        self.d4 = DownBlock(b * 4, b * 8)

        self.bottleneck = nn.Sequential(
            ConvBnRelu(b * 8, b * 16),
            ConvBnRelu(b * 16, b * 16),
        )

        self.u4 = UpBlock(b * 16, b * 8, b * 8)
        self.u3 = UpBlock(b * 8, b * 4, b * 4)
        self.u2 = UpBlock(b * 4, b * 2, b * 2)
        self.u1 = UpBlock(b * 2, b, b)

        self.head = nn.Conv2d(b, out_ch, kernel_size=1)

    def forward(self, x):
        """Run the full encoder-decoder pass.

        Args:
            x (torch.Tensor): Input tensor of shape ``(B, in_ch, H, W)``.

        Returns:
            torch.Tensor: Output tensor of shape ``(B, out_ch, H, W)``.
        """
        x, s1 = self.d1(x)
        x, s2 = self.d2(x)
        x, s3 = self.d3(x)
        x, s4 = self.d4(x)
        x = self.bottleneck(x)
        x = self.u4(x, s4)
        x = self.u3(x, s3)
        x = self.u2(x, s2)
        x = self.u1(x, s1)
        return self.head(x)
