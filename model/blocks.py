"""Reusable UNet building blocks.

This module collects the small, composable convolutional blocks used to
assemble the :class:`~model.unet.TinyUNet` encoder/decoder. Keeping them
separate makes the individual pieces easy to test and reuse.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBnRelu(nn.Module):
    """Convolution followed by batch normalisation and a ReLU activation.

    Args:
        in_ch (int): Number of input channels.
        out_ch (int): Number of output channels.
        kernel (int): Square convolution kernel size. Defaults to 3.
        pad (int): Zero-padding added to both sides of the input.
            Defaults to 1.
    """

    def __init__(self, in_ch, out_ch, kernel=3, pad=1):
        """Build the conv-bn-relu sequence."""
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=pad, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        """Apply the block.

        Args:
            x (torch.Tensor): Input tensor of shape ``(B, in_ch, H, W)``.

        Returns:
            torch.Tensor: Output tensor of shape ``(B, out_ch, H, W)``.
        """
        return self.block(x)


class DownBlock(nn.Module):
    """Encoder block: two convolutions followed by 2x max pooling.

    Args:
        in_ch (int): Number of input channels.
        out_ch (int): Number of output channels.
    """

    def __init__(self, in_ch, out_ch):
        """Build the double convolution and pooling layers."""
        super().__init__()
        self.conv = nn.Sequential(
            ConvBnRelu(in_ch, out_ch),
            ConvBnRelu(out_ch, out_ch),
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        """Run the convolutions and downsample.

        Args:
            x (torch.Tensor): Input tensor of shape ``(B, in_ch, H, W)``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: A pair
            ``(pooled, skip)`` where ``pooled`` is the downsampled feature
            map ``(B, out_ch, H/2, W/2)`` and ``skip`` is the pre-pooling
            feature map ``(B, out_ch, H, W)`` for the decoder skip
            connection.
        """
        feat = self.conv(x)
        return self.pool(feat), feat


class UpBlock(nn.Module):
    """Decoder block: transposed convolution, skip concat, two convolutions.

    Args:
        in_ch (int): Number of input channels from the layer below.
        skip_ch (int): Number of channels in the skip connection.
        out_ch (int): Number of output channels.
    """

    def __init__(self, in_ch, skip_ch, out_ch):
        """Build the upsampling and double convolution layers."""
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            ConvBnRelu(out_ch + skip_ch, out_ch),
            ConvBnRelu(out_ch, out_ch),
        )

    def forward(self, x, skip):
        """Upsample, align with the skip tensor, concatenate and convolve.

        Args:
            x (torch.Tensor): Input from the layer below, shape
                ``(B, in_ch, H, W)``.
            skip (torch.Tensor): Skip connection from the matching encoder
                block, shape ``(B, skip_ch, H', W')``.

        Returns:
            torch.Tensor: Output tensor of shape ``(B, out_ch, H', W')``.
        """
        x = self.up(x)
        # Handle odd spatial dimensions by resizing to the skip tensor.
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear",
                              align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)
