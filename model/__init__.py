"""Lightweight SCCN-style 6D pose estimation network.

Architecture (simplified from Sparse Color-Code Net, SCCN):

1. UNet backbone  -> segmentation mask + bounding box
2. Crop + resize detected region
3. Second UNet    -> dense color-code regression per pixel
4. PnP solver     -> 6D pose (R, t) from 2D-3D correspondences

Color-code representation:
    Each point on the 3D object surface is assigned a unique RGB color
    derived from its normalized (x, y, z) coordinates. The network learns
    to predict these colors per pixel, establishing 2D-to-3D
    correspondences that PnP can solve analytically.

The implementation is split into focused submodules:

* :mod:`model.blocks` -- reusable UNet building blocks.
* :mod:`model.unet` -- the :class:`~model.unet.TinyUNet` backbone.
* :mod:`model.sccn` -- the full :class:`~model.sccn.SCCNLite` model.
* :mod:`model.losses` -- segmentation and color-code loss functions.
* :mod:`model.codebook` -- color codebook construction.
"""

from .blocks import ConvBnRelu, DownBlock, UpBlock
from .codebook import build_codebook
from .losses import CodeLoss, SegLoss
from .sccn import SCCNLite
from .unet import TinyUNet

__all__ = [
    "ConvBnRelu",
    "DownBlock",
    "UpBlock",
    "TinyUNet",
    "SCCNLite",
    "SegLoss",
    "CodeLoss",
    "build_codebook",
]
