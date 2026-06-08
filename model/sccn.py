"""Full SCCN-lite two-stage 6D pose estimation model."""

import torch
import torch.nn as nn

from .unet import TinyUNet


class SCCNLite(nn.Module):
    """Two-stage Sparse Color-Code Net (lite).

    The model runs in two stages:

    * **Stage 1** -- a segmentation UNet predicts a foreground mask.
    * **Stage 2** -- a color-code UNet predicts RGB color codes for the
      masked object region.

    The color codes encode 3D point locations on the object surface::

        code_r = (X - X_min) / (X_max - X_min)
        code_g = (Y - Y_min) / (Y_max - Y_min)
        code_b = (Z - Z_min) / (Z_max - Z_min)

    At inference, predicted codes are matched against a pre-built codebook
    (sampled object surface points) and PnP gives the 6D pose.

    Attributes:
        seg_net (TinyUNet): Stage 1 segmentation network.
        code_net (TinyUNet): Stage 2 color-code regression network.
    """

    CROP_SIZE = 128  #: int: Crop side length (pixels) fed to the code UNet.

    def __init__(self):
        """Build the segmentation and color-code sub-networks."""
        super().__init__()
        # Stage 1: segmentation (3 -> 1 logit channel).
        self.seg_net = TinyUNet(in_ch=3, out_ch=1, base=32)
        # Stage 2: color-code regression (3 -> 3 RGB codes), sigmoid output.
        self.code_net = TinyUNet(in_ch=3, out_ch=3, base=32)

    def segment(self, img):
        """Predict a foreground segmentation mask (stage 1).

        Args:
            img (torch.Tensor): Full image of shape ``(B, 3, H, W)`` with
                float values in ``[0, 1]``.

        Returns:
            torch.Tensor: Mask logits of shape ``(B, 1, H, W)``.
        """
        return self.seg_net(img)

    def predict_codes(self, crop):
        """Predict per-pixel RGB color codes (stage 2).

        Args:
            crop (torch.Tensor): Object crop of shape
                ``(B, 3, CROP_SIZE, CROP_SIZE)``.

        Returns:
            torch.Tensor: Color codes in ``[0, 1]`` of shape
            ``(B, 3, CROP_SIZE, CROP_SIZE)``.
        """
        return torch.sigmoid(self.code_net(crop))

    def forward(self, img, crop=None):
        """Run both stages.

        Args:
            img (torch.Tensor): Full image of shape ``(B, 3, H, W)``.
            crop (torch.Tensor, optional): Object crop of shape
                ``(B, 3, CROP_SIZE, CROP_SIZE)``. When ``None`` the
                color-code stage is skipped. Defaults to None.

        Returns:
            tuple[torch.Tensor, torch.Tensor | None]: A pair
            ``(seg_logits, code_pred)`` where ``seg_logits`` has shape
            ``(B, 1, H, W)`` and ``code_pred`` has shape
            ``(B, 3, CROP_SIZE, CROP_SIZE)`` or is ``None`` if no crop was
            supplied.
        """
        seg_logits = self.segment(img)
        code_pred = self.predict_codes(crop) if crop is not None else None
        return seg_logits, code_pred
