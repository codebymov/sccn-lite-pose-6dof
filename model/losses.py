"""Loss functions for the segmentation and color-code stages."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SegLoss(nn.Module):
    """Combined binary cross-entropy and Dice loss for segmentation."""

    def forward(self, logits, target):
        """Compute the segmentation loss.

        Args:
            logits (torch.Tensor): Predicted mask logits of shape
                ``(B, 1, H, W)``.
            target (torch.Tensor): Binary ground-truth mask of shape
                ``(B, 1, H, W)``.

        Returns:
            torch.Tensor: Scalar loss (BCE + Dice).
        """
        bce = F.binary_cross_entropy_with_logits(logits, target)
        prob = torch.sigmoid(logits)
        inter = (prob * target).sum(dim=(1, 2, 3))
        union = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1e-6
        dice = 1 - (2 * inter / union).mean()
        return bce + dice


class CodeLoss(nn.Module):
    """Masked L1 loss on predicted color codes.

    The loss is averaged only over foreground pixels so that background
    regions (which carry no valid color code) do not dilute the signal.
    """

    def forward(self, pred, target, mask):
        """Compute the masked color-code loss.

        Args:
            pred (torch.Tensor): Predicted color codes of shape
                ``(B, 3, H, W)``.
            target (torch.Tensor): Ground-truth color codes of shape
                ``(B, 3, H, W)``.
            mask (torch.Tensor): Binary foreground mask of shape
                ``(B, 1, H, W)``.

        Returns:
            torch.Tensor: Scalar mean L1 loss over foreground pixels.
        """
        diff = (pred - target).abs() * mask
        n = mask.sum().clamp(min=1)
        return diff.sum() / n
