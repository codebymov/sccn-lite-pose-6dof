"""Quick sanity check: ``python -m model``."""

import torch

from .sccn import SCCNLite


def main():
    """Instantiate the model and run a forward pass on random tensors."""
    model = SCCNLite()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"SCCNLite -- trainable params: {n_params:,}")

    img = torch.randn(2, 3, 480, 640)
    crop = torch.randn(2, 3, SCCNLite.CROP_SIZE, SCCNLite.CROP_SIZE)

    seg, codes = model(img, crop)
    print(f"seg   shape: {seg.shape}")    # (2, 1, 480, 640)
    print(f"codes shape: {codes.shape}")  # (2, 3, 128, 128)


if __name__ == "__main__":
    main()
