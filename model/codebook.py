"""Build the color codebook that links surface points to RGB codes."""

import numpy as np


def build_codebook(vertices):
    """Build a color codebook from object mesh vertices.

    Each vertex is normalised into the unit cube and the normalised
    coordinates double as an RGB color code, establishing the 3D-to-color
    correspondence used at inference time.

    Args:
        vertices (numpy.ndarray): Object mesh vertices of shape ``(N, 3)``
            holding XYZ coordinates.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        A 4-tuple ``(norm, rgb, lo, rng)`` where:

        * ``norm`` -- ``(N, 3)`` normalised XYZ coordinates in ``[0, 1]``.
        * ``rgb`` -- ``(N, 3)`` uint8 RGB colors.
        * ``lo`` -- ``(3,)`` per-axis minimum, needed to invert the
          normalisation.
        * ``rng`` -- ``(3,)`` per-axis range, needed to invert the
          normalisation.
    """
    lo = vertices.min(axis=0)
    hi = vertices.max(axis=0)
    rng = (hi - lo).clip(min=1e-6)
    norm = (vertices - lo) / rng          # (N, 3) in [0, 1]
    rgb = (norm * 255).astype(np.uint8)
    return norm, rgb, lo, rng
