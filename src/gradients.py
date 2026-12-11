"""Spatio-temporal image gradients (Ix, Iy, It) for optical flow.

Computes centered spatial derivatives averaged across both frames I0 and I1,
and the temporal difference It = I1 - I0.
"""

import numpy as np


def compute_gradients(I0, I1):
    """Compute spatial (Ix, Iy) and temporal (It) derivatives between I0 and I1.

    Parameters
    ----------
    I0, I1 : (H, W) float arrays
        Two consecutive grayscale frames of identical shape.

    Returns
    -------
    Ix, Iy, It : tuple of (H, W) float64 ndarrays
        Horizontal, vertical, and temporal intensity gradients.
    """
    I0 = np.asarray(I0, dtype=np.float64)
    I1 = np.asarray(I1, dtype=np.float64)

    if I0.shape != I1.shape:
        raise ValueError(f"Frame shapes differ: {I0.shape} vs {I1.shape}")
    if I0.ndim != 2:
        raise ValueError(f"Expected 2D grayscale frames, got shape {I0.shape}")

    # np.gradient returns [d/dy, d/dx] for a 2D array (rows = y, cols = x).
    Iy0, Ix0 = np.gradient(I0)
    Iy1, Ix1 = np.gradient(I1)

    Ix = 0.5 * (Ix0 + Ix1)
    Iy = 0.5 * (Iy0 + Iy1)
    It = I1 - I0

    return Ix, Iy, It
