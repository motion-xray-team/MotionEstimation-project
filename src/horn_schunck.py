"""Horn-Schunck global optical flow (1981).

Assumption: the flow field (u, v) varies smoothly across the entire image.

Horn-Schunck minimizes a global energy combining two terms:
    1. Data term (brightness constancy): (Ix * u + Iy * v + It)^2
    2. Smoothness term: alpha^2 * (|grad u|^2 + |grad v|^2)

The Euler-Lagrange equations lead to a simple Jacobi iterative update:

    u_new = u_bar - Ix * (Ix * u_bar + Iy * v_bar + It) / (alpha^2 + Ix^2 + Iy^2)
    v_new = v_bar - Iy * (Ix * u_bar + Iy * v_bar + It) / (alpha^2 + Ix^2 + Iy^2)

where (u_bar, v_bar) is the local neighborhood average of (u, v).
"""

import numpy as np
from scipy.ndimage import convolve

from src.gradients import compute_gradients

# Standard Horn-Schunck 8-neighbor averaging kernel (weights sum to 1).
_AVG_KERNEL = np.array(
    [
        [1.0 / 12.0, 1.0 / 6.0, 1.0 / 12.0],
        [1.0 / 6.0, 0.0, 1.0 / 6.0],
        [1.0 / 12.0, 1.0 / 6.0, 1.0 / 12.0],
    ],
    dtype=np.float64,
)


def horn_schunck(I0, I1, alpha=0.02, iters=200):
    """Estimate a dense optical flow field with the Horn-Schunck method.

    Parameters
    ----------
    I0, I1 : (H, W) float arrays
        Two consecutive grayscale frames in [0, 1].
    alpha : float
        Smoothness weight (larger = smoother flow, smaller = closer to data).
        Default 0.02 is tuned for images normalized to [0, 1].
    iters : int
        Number of Jacobi iterations (default 200).

    Returns
    -------
    flow : (H, W, 2) float64 ndarray
        flow[y, x] = (u, v) = (dx, dy) in pixels.
    """
    if alpha <= 0:
        raise ValueError("alpha must be strictly positive")
    if iters < 1:
        raise ValueError("iters must be >= 1")

    Ix, Iy, It = compute_gradients(I0, I1)

    u = np.zeros_like(Ix, dtype=np.float64)
    v = np.zeros_like(Iy, dtype=np.float64)

    denom = float(alpha) ** 2 + Ix * Ix + Iy * Iy

    for _ in range(int(iters)):
        u_avg = convolve(u, _AVG_KERNEL, mode="nearest")
        v_avg = convolve(v, _AVG_KERNEL, mode="nearest")

        # Residual of the brightness constancy equation at (u_avg, v_avg)
        factor = (Ix * u_avg + Iy * v_avg + It) / denom

        u = u_avg - Ix * factor
        v = v_avg - Iy * factor

    return np.stack([u, v], axis=-1)
