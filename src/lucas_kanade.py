"""Lucas-Kanade local optical flow.

Assumption: the flow (u, v) is constant inside a small window around each pixel.

For every pixel i in the window, brightness constancy gives one equation:

    Ix_i * u + Iy_i * v = -It_i

Stacking all pixels of the window gives an over-determined system, solved by
least squares. The normal equations are:

    [Sxx  Sxy] [u]   [-Sxt]
    [Sxy  Syy] [v] = [-Syt]

with Sxx = sum(Ix*Ix), Sxy = sum(Ix*Iy), ... over the window.

Pixels where the structure tensor is (nearly) singular -- flat regions or
pure edges, where the aperture problem makes the flow ambiguous -- get (0, 0).
"""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter, zoom

from src.gradients import compute_gradients


def lucas_kanade(I0, I1, window=15, det_threshold=1e-12):
    """Estimate a dense flow field with Lucas-Kanade.

    Parameters
    ----------
    I0, I1 : (H, W) float arrays
        Two grayscale frames in [0, 1].
    window : int
        Side of the square integration window (odd, e.g. 5, 15, 31).
    det_threshold : float
        Determinant below which the 2x2 system is considered unsolvable.

    Returns
    -------
    flow : (H, W, 2) float64 array
        flow[y, x] = (u, v) = (dx, dy) in pixels.
    """
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer >= 3")

    Ix, Iy, It = compute_gradients(I0, I1)

    # Window sums. uniform_filter returns the mean, but the window area
    # cancels out in the 2x2 solve, so means are fine (and faster).
    Sxx = uniform_filter(Ix * Ix, size=window, mode="reflect")
    Sxy = uniform_filter(Ix * Iy, size=window, mode="reflect")
    Syy = uniform_filter(Iy * Iy, size=window, mode="reflect")
    Sxt = uniform_filter(Ix * It, size=window, mode="reflect")
    Syt = uniform_filter(Iy * It, size=window, mode="reflect")

    det = Sxx * Syy - Sxy * Sxy
    valid = det > det_threshold

    u = np.zeros_like(Ix)
    v = np.zeros_like(Ix)

    # Closed-form inverse of [[Sxx, Sxy], [Sxy, Syy]] only where it exists.
    u[valid] = (-Syy[valid] * Sxt[valid] + Sxy[valid] * Syt[valid]) / det[valid]
    v[valid] = (Sxy[valid] * Sxt[valid] - Sxx[valid] * Syt[valid]) / det[valid]

    return np.stack([u, v], axis=-1)


# ---------------------------------------------------------------------------
# Coarse-to-fine (pyramid) variant
# ---------------------------------------------------------------------------
# Basic LK is only valid for displacements smaller than about one pixel,
# because the brightness equation is a first-order Taylor approximation.
# On a large motion (Venus: up to 9 px) it simply fails.
#
# The fix used by every real system: solve the same problem on a smaller
# image, where the motion is small again, then refine.
#
#   level 2  (1/4 size): 9 px -> 2.25 px   solve here
#   level 1  (1/2 size): start from x2 result, solve the residual
#   level 0  (full size): start from x2 result, solve the residual
#
# This is called a Gaussian pyramid. It turns "LK fails at 9 px" into
# "LK works at 9 px" without changing the core estimator.


def _warp(image, flow):
    """Move `image` by `flow`: output(y, x) = image(y + v, x + u)."""
    height, width = image.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    coordinates = [yy + flow[..., 1], xx + flow[..., 0]]
    return map_coordinates(image, coordinates, order=1, mode="nearest")


def _resize_flow(flow, shape):
    """Resize a flow field to (H, W, 2), scaling the vectors accordingly."""
    scale_y = shape[0] / flow.shape[0]
    scale_x = shape[1] / flow.shape[1]
    resized = zoom(flow, (scale_y, scale_x, 1.0), order=1)
    resized[..., 0] *= scale_x
    resized[..., 1] *= scale_y
    return resized[: shape[0], : shape[1]]


def lucas_kanade_pyramid(I0, I1, window=15, levels=3, det_threshold=1e-12):
    """Lucas-Kanade with a coarse-to-fine pyramid.

    Parameters
    ----------
    levels : int
        Number of resolutions. 1 is exactly `lucas_kanade`; 3 means
        full + half + quarter resolution.
    """
    if levels < 1:
        raise ValueError("levels must be >= 1")

    pyramid0 = [np.asarray(I0, dtype=np.float64)]
    pyramid1 = [np.asarray(I1, dtype=np.float64)]
    for _ in range(levels - 1):
        smooth0 = gaussian_filter(pyramid0[-1], sigma=1.0)
        smooth1 = gaussian_filter(pyramid1[-1], sigma=1.0)
        pyramid0.append(smooth0[::2, ::2])
        pyramid1.append(smooth1[::2, ::2])

    flow = np.zeros((*pyramid0[-1].shape, 2), dtype=np.float64)

    for level in range(levels - 1, -1, -1):
        target_shape = pyramid0[level].shape
        if flow.shape[:2] != target_shape:
            flow = _resize_flow(flow, target_shape)

        # Compensate the motion already known, then estimate what is left.
        warped = _warp(pyramid1[level], flow)
        residual = lucas_kanade(
            pyramid0[level], warped, window=window, det_threshold=det_threshold
        )
        flow = flow + residual

    return flow
