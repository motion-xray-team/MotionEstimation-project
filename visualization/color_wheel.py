"""Colour coding of optical flow: the Middlebury "colour wheel".

Principle
---------
Each arrow (u, v) has two properties:

* a DIRECTION (where it points)  -> coded by the HUE (the colour);
* a LENGTH    (how fast it goes) -> coded by the VALUE (the brightness).

So:

* red / orange / yellow ... = different directions;
* bright = fast, dark = slow, black = no motion.

The same function is used for the ground truth and for the predictions, so the
comparison is fair: identical colours mean identical arrows.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb


def flow_to_rgb(flow, max_magnitude=None, percentile=99.0, min_value=0.0):
    """Turn a flow field into an RGB image.

    Parameters
    ----------
    flow : (H, W, 2)
        flow[y, x] = (u, v) = (dx, dy) in pixels.
    max_magnitude : float or None
        Speed mapped to full brightness. If None, use a high percentile of the
        observed speeds (robust to a few outlier pixels).
    percentile : float
        Percentile used when max_magnitude is None.
    min_value : float
        Brightness floor, so slow but non-zero motion stays visible.

    Returns
    -------
    rgb : (H, W, 3) float array in [0, 1]
    max_magnitude : float
        The speed that was mapped to full brightness (needed for the legend).
    """
    flow = np.asarray(flow, dtype=np.float64)
    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(f"Expected flow (H, W, 2), got {flow.shape}")

    u = flow[..., 0]
    v = flow[..., 1]

    magnitude = np.hypot(u, v)

    if max_magnitude is None:
        max_magnitude = float(np.percentile(magnitude, percentile))
    if max_magnitude <= 0:
        max_magnitude = float(magnitude.max()) or 1.0

    # Direction -> hue in [0, 1). Image coordinates: v grows downwards.
    angle = np.arctan2(v, u)
    hue = (angle / (2.0 * np.pi)) % 1.0

    value = np.clip(magnitude / max_magnitude, 0.0, 1.0)
    if min_value > 0:
        value = np.where(magnitude > 0, np.maximum(value, min_value), 0.0)

    hsv = np.stack([hue, np.ones_like(hue), value], axis=-1)
    return hsv_to_rgb(hsv), max_magnitude


def draw_color_wheel(ax, max_magnitude=1.0, radius=1.0):
    """Draw the legend: a disc where the colour says 'which direction'."""
    grid = np.linspace(-1.0, 1.0, 257)
    xx, yy = np.meshgrid(grid, grid)
    inside = xx**2 + yy**2 <= 1.0

    # Same convention as flow_to_rgb: v downwards, so the image is flipped.
    u = xx
    v = -yy
    angle = np.arctan2(v, u)
    hue = (angle / (2.0 * np.pi)) % 1.0
    value = np.clip(np.hypot(u, v), 0.0, 1.0)

    hsv = np.stack([hue, np.ones_like(hue), value], axis=-1)
    rgb = hsv_to_rgb(hsv)
    rgb[~inside] = 1.0

    ax.imshow(rgb, extent=[-radius, radius, -radius, radius])
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="black", lw=0.8))
    ax.axhline(0, color="black", lw=0.4, alpha=0.4)
    ax.axvline(0, color="black", lw=0.4, alpha=0.4)
    ax.set_xlim(-radius, radius)
    ax.set_ylim(-radius, radius)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("dx", fontsize=9, labelpad=2)
    ax.set_ylabel("dy", fontsize=9, labelpad=2)
    ax.set_title(f"colour = direction\nbright = speed (max {max_magnitude:.1f} px)",
                 fontsize=9)


def save_flow_image(flow, path, title=None, max_magnitude=None, dpi=200):
    """Save a standalone colour-coded flow image (for slides)."""
    rgb, used_max = flow_to_rgb(flow, max_magnitude=max_magnitude)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(rgb)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path, used_max
