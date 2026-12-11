"""Quiver (arrow) visualization of optical flow fields on top of an image.

Each arrow drawn at pixel (x, y) represents the estimated displacement (u, v):
* arrow direction = direction of motion;
* arrow length    = speed in pixels;
* arrow colour    = direction (HSV wheel) when color="auto".
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def draw_quiver(ax, image, flow, step=16, title=None, color="auto", scale=1.0):
    """Draw subsampled optical-flow arrows on a Matplotlib axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axis.
    image : (H, W) array
        Background grayscale frame in [0, 1].
    flow : (H, W, 2) array
        Optical flow field with flow[y, x] = (u, v).
    step : int
        Grid spacing in pixels between arrows.
    title : str or None
        Optional subplot title.
    color : str
        "auto" colours arrows by direction (HSV); otherwise any Matplotlib colour.
    scale : float
        Arrow scale factor (1.0 = true length in image pixel units).
    """
    height, width = image.shape[:2]
    ys = np.arange(step // 2, height, step)
    xs = np.arange(step // 2, width, step)
    grid_x, grid_y = np.meshgrid(xs, ys)

    u = flow[np.ix_(ys, xs)][..., 0].ravel()
    v = flow[np.ix_(ys, xs)][..., 1].ravel()

    ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)

    if color == "auto":
        angles = np.arctan2(v, u)
        arrow_colors = plt.cm.hsv((angles / (2.0 * np.pi)) % 1.0)
    else:
        arrow_colors = color

    ax.quiver(
        grid_x.ravel(),
        grid_y.ravel(),
        u,
        v,
        color=arrow_colors,
        angles="xy",
        scale_units="xy",
        scale=scale,
        width=0.005,
        headwidth=4.0,
    )

    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=11)


def save_quiver_comparison(
    image, flows_by_label, path, step=16, scale=1.0, suptitle=None, dpi=170
):
    """Save a side-by-side quiver figure for multiple flow fields.

    Parameters
    ----------
    image : (H, W) array
        Background grayscale frame.
    flows_by_label : list of (label, flow) pairs
        Ordered panels to plot.
    path : str or Path
        Output PNG path.
    """
    n_panels = len(flows_by_label)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.6 * n_panels, 4.6))
    if n_panels == 1:
        axes = [axes]

    for ax, (label, flow) in zip(axes, flows_by_label):
        draw_quiver(ax, image, flow, step=step, scale=scale, title=label)

    if suptitle:
        fig.suptitle(suptitle, fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
    else:
        fig.tight_layout()

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    """Generate a synthetic quiver comparison: Ground Truth vs HS vs LK."""
    from evaluation.ground_truth import synthetic_gt
    from evaluation.metrics import compute_epe
    from src.horn_schunck import horn_schunck
    from src.lucas_kanade import lucas_kanade
    from src.preprocessing import load_pair

    data_dir = ROOT / "data" / "synthetic"
    I0, I1 = load_pair(data_dir / "frame0.png", data_dir / "frame1.png")
    gt = synthetic_gt()

    flow_hs = horn_schunck(I0, I1)
    flow_lk = lucas_kanade(I0, I1, window=15)

    epe_hs = compute_epe(flow_hs, gt)
    epe_lk = compute_epe(flow_lk, gt)

    out = save_quiver_comparison(
        I0,
        [
            ("Ground truth (2, 1)", gt),
            (f"Horn-Schunck (EPE = {epe_hs:.2f} px)", flow_hs),
            (f"Lucas-Kanade (EPE = {epe_lk:.2f} px)", flow_lk),
        ],
        path=ROOT / "report" / "figures" / "fig_quiver_hs_vs_lk.png",
        step=20,
        scale=0.25,
        suptitle="Estimated motion vectors on synthetic pair (arrows magnified 4x)",
    )
    print(f"Saved quiver comparison: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
