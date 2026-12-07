"""Generate every figure used in the report and in the slides.

Run it after the flow fields exist:

    python3 experiments/make_figures.py

What it produces (in report/figures/):

* fig_synthetic_panel.png : the 6-panel story on the synthetic pair
* fig_<scene>_panel.png   : the same 6 panels on a real Middlebury scene
* fig_<scene>_arrows.png  : arrows drawn on top of the photo
* fig_hero_<scene>.png    : a big colour-coded ground truth (slide cover)

Why a script and not screenshots
--------------------------------
A figure must be reproducible: same data + same code -> same image. The report
will say "regenerated with experiments/make_figures.py", which is what a
serious lab does.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files, no window needed

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.ground_truth import (  # noqa: E402
    load_flo,
    synthetic_gt,
    valid_mask,
)
from evaluation.metrics import compute_epe, endpoint_error_map  # noqa: E402
from src.lucas_kanade import lucas_kanade  # noqa: E402
from src.preprocessing import load_pair  # noqa: E402
from visualization.color_wheel import draw_color_wheel, flow_to_rgb  # noqa: E402

FIG = ROOT / "report" / "figures"
SYNTH = ROOT / "data" / "synthetic"
MID = ROOT / "data" / "middlebury"


def load_case(name):
    """Return (I0, I1, gt, mask, pretty title) for 'synthetic' or a scene name."""
    if name == "synthetic":
        I0, I1 = load_pair(SYNTH / "frame0.png", SYNTH / "frame1.png")
        gt = synthetic_gt()
        title = "Synthetic pair (true motion = 2 px right, 1 px down)"
    else:
        folder = MID / name
        if not (folder / "frame0.png").exists():
            raise SystemExit(
                f"Missing {folder}. Run: python3 scripts/download_data.py --scenes {name}"
            )
        I0, I1 = load_pair(folder / "frame0.png", folder / "frame1.png")
        gt = load_flo(folder / "flow_gt.flo")
        title = f"Middlebury / {name}"
    return I0, I1, gt, valid_mask(gt), title


def epe_color_limits(values, mask):
    """A robust colour scale: 99th percentile, never below 1 px."""
    inside = values[mask]
    return max(1.0, float(np.percentile(inside, 99.0)))


def panel_figure(name, window=15):
    """Build the 6-panel figure: photos, ground truth, prediction, error."""
    I0, I1, gt, mask, title = load_case(name)
    flow = lucas_kanade(I0, I1, window=window)
    epe = compute_epe(flow, gt, mask=mask)

    # One common speed scale for GT and prediction: identical colours must
    # mean identical speeds, otherwise the comparison is a lie.
    gt_mag = np.hypot(gt[..., 0], gt[..., 1])
    common_max = float(np.percentile(gt_mag[mask], 99.0)) or 1.0

    rgb_gt, _ = flow_to_rgb(gt, max_magnitude=common_max)
    rgb_pred, _ = flow_to_rgb(flow, max_magnitude=common_max)

    err = endpoint_error_map(flow, gt)
    err = np.where(mask, err, np.nan)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    ax = axes.ravel()

    ax[0].imshow(I0, cmap="gray", vmin=0, vmax=1)
    ax[0].set_title("Frame 1  (time t)", fontsize=11)
    ax[1].imshow(I1, cmap="gray", vmin=0, vmax=1)
    ax[1].set_title("Frame 2  (time t+1)", fontsize=11)

    ax[2].imshow(rgb_gt)
    ax[2].set_title("Ground truth (colour = direction, brightness = speed)",
                    fontsize=11)

    ax[3].imshow(rgb_pred)
    ax[3].set_title(f"Lucas-Kanade (window {window})", fontsize=11)

    im = ax[4].imshow(err, cmap="inferno", vmin=0,
                      vmax=epe_color_limits(err, mask))
    ax[4].set_title(f"Error map  (mean EPE = {epe:.2f} px)", fontsize=11)
    fig.colorbar(im, ax=ax[4], fraction=0.046, pad=0.03, label="pixels")

    draw_color_wheel(ax[5], max_magnitude=common_max)
    ax[5].set_title("How to read the colours", fontsize=11)

    for a in ax:
        a.set_xticks([])
        a.set_yticks([])

    fig.suptitle(title, fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))

    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / f"fig_{name}_panel.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"  {out.relative_to(ROOT)}   (EPE {epe:.3f} px)")
    return out


def arrows_figure(name, step=22):
    """Draw one arrow every `step` pixels on top of the first photo."""
    I0, I1, gt, mask, title = load_case(name)
    flow = lucas_kanade(I0, I1, window=15)
    epe = compute_epe(flow, gt, mask=mask)

    height, width = I0.shape
    ys = np.arange(step // 2, height, step)
    xs = np.arange(step // 2, width, step)
    grid_x, grid_y = np.meshgrid(xs, ys)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    for ax, field, label in (
        (axes[0], gt, "Ground truth"),
        (axes[1], flow, f"Lucas-Kanade (EPE {epe:.2f} px)"),
    ):
        ax.imshow(I0, cmap="gray", vmin=0, vmax=1)
        u = field[np.ix_(ys, xs)][..., 0].ravel()
        v = field[np.ix_(ys, xs)][..., 1].ravel()
        angle = np.arctan2(v, u)
        colours = plt.cm.hsv((angle / (2 * np.pi)) % 1.0)
        ax.quiver(grid_x.ravel(), grid_y.ravel(), u, v, color=colours,
                  angles="xy", scale_units="xy", scale=1.0, width=0.0025)
        ax.set_title(label, fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)

    fig.suptitle(f"{title} - one arrow every {step} px (scale = true speed)",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / f"fig_{name}_arrows.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"  {out.relative_to(ROOT)}")
    return out


def hero_figure(name):
    """A single large colour-coded ground truth: the slide cover image."""
    _, I1, gt, mask, title = load_case(name)
    mag = np.hypot(gt[..., 0], gt[..., 1])
    common_max = float(np.percentile(mag[mask], 99.0)) or 1.0
    rgb, _ = flow_to_rgb(gt, max_magnitude=common_max)
    rgb = np.where(mask[..., None], rgb, 1.0)  # paint holes in white

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(rgb)
    ax.set_axis_off()
    ax.set_title(f"True motion field - {title}", fontsize=15, pad=12)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / f"fig_hero_{name}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"  {out.relative_to(ROOT)}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases",
        nargs="*",
        default=["synthetic", "RubberWhale", "Grove3", "Venus"],
        help="synthetic and/or Middlebury scene names",
    )
    parser.add_argument("--window", type=int, default=15)
    args = parser.parse_args(argv)

    FIG.mkdir(parents=True, exist_ok=True)
    for name in args.cases:
        print(f"[{name}]")
        panel_figure(name, window=args.window)
        arrows_figure(name)
        hero_figure(name)
    print(f"\nAll figures in {FIG.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
