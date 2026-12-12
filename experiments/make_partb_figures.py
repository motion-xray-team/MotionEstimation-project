"""Report-quality Part B figures (Lucas-Kanade vs Horn-Schunck).

Only Part B: it *reads* Part A implementations through imports, never edits
them. Every figure is reproducible from the committed flows / CSV files.

Outputs (report/figures/):
    fig_partb_concept.png     local window vs global smooth field
    fig_partb_synthetic.png   GT / LK / LK+pyramid / HS on the synthetic pair
    fig_partb_real.png        GT / LK+pyramid / HS on RubberWhale and Venus
    fig_partb_nonrigid.png    flow + error maps on the known deformation
    fig_partb_errors.png      error maps on Venus (outlier story)
    fig_partb_runtime.png     precision vs cost on one machine

Run:
    python3 experiments/make_partb_figures.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.ground_truth import load_flo, synthetic_gt, valid_mask  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    bad_pixel_rate,
    compute_epe,
    endpoint_error_map,
)
from src.horn_schunck import horn_schunck  # noqa: E402
from src.lucas_kanade import lucas_kanade, lucas_kanade_pyramid  # noqa: E402
from src.preprocessing import load_pair  # noqa: E402
from visualization.color_wheel import draw_color_wheel, flow_to_rgb  # noqa: E402

FIG = ROOT / "report" / "figures"
SYNTH = ROOT / "data" / "synthetic"
MID = ROOT / "data" / "middlebury"
STORY = ROOT / "data" / "story"
CACHE = ROOT / "experiments" / "outputs" / "cache_difference"
RESULTS = ROOT / "experiments" / "results" / "comparison.csv"
NONRIGID = ROOT / "experiments" / "results" / "nonrigid.csv"

INK = "#1B2430"
MUTED = "#5D6B80"
GOLD = "#B8860B"
GREEN = "#1B7F5A"
RED = "#B33A3A"
BLUE = "#2C6E9B"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": "#C9D1DB",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def get_case(name: str):
    """Return (I0, I1, gt, mask, pretty name)."""
    if name == "synthetic":
        I0, I1 = load_pair(SYNTH / "frame0.png", SYNTH / "frame1.png")
        gt = synthetic_gt()
        return I0, I1, gt, valid_mask(gt), "Synthetic pair"
    folder = MID / name
    if not (folder / "flow_gt.flo").exists():
        raise SystemExit(
            f"Missing {folder}. Run: python3 scripts/download_data.py --scenes {name}"
        )
    I0, I1 = load_pair(folder / "frame0.png", folder / "frame1.png")
    gt = load_flo(folder / "flow_gt.flo")
    return I0, I1, gt, valid_mask(gt), name


def get_flow(name: str, method: str):
    """Load a cached flow field or compute it (cache shared with the deck)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}_{method}.npy"
    if path.exists():
        return np.load(path)

    if name == "dog":
        I0, I1 = load_pair(STORY / "DogDance" / "frame0.png", STORY / "DogDance" / "frame1.png")
    else:
        I0, I1, _, _, _ = get_case(name)

    if method == "lk":
        flow = lucas_kanade(I0, I1, window=15)
    elif method == "lk_pyr":
        flow = lucas_kanade_pyramid(I0, I1, window=15, levels=3)
    elif method == "hs":
        flow = horn_schunck(I0, I1)
    else:
        raise ValueError(method)
    np.save(path, flow)
    return flow


def read_table(path: Path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def metrics_table():
    return {(row["dataset"], row["method"]): row for row in read_table(RESULTS)}


def speed_max(flow: np.ndarray, mask: np.ndarray | None = None) -> float:
    magnitude = np.hypot(flow[..., 0], flow[..., 1])
    if mask is not None:
        magnitude = magnitude[mask]
    return max(1e-6, float(np.percentile(magnitude, 99.0)))


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------


def clean_axis(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def flow_panel(ax, image, flow, vmax, title, subtitle=None, arrows=True,
               alpha=0.62, step=None, arrow_color=GOLD, arrow_scale=0.45):
    """Photo + colour-coded flow + sparse gold arrows."""
    rgb, _ = flow_to_rgb(flow, max_magnitude=vmax)
    ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
    ax.imshow(rgb, alpha=alpha)

    if arrows:
        height, width = image.shape
        step = step or max(18, min(height, width) // 20)
        ys = np.arange(step // 2, height, step)
        xs = np.arange(step // 2, width, step)
        gx, gy = np.meshgrid(xs, ys)
        sample = flow[np.ix_(ys, xs)]
        ax.quiver(
            gx.ravel(), gy.ravel(), sample[..., 0].ravel(), sample[..., 1].ravel(),
            angles="xy", scale_units="xy", scale=arrow_scale,
            color=arrow_color, width=0.0030, headwidth=3.6, headlength=4.4,
            alpha=0.95,
        )

    ax.set_title(title, fontsize=11.5, pad=6, loc="left")
    if subtitle:
        ax.set_xlabel(subtitle, fontsize=8.5, color=MUTED, labelpad=4, loc="left")
    clean_axis(ax)


def flow_only_panel(ax, flow, vmax, title, subtitle=None):
    rgb, _ = flow_to_rgb(flow, max_magnitude=vmax)
    ax.imshow(rgb)
    ax.set_title(title, fontsize=11.5, pad=6, loc="left")
    if subtitle:
        ax.set_xlabel(subtitle, fontsize=8.5, color=MUTED, labelpad=4, loc="left")
    clean_axis(ax)


def error_panel(ax, flow, gt, mask, vmax, title, subtitle=None):
    err = endpoint_error_map(flow, gt)
    err = np.where(mask, err, np.nan)
    image = ax.imshow(err, cmap="inferno", vmin=0.0, vmax=vmax)
    ax.set_title(title, fontsize=11.5, pad=6, loc="left")
    if subtitle:
        ax.set_xlabel(subtitle, fontsize=8.5, color=MUTED, labelpad=4, loc="left")
    clean_axis(ax)
    return image


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / name
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# 1. Concept: local window vs global field
# ---------------------------------------------------------------------------


def concept_figure():
    I0, I1 = load_pair(STORY / "DogDance" / "frame0.png", STORY / "DogDance" / "frame1.png")
    lk = get_flow("dog", "lk_pyr")
    hs = get_flow("dog", "hs")

    fig = plt.figure(figsize=(13.0, 5.4))
    grid = fig.add_gridspec(1, 2, wspace=0.06)

    ax_l = fig.add_subplot(grid[0, 0])
    ax_r = fig.add_subplot(grid[0, 1])

    # Left: local window, a few arrows.
    ax_l.imshow(I0, cmap="gray", vmin=0.0, vmax=1.0)
    h, w = I0.shape
    step = max(26, w // 20)
    ys = np.arange(step // 2, h, step)
    xs = np.arange(step // 2, w, step)
    gx, gy = np.meshgrid(xs, ys)
    sample = lk[np.ix_(ys, xs)]
    ax_l.quiver(
        gx.ravel(), gy.ravel(), sample[..., 0].ravel(), sample[..., 1].ravel(),
        angles="xy", scale_units="xy", scale=0.55,
        color=GOLD, width=0.0034, headwidth=3.8,
    )
    cx, cy = int(w * 0.58), int(h * 0.55)
    half = max(16, min(h, w) // 24)
    ax_l.add_patch(
        plt.Rectangle((cx - half, cy - half), 2 * half, 2 * half,
                      fill=False, edgecolor=BLUE, linewidth=2.4)
    )
    ax_l.annotate(
        "15 × 15 window\n225 pixels → one arrow",
        xy=(cx + half, cy - half), xytext=(0.035, 0.94),
        textcoords="axes fraction", ha="left", va="top",
        color=BLUE, fontsize=10.5, weight="bold",
        bbox=dict(boxstyle="round,pad=0.40", facecolor="white",
                  edgecolor=BLUE, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.5,
                        connectionstyle="arc3,rad=0.15"),
    )
    ax_l.set_title("LUCAS–KANADE — local", fontsize=14, weight="bold",
                   color=BLUE, pad=8, loc="left")
    clean_axis(ax_l)

    # Right: one dense, smooth streamline sheet (no colour overlay, so the
    # photo stays readable and the "global field" idea is obvious).
    ax_r.imshow(I0, cmap="gray", vmin=0.0, vmax=1.0)
    ys2 = np.arange(0, h, 8)
    xs2 = np.arange(0, w, 8)
    U = hs[np.ix_(ys2, xs2)][..., 0]
    V = hs[np.ix_(ys2, xs2)][..., 1]
    ax_r.streamplot(xs2, ys2, U, V, color="#2C6E9B",
                    linewidth=0.75, density=1.05, arrowsize=0.8)
    ax_r.set_title("HORN–SCHUNCK — global", fontsize=14, weight="bold",
                   color=RED, pad=8, loc="left")
    ax_r.set_xlabel("one smooth field covers the whole image",
                    fontsize=9.5, color=MUTED, loc="left", labelpad=4)
    clean_axis(ax_r)

    fig.suptitle(
        "Same photo, two ways to see motion",
        fontsize=18, weight="bold", x=0.01, ha="left", y=1.02,
    )
    fig.text(
        0.01, 0.955,
        "Local: sharp detail, but blind on flat walls.     "
        "Global: a complete field, but boundaries get blurred.",
        fontsize=11, color=MUTED, ha="left", va="top",
    )
    save(fig, "fig_partb_concept.png")


# ---------------------------------------------------------------------------
# 2. Synthetic pair
# ---------------------------------------------------------------------------


def synthetic_figure():
    I0, I1, gt, mask, _ = get_case("synthetic")
    vmax = speed_max(gt, mask)
    table = metrics_table()

    flows = {
        "gt": gt,
        "lk": get_flow("synthetic", "lk"),
        "lk_pyr": get_flow("synthetic", "lk_pyr"),
        "hs": get_flow("synthetic", "hs"),
    }
    labels = {
        "gt": "Ground truth",
        "lk": "Lucas–Kanade",
        "lk_pyr": "LK + pyramid",
        "hs": "Horn–Schunck",
    }
    row_keys = {
        "gt": "Ground truth",
        "lk": "Lucas-Kanade",
        "lk_pyr": "LK + pyramid",
        "hs": "Horn-Schunck",
    }
    colors = {"gt": INK, "lk": BLUE, "lk_pyr": GREEN, "hs": RED}

    errors = {key: endpoint_error_map(flow, gt) for key, flow in flows.items()}
    err_vmax = max(
        0.4,
        float(np.percentile(
            np.concatenate([errors[k].ravel() for k in ("lk", "lk_pyr", "hs")]),
            99.0,
        )),
    )

    fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.0))
    for col, key in enumerate(("gt", "lk", "lk_pyr", "hs")):
        title = labels[key]
        if key == "gt":
            subtitle = "true motion = (2, 1) px"
        else:
            epe = float(table[("synthetic", row_keys[key])]["epe_px"])
            subtitle = f"EPE {epe:.3f} px"
        flow_panel(
            axes[0, col], I0, flows[key], vmax, title, subtitle,
            arrows=True, alpha=0.38, step=38,
            arrow_color=BLUE, arrow_scale=0.16,
        )
        axes[0, col].title.set_color(colors[key])

        image = axes[1, col].imshow(
            errors[key], cmap="inferno", vmin=0.0, vmax=err_vmax
        )
        axes[1, col].set_title(
            f"error — {labels[key]}", fontsize=10.5, loc="left", pad=5
        )
        axes[1, col].set_xlabel(
            f"mean {errors[key].mean():.3f} px",
            fontsize=8.5, color=MUTED, loc="left",
        )
        clean_axis(axes[1, col])

    fig.suptitle("Synthetic pair: true motion is (2, 1) px, speed 2.24 px",
                 fontsize=15, weight="bold", x=0.01, ha="left", y=1.03)
    fig.text(0.01, 0.965,
             "Top: flow overlaid on frame 1 (alpha reduced to keep texture visible), "
             "arrows magnified ×6. Bottom: per-pixel error, shared scale.",
             fontsize=9.5, color=MUTED, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.04, 0.89, 0.93), h_pad=1.6)
    cax = fig.add_axes([0.905, 0.09, 0.012, 0.32])
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("endpoint error (px)", color=MUTED, fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    save(fig, "fig_partb_synthetic.png")


# ---------------------------------------------------------------------------
# 3. Real scenes: GT vs LK + pyramid vs HS
# ---------------------------------------------------------------------------


def real_figure():
    table = metrics_table()
    scenes = ("RubberWhale", "Venus")
    methods = (
        ("gt", "Ground truth", INK),
        ("lk_pyr", "LK + pyramid", GREEN),
        ("hs", "Horn–Schunck", RED),
    )

    fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.4))
    for row, scene in enumerate(scenes):
        I0, I1, gt, mask, _ = get_case(scene)
        vmax = speed_max(gt, mask)

        axes[row, 0].imshow(I0, cmap="gray", vmin=0.0, vmax=1.0)
        axes[row, 0].set_title("Frame 1", fontsize=11.5, loc="left", pad=6)
        clean_axis(axes[row, 0])

        for col, (key, label, color) in enumerate(methods, start=1):
            flow = gt if key == "gt" else get_flow(scene, key)
            flow_display = np.where(mask[..., None], flow, 0.0) if key == "gt" else flow
            if key == "gt":
                subtitle = f"true speed up to {float(np.max(np.hypot(gt[..., 0], gt[..., 1])[mask])):.1f} px"
                title = label
            else:
                row_key = "LK + pyramid" if key == "lk_pyr" else "Horn-Schunck"
                epe = float(table[(scene, row_key)]["epe_px"])
                bad = float(table[(scene, row_key)]["bad_pixel_rate_3px"]) * 100.0
                title = f"{label} — EPE {epe:.2f} px"
                subtitle = f"bad pixels {bad:.1f}%"
                best = min(
                    ("LK + pyramid", "Horn-Schunck"),
                    key=lambda m: float(table[(scene, m)]["epe_px"]),
                )
                if row_key == best:
                    title += "  (best)"
            flow_panel(axes[row, col], I0, flow_display, vmax, title, subtitle,
                       arrows=(key == "gt"), alpha=0.60,
                       step=max(22, min(I0.shape) // 18))
            axes[row, col].title.set_color(color)

        axes[row, 0].text(
            -0.10, 0.5, scene, transform=axes[row, 0].transAxes,
            rotation=90, fontsize=12.5, weight="bold",
            va="center", ha="center", color=INK, clip_on=False,
        )

    fig.suptitle("Real Middlebury scenes: when motion gets large, the pyramid matters",
                 fontsize=15, weight="bold", x=0.01, ha="left", y=1.02)
    fig.text(0.01, 0.965,
             "RubberWhale: small motion, HS slightly wins.   Venus: up to 9.4 px, LK + pyramid wins.",
             fontsize=9.5, color=MUTED, ha="left", va="top")
    fig.tight_layout(rect=(0.045, 0, 1, 0.93), h_pad=3.5, w_pad=0.8)
    save(fig, "fig_partb_real.png")


# ---------------------------------------------------------------------------
# 4. Non-rigid test: flow + error
# ---------------------------------------------------------------------------


def nonrigid_figure():
    frame0 = load_pair(MID / "Grove3" / "frame0.png", MID / "Grove3" / "frame1.png")[0]
    gt = np.load(ROOT / "experiments" / "outputs" / "nonrigid_gt.npy")
    lk = np.load(ROOT / "experiments" / "outputs" / "nonrigid_lk.npy")
    hs = np.load(ROOT / "experiments" / "outputs" / "nonrigid_hs.npy")
    rows = {row["method"]: row for row in read_table(NONRIGID)}

    vmax = speed_max(gt)
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.5))
    panels = (
        (gt, "Ground truth", "known wave · amplitude 3 px", INK),
        (lk, "Lucas–Kanade", f"EPE {float(rows['Lucas-Kanade']['epe_px']):.2f} px", GREEN),
        (hs, "Horn–Schunck", f"EPE {float(rows['Horn-Schunck']['epe_px']):.2f} px", RED),
    )
    for ax, (flow, title, subtitle, color) in zip(axes, panels):
        flow_panel(ax, frame0, flow, vmax, title, subtitle,
                   arrows=True, alpha=0.60, step=28)
        ax.title.set_color(color)

    fig.suptitle("Non-rigid test: a known sinusoidal deformation of Grove3",
                 fontsize=15, weight="bold", x=0.01, ha="left", y=1.03)
    fig.text(0.01, 0.965,
             "u = 3 sin(2πy/110),  v = 3 sin(2πx/110 + π/3).   "
             "LK follows the local wave; HS smooths it.",
             fontsize=9.5, color=MUTED, ha="left", va="top")
    fig.text(0.01, 0.015,
             "Lower EPE is better. The deformation is known exactly, so this is a fair test of non-rigid motion.",
             fontsize=9.0, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    save(fig, "fig_partb_nonrigid.png")


# ---------------------------------------------------------------------------
# 5. Error maps on Venus
# ---------------------------------------------------------------------------


def errors_figure():
    I0, I1, gt, mask, _ = get_case("Venus")
    table = metrics_table()
    flows = {
        "lk": get_flow("Venus", "lk"),
        "lk_pyr": get_flow("Venus", "lk_pyr"),
        "hs": get_flow("Venus", "hs"),
    }
    labels = {
        "lk": ("Lucas–Kanade", "Lucas-Kanade"),
        "lk_pyr": ("LK + pyramid", "LK + pyramid"),
        "hs": ("Horn–Schunck", "Horn-Schunck"),
    }
    colors = {"lk": BLUE, "lk_pyr": GREEN, "hs": RED}

    # Shared scale, capped so that a few outliers do not wash out the map.
    all_err = np.concatenate([endpoint_error_map(f, gt)[mask].ravel() for f in flows.values()])
    vmax = max(1.0, min(8.0, float(np.percentile(all_err, 99.0))))

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.9))
    image = None
    for ax, key in zip(axes, ("lk", "lk_pyr", "hs")):
        label, row_key = labels[key]
        epe = float(table[("Venus", row_key)]["epe_px"])
        bad = float(table[("Venus", row_key)]["bad_pixel_rate_3px"]) * 100.0
        image = error_panel(
            ax, flows[key], gt, mask, vmax, label,
            f"EPE {epe:.2f} px · bad pixels {bad:.1f}%",
        )
        ax.title.set_color(colors[key])

    fig.subplots_adjust(left=0.02, right=0.885, top=0.82, bottom=0.10, wspace=0.06)
    cax = fig.add_axes([0.905, 0.16, 0.012, 0.58])
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("endpoint error (px)", color=MUTED, fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    fig.suptitle("Where the error lives on Venus: outliers, not just averages",
                 fontsize=15, weight="bold", x=0.01, ha="left", y=0.99)
    fig.text(0.01, 0.915,
             "Dark = accurate. LK+pyramid removes most large errors; HS leaves broad, smooth error regions.",
             fontsize=9.5, color=MUTED, ha="left", va="top")
    save(fig, "fig_partb_errors.png")


# ---------------------------------------------------------------------------
# 6. Precision vs cost
# ---------------------------------------------------------------------------


def runtime_figure():
    rows = read_table(RESULTS)
    table = {(row["dataset"], row["method"]): row for row in rows}
    datasets = ["synthetic", "RubberWhale", "Venus", "Grove3"]
    pretty = {"synthetic": "Synthetic", "RubberWhale": "RubberWhale",
              "Venus": "Venus", "Grove3": "Grove3"}
    methods = (
        ("Lucas-Kanade", "LK", BLUE),
        ("LK + pyramid", "LK + pyr.", GREEN),
        ("Horn-Schunck", "HS", RED),
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(len(datasets))
    width = 0.26

    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(axis="y", color="#E3E8EF", linewidth=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(labelsize=9.5)

    for k, (method, label, color) in enumerate(methods):
        values = [float(table[(d, method)]["epe_px"]) for d in datasets]
        bars = axes[0].bar(x + (k - 1) * width, values, width, label=label,
                           color=color, edgecolor="none")
        for bar, value in zip(bars, values):
            axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.03,
                         f"{value:.2f}", ha="center", va="bottom",
                         fontsize=7.8, color=INK)
    axes[0].set_xticks(x, [pretty[d] for d in datasets])
    axes[0].set_ylabel("EPE (px) — lower is better", fontsize=10)
    axes[0].set_title("Precision", fontsize=13, weight="bold", loc="left", pad=8)
    axes[0].set_ylim(0, 3.0)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")

    for k, (method, label, color) in enumerate(methods):
        values = [float(table[(d, method)]["runtime_ms"]) for d in datasets]
        bars = axes[1].bar(x + (k - 1) * width, values, width, label=label,
                           color=color, edgecolor="none")
        for bar, value in zip(bars, values):
            axes[1].text(bar.get_x() + bar.get_width() / 2, value * 1.12,
                         f"{value:.0f}" if value >= 10 else f"{value:.1f}",
                         ha="center", va="bottom", fontsize=7.5, color=INK)
    axes[1].set_yscale("log")
    axes[1].set_xticks(x, [pretty[d] for d in datasets])
    axes[1].set_ylabel("runtime (ms, log) — lower is better", fontsize=10)
    axes[1].set_title("Cost", fontsize=13, weight="bold", loc="left", pad=8)
    axes[1].set_ylim(8, 14000)
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle("Precision vs cost: no free lunch", fontsize=16, weight="bold",
                 x=0.01, ha="left", y=1.03)
    fig.text(0.01, 0.955,
             "All timings measured on one machine: warm-up + median of 3 runs. "
             "HS is 72–86× slower than plain LK, 17–20× slower than pyramid LK.",
             fontsize=9.0, color=MUTED, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig_partb_runtime.png")


def main():
    print("[concept]")
    concept_figure()
    print("[synthetic]")
    synthetic_figure()
    print("[real]")
    real_figure()
    print("[nonrigid]")
    nonrigid_figure()
    print("[errors]")
    errors_figure()
    print("[runtime]")
    runtime_figure()
    print(f"\nAll Part B figures in {FIG.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
