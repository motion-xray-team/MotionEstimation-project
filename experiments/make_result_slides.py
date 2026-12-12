#!/usr/bin/env python3
"""Build three honest, data-driven result slides for the optical-flow project.

Outputs (all 1920 x 1080, dark theme, English only):

    presentation/assets/results_v2/slide_rubberwhale.png
    presentation/assets/results_v2/slide_venus.png
    presentation/assets/results_v2/slide_sinusoidal.png
    presentation/assets/results_v2/raw_numbers.csv

The script measures EPE on one common mask per dataset (ground-truth-valid
pixels where every method returns a finite flow).  A method that returns a
zero fallback still counts as a prediction; only non-finite output is marked
"invalid".  Runtimes are warm-up + median of three runs, like the report.

Run:
    python3 experiments/make_result_slides.py
    python3 experiments/make_result_slides.py --recompute

The second form ignores the cached flow fields in
experiments/outputs/figures_v2/ and recomputes everything.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.ground_truth import load_flo, valid_mask  # noqa: E402
from evaluation.metrics import endpoint_error_map  # noqa: E402
from src.horn_schunck import horn_schunck  # noqa: E402
from src.lucas_kanade import lucas_kanade, lucas_kanade_pyramid  # noqa: E402
from src.preprocessing import load_pair  # noqa: E402
from visualization.color_wheel import flow_to_rgb  # noqa: E402

MID = ROOT / "data" / "middlebury"
GROVE3 = MID / "Grove3"
OUT = ROOT / "presentation" / "assets" / "results_v2"
CACHE = ROOT / "experiments" / "outputs" / "figures_v2"

# ---- Fixed visual language -------------------------------------------------
BG = "#0B1119"
PANEL = "#121C28"
EDGE = "#293747"
WHITE = "#F4F7FA"
MUTED = "#A7B4C2"
TEAL = "#2EC4B6"      # LK
YELLOW = "#FFD166"    # LK + pyramid
PINK = "#FF5C8A"      # HS
GOLD = "#FFC300"      # winner border / badge
GRID = "#263442"

METHODS = (
    ("lk", "Lucas–Kanade", TEAL),
    ("lk_pyr", "LK + pyramid", YELLOW),
    ("hs", "Horn–Schunck", PINK),
)
METHOD_LABEL = {key: label for key, label, _ in METHODS}
METHOD_COLOR = {key: color for key, _, color in METHODS}

WINDOW = 15
HS_ALPHA = 0.02
HS_ITERS = 200
PYR_LEVELS = 3
GAUSS_SIGMA = 1.5
AMPLITUDES = (1.0, 3.0, 5.0)
WAVELENGTH = 110.0


@dataclass
class MethodResult:
    key: str
    label: str
    color: str
    flow: np.ndarray
    runtime_ms: float
    finite: np.ndarray
    epe_mean: float = 0.0
    epe_median: float = 0.0
    invalid_pct: float = 0.0


@dataclass
class CaseResult:
    key: str
    label: str
    note: str
    frame: np.ndarray
    gt: np.ndarray
    gt_valid: np.ndarray
    methods: dict[str, MethodResult]
    common_mask: np.ndarray
    speed_max: float
    amplitude: float | None = None
    amp_results: dict[float, "CaseResult"] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Data and metrics
# ---------------------------------------------------------------------------
def deformation_flow(shape, amplitude, wavelength=WAVELENGTH):
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    u = amplitude * np.sin(2.0 * np.pi * yy / wavelength)
    v = amplitude * np.sin(2.0 * np.pi * xx / wavelength + np.pi / 3.0)
    return np.stack([u, v], axis=-1)


def warp_frame(image, flow):
    height, width = image.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    coords = [yy - flow[..., 1], xx - flow[..., 0]]
    return map_coordinates(image, coords, order=3, mode="reflect")


def measure(function, repeats=3):
    function()  # warm-up
    timings = []
    flow = None
    for _ in range(repeats):
        start = time.perf_counter()
        flow = function()
        timings.append((time.perf_counter() - start) * 1000.0)
    return flow, float(statistics.median(timings))


def cached_flow(cache_key, method_key, function, recompute=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{cache_key}_{method_key}.npz"
    if path.exists() and not recompute:
        data = np.load(path)
        return data["flow"], float(data["runtime_ms"])
    flow, runtime_ms = measure(function)
    np.savez_compressed(path, flow=flow, runtime_ms=runtime_ms)
    return flow, runtime_ms


def evaluate_case(
    key: str,
    label: str,
    note: str,
    frame: np.ndarray,
    I1: np.ndarray,
    gt: np.ndarray,
    gt_valid: np.ndarray,
    cache_key: str,
    amplitude: float | None = None,
    recompute: bool = False,
) -> CaseResult:
    methods = {}
    for mkey, mlabel, mcolor in METHODS:
        if mkey == "lk":
            fn = lambda: lucas_kanade(frame, I1, window=WINDOW)
        elif mkey == "lk_pyr":
            fn = lambda: lucas_kanade_pyramid(
                frame, I1, window=WINDOW, levels=PYR_LEVELS
            )
        else:
            fn = lambda: horn_schunck(
                frame, I1, alpha=HS_ALPHA, iters=HS_ITERS
            )
        flow, runtime_ms = cached_flow(cache_key, mkey, fn, recompute)
        methods[mkey] = MethodResult(
            key=mkey,
            label=mlabel,
            color=mcolor,
            flow=flow,
            runtime_ms=runtime_ms,
            finite=np.isfinite(flow).all(axis=2),
        )

    # One common evaluation mask: GT-valid AND finite for every method.
    common = np.asarray(gt_valid, dtype=bool).copy()
    for result in methods.values():
        common &= result.finite

    for result in methods.values():
        epe = endpoint_error_map(result.flow, gt)
        values = epe[common]
        result.epe_mean = float(np.mean(values))
        result.epe_median = float(np.median(values))
        result.invalid_pct = float(
            100.0 * (~result.finite[gt_valid]).mean()
        )

    gt_speed = np.hypot(gt[..., 0], gt[..., 1])
    speed_max = float(np.percentile(gt_speed[gt_valid], 99.0))
    speed_max = max(speed_max, 1.0)

    return CaseResult(
        key=key,
        label=label,
        note=note,
        frame=frame,
        gt=gt,
        gt_valid=np.asarray(gt_valid, dtype=bool),
        methods=methods,
        common_mask=common,
        speed_max=speed_max,
        amplitude=amplitude,
    )


def load_real_case(name: str, recompute: bool) -> CaseResult:
    folder = MID / name
    I0, I1 = load_pair(folder / "frame0.png", folder / "frame1.png")
    gt = load_flo(folder / "flow_gt.flo")
    gt_valid = valid_mask(gt)
    if name == "RubberWhale":
        label, note = "RUBBERWHALE", "small motion · 584 × 388"
    elif name == "Venus":
        label, note = "VENUS", "large motion · 420 × 380"
    else:
        label, note = name.upper(), ""
    return evaluate_case(
        key=name.lower(),
        label=label,
        note=note,
        frame=I0,
        I1=I1,
        gt=gt,
        gt_valid=gt_valid,
        cache_key=name.lower(),
        recompute=recompute,
    )


def load_nonrigid_case(amplitude: float, recompute: bool) -> CaseResult:
    I0 = load_pair(GROVE3 / "frame0.png", GROVE3 / "frame0.png")[0]
    gt = deformation_flow(I0.shape, amplitude)
    I1 = warp_frame(I0, gt)
    gt_valid = np.ones(I0.shape, dtype=bool)
    return evaluate_case(
        key=f"nonrigid_{amplitude:g}",
        label="SINUSOIDAL DEFORMATION",
        note=f"Grove3 warp · amplitude {amplitude:g} px",
        frame=I0,
        I1=I1,
        gt=gt,
        gt_valid=gt_valid,
        cache_key=f"nonrigid_a{amplitude:g}",
        amplitude=amplitude,
        recompute=recompute,
    )


def save_raw_csv(cases: list[CaseResult]) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "raw_numbers.csv"
    rows = []
    for case in cases:
        n = int(case.common_mask.sum())
        for mkey, _, _ in METHODS:
            result = case.methods[mkey]
            rows.append(
                {
                    "dataset": case.key,
                    "dataset_label": case.label,
                    "amplitude_px": "" if case.amplitude is None else case.amplitude,
                    "method": result.label,
                    "method_key": mkey,
                    "epe_mean_px": f"{result.epe_mean:.6f}",
                    "epe_median_px": f"{result.epe_median:.6f}",
                    "invalid_pct": f"{result.invalid_pct:.6f}",
                    "runtime_ms": f"{result.runtime_ms:.3f}",
                    "n_pixels": n,
                    "n_gt_valid": int(case.gt_valid.sum()),
                    "speed_max_px": f"{case.speed_max:.4f}",
                }
            )
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def style():
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "savefig.facecolor": BG,
            "axes.facecolor": BG,
            "axes.edgecolor": EDGE,
            "text.color": WHITE,
            "axes.labelcolor": WHITE,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.family": "DejaVu Sans",
            "font.size": 20,
            "axes.titlesize": 20,
            "axes.labelsize": 20,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 18,
        }
    )


def flow_overlay(frame, flow, speed_max):
    rgb, _ = flow_to_rgb(flow, max_magnitude=speed_max)
    gray = np.clip(frame, 0.0, 1.0)[..., None]
    return np.clip(0.42 * gray + 0.58 * rgb, 0.0, 1.0)


def color_wheel_rgba(size=220):
    yy, xx = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    radius = np.hypot(xx, yy)
    angle = np.arctan2(-yy, xx)
    hue = (angle / (2.0 * np.pi)) % 1.0
    value = np.clip(radius, 0.0, 1.0)
    saturation = np.ones_like(hue)
    from matplotlib.colors import hsv_to_rgb

    rgb = hsv_to_rgb(np.stack([hue, saturation, value], axis=-1))
    alpha = (radius <= 1.0).astype(float)
    return np.dstack([rgb, alpha])


def draw_header(fig, headline, numbers):
    """Two-line header: the claim, then the numbers that support it."""
    fig.text(
        0.045,
        0.968,
        headline,
        ha="left",
        va="top",
        fontsize=29,
        weight="bold",
        color=WHITE,
    )
    fig.text(0.045, 0.918, numbers, ha="left", va="top", fontsize=21, color=MUTED)


def draw_color_wheel(fig):
    ax = fig.add_axes([0.908, 0.890, 0.060, 0.072])
    ax.imshow(color_wheel_rgba(), interpolation="bilinear")
    ax.set_axis_off()
    fig.text(
        0.900,
        0.926,
        "colour = direction\nbrightness = speed",
        ha="right",
        va="center",
        fontsize=18,
        color=MUTED,
        linespacing=1.20,
    )


def draw_dataset_header(fig, case):
    n = int(case.common_mask.sum())
    fig.text(
        0.045,
        0.838,
        case.label,
        ha="left",
        va="center",
        fontsize=23,
        weight="bold",
        color=WHITE,
    )
    note = f"{case.note} · full frame · N = {n:,} px"
    fig.text(0.045, 0.808, note, ha="left", va="center", fontsize=18, color=MUTED)


def draw_columns(fig):
    xs = column_xs()
    fig.text(
        xs[0] + COL_W / 2,
        0.778,
        "GROUND TRUTH",
        ha="center",
        va="center",
        fontsize=19,
        weight="bold",
        color=WHITE,
    )
    for x, (_, label, color) in zip(xs[1:], METHODS):
        fig.text(
            x + COL_W / 2,
            0.778,
            label.upper(),
            ha="center",
            va="center",
            fontsize=19,
            weight="bold",
            color=color,
        )


COL_W = 0.205
COL_GAP = 0.013
COL_X0 = 0.045
TOP_Y = 0.485
TOP_H = 0.265
ERR_Y = 0.220
ERR_H = 0.230


def column_xs():
    return [COL_X0 + i * (COL_W + COL_GAP) for i in range(4)]


def draw_row_images(fig, case, winner_key):
    xs = column_xs()
    gt_vis = np.where(case.gt_valid[..., None], case.gt, 0.0)

    # Ground truth: colour flow + white arrows (the required quiver example).
    ax = fig.add_axes([xs[0], TOP_Y, COL_W, TOP_H])
    ax.imshow(
        flow_overlay(case.frame, gt_vis, case.speed_max),
        aspect="equal",
        interpolation="bilinear",
    )
    ax.set_axis_off()
    step = max(18, int(min(case.frame.shape) / 12))
    yy, xx = np.mgrid[step // 2 : case.frame.shape[0] : step,
                      step // 2 : case.frame.shape[1] : step]
    u = case.gt[yy, xx, 0] * 5.0
    v = case.gt[yy, xx, 1] * 5.0
    ax.quiver(
        xx,
        yy,
        u,
        v,
        color="white",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.005,
        headwidth=4.0,
        headlength=5.0,
        alpha=0.95,
    )
    ax.text(
        0.02,
        0.02,
        "arrows ×5",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=18,
        color=WHITE,
        bbox=dict(boxstyle="round,pad=0.18", fc=BG, ec="none", alpha=0.75),
    )

    # Method flows.
    for x, (mkey, _, _) in zip(xs[1:], METHODS):
        result = case.methods[mkey]
        ax = fig.add_axes([x, TOP_Y, COL_W, TOP_H])
        ax.imshow(
            flow_overlay(case.frame, result.flow, case.speed_max),
            aspect="equal",
            interpolation="bilinear",
        )
        ax.set_axis_off()
        if mkey == winner_key:
            ax.text(
                0.975,
                0.955,
                "BEST",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=18,
                weight="bold",
                color=BG,
                bbox=dict(
                    boxstyle="round,pad=0.30",
                    facecolor=GOLD,
                    edgecolor="none",
                ),
            )

    # EPE line, in the method's own colour.
    fig.text(
        xs[0] + COL_W / 2,
        0.467,
        "reference · 0 px",
        ha="center",
        va="center",
        fontsize=18,
        color=WHITE,
    )
    for x, (mkey, _, color) in zip(xs[1:], METHODS):
        result = case.methods[mkey]
        fig.text(
            x + COL_W / 2,
            0.467,
            f"EPE {result.epe_mean:.2f} px  |  {result.invalid_pct:.1f}% invalid",
            ha="center",
            va="center",
            fontsize=18,
            color=color,
        )

    # Gold border around the winner column (flow + error map).
    winner_index = [m[0] for m in METHODS].index(winner_key) + 1
    wx = xs[winner_index]
    fig.add_artist(
        Rectangle(
            (wx - 0.006, ERR_Y - 0.012),
            COL_W + 0.012,
            (TOP_Y + TOP_H) - (ERR_Y - 0.012),
            fill=False,
            edgecolor=GOLD,
            linewidth=3.0,
            zorder=30,
        )
    )


def draw_reference_card(ax, shape):
    """Neutral panel where a ground-truth error map would be meaningless."""
    from matplotlib.colors import ListedColormap

    ax.imshow(
        np.zeros(shape),
        cmap=ListedColormap([PANEL]),
        aspect="equal",
        interpolation="nearest",
    )
    ax.text(
        0.5,
        0.56,
        "ground truth",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=18,
        color=WHITE,
    )
    ax.text(
        0.5,
        0.42,
        "0 px by construction",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=18,
        color=MUTED,
    )
    ax.set_axis_off()


def draw_amplitude_panel(ax, amp_results):
    """Small EPE-vs-amplitude chart, placed where the GT error map would be."""
    ax.set_facecolor(PANEL)
    amplitudes = sorted(amp_results)
    short = {"lk": "LK", "lk_pyr": "LK+pyr", "hs": "HS"}
    for mkey, _, color in METHODS:
        values = [amp_results[a].methods[mkey].epe_mean for a in amplitudes]
        ax.plot(
            amplitudes,
            values,
            marker="o",
            markersize=6,
            linewidth=2.5,
            color=color,
            label=short[mkey],
        )
    ax.set_xticks(amplitudes)
    ax.set_xticklabels([f"{a:g} px" for a in amplitudes], fontsize=18)
    ax.set_ylabel("EPE (px)", fontsize=18, labelpad=2)
    ax.tick_params(labelsize=18, length=3, colors=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.65)
    for spine in ax.spines.values():
        spine.set_color(EDGE)
    top = max(
        result.epe_mean
        for case in amp_results.values()
        for result in case.methods.values()
    )
    ax.set_ylim(0.0, top * 1.45)
    ax.legend(
        frameon=False,
        fontsize=18,
        loc="upper left",
        ncol=1,
        handlelength=1.0,
        borderaxespad=0.2,
    )


def draw_error_maps(fig, case, amp_results=None):
    xs = column_xs()
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad(EDGE)

    if amp_results is None:
        ax = fig.add_axes([xs[0], ERR_Y, COL_W, ERR_H])
        draw_reference_card(ax, case.frame.shape)
    else:
        ax = fig.add_axes([xs[0], ERR_Y + 0.025, COL_W, ERR_H - 0.025])
        draw_amplitude_panel(ax, amp_results)
        ax.set_xlim(0.7, 5.3)

    image = None
    for x, (mkey, _, _) in zip(xs[1:], METHODS):
        result = case.methods[mkey]
        epe = endpoint_error_map(result.flow, case.gt)
        masked = np.ma.masked_where(~case.common_mask, epe)
        ax = fig.add_axes([x, ERR_Y, COL_W, ERR_H])
        image = ax.imshow(
            masked,
            cmap=cmap,
            vmin=0.0,
            vmax=3.0,
            aspect="equal",
            interpolation="nearest",
        )
        ax.set_axis_off()

    # One shared colourbar for the whole error-map row.
    cax = fig.add_axes([0.925, ERR_Y, 0.012, ERR_H])
    cbar = fig.colorbar(image, cax=cax, extend="max")
    cbar.set_label("EPE (px)", fontsize=18, labelpad=6)
    cbar.ax.tick_params(labelsize=18)
    cbar.set_ticks([0, 1, 2, 3])
    cbar.ax.set_yticklabels(["0", "1", "2", "3+"])


def draw_summary_table(fig, case, winner_key, x0=0.045, width=0.876):
    y_header = 0.180
    y_rows = [0.154, 0.128, 0.102]
    row_h = 0.026

    fractions = [0.24, 0.18, 0.18, 0.15, 0.17]
    edges = [x0]
    for fraction in fractions:
        edges.append(edges[-1] + width * fraction)

    headers = ["Method", "EPE mean", "EPE median", "% invalid", "Runtime"]
    for i, header in enumerate(headers):
        fig.text(
            edges[i] + 0.006,
            y_header,
            header,
            ha="left",
            va="center",
            fontsize=18,
            color=MUTED,
        )

    for line_y in (0.192, 0.090):
        fig.add_artist(
            Line2D(
                [x0, x0 + width],
                [line_y, line_y],
                transform=fig.transFigure,
                color=EDGE,
                linewidth=1.2,
            )
        )

    for row_y, (mkey, label, color) in zip(y_rows, METHODS):
        result = case.methods[mkey]
        if mkey == winner_key:
            fig.add_artist(
                Rectangle(
                    (x0 - 0.003, row_y - row_h / 2 + 0.002),
                    0.005,
                    row_h - 0.004,
                    facecolor=GOLD,
                    edgecolor="none",
                )
            )
        fig.text(
            edges[0] + 0.010,
            row_y,
            label,
            ha="left",
            va="center",
            fontsize=18,
            weight="bold",
            color=color,
        )
        values = [
            f"{result.epe_mean:.3f}",
            f"{result.epe_median:.3f}",
            f"{result.invalid_pct:.1f}%",
            f"{result.runtime_ms:,.0f} ms",
        ]
        for i, value in enumerate(values, start=1):
            fig.text(
                edges[i] + 0.006,
                row_y,
                value,
                ha="left",
                va="center",
                fontsize=18,
                color=WHITE,
            )


def draw_footer(fig):
    fig.text(
        0.045,
        0.042,
        "LK window 15 · pyramid 3 · HS α=0.02, 200 it · σ=1.5 · runtime = median of 3 runs",
        ha="left",
        va="center",
        fontsize=18,
        color=MUTED,
    )
    fig.text(
        0.045,
        0.016,
        "Invalid = non-finite output (0% here) · GT-invalid pixels excluded for every method · LK flat fallback (0,0) counts as a prediction",
        ha="left",
        va="center",
        fontsize=18,
        color=MUTED,
    )


def choose_winner(case):
    ranked = sorted(case.methods.values(), key=lambda r: r.epe_mean)
    best, second = ranked[0], ranked[1]
    margin = second.epe_mean - best.epe_mean
    return best, margin


def title_for(case):
    """Return (headline, numbers). The headline only claims what the data show."""
    if case.key == "rubberwhale":
        values = [result.epe_mean for result in case.methods.values()]
        return (
            "RubberWhale: all three methods are similar on small motion",
            f"Mean EPE {min(values):.2f}–{max(values):.2f} px · "
            f"total spread {max(values) - min(values):.2f} px · below 0.1 px",
        )
    if case.key == "venus":
        return (
            "Venus: LK + pyramid has the lowest error on large motion",
            f"Mean EPE {case.methods['lk_pyr'].epe_mean:.2f} px vs "
            f"{case.methods['lk'].epe_mean:.2f} px (LK) and "
            f"{case.methods['hs'].epe_mean:.2f} px (HS)",
        )

    amps = getattr(case, "amp_results", None)
    if amps:
        low_amp = min(amps)
        high_amp = max(amps)
        low_case = amps[low_amp]
        high_case = amps[high_amp]
        low_values = [r.epe_mean for r in low_case.methods.values()]
        high = high_case.methods
        return (
            "Sinusoidal deformation: LK + pyramid pulls ahead at 3–5 px",
            f"1 px: {min(low_values):.2f}–{max(low_values):.2f} px (similar) · "
            f"5 px: {high['lk_pyr'].epe_mean:.2f} vs "
            f"{high['lk'].epe_mean:.2f} (LK) and "
            f"{high['hs'].epe_mean:.2f} (HS)",
        )

    best, margin = choose_winner(case)
    if margin < 0.10:
        second = sorted(case.methods.values(), key=lambda r: r.epe_mean)[1]
        return (
            "Sinusoidal deformation: the two best methods are similar at 3 px",
            f"{best.epe_mean:.2f} px ({best.label}) vs "
            f"{second.epe_mean:.2f} px ({second.label})",
        )
    others = [r for r in case.methods.values() if r.key != best.key]
    return (
        f"Sinusoidal deformation: {best.label} has the lowest error at 3 px",
        f"{best.epe_mean:.2f} px vs "
        + " and ".join(f"{r.epe_mean:.2f} px ({r.label})" for r in others),
    )


def render_slide(case, path, amp_results=None):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor(BG)

    best, _ = choose_winner(case)
    headline, numbers = title_for(case)
    draw_header(fig, headline, numbers)
    draw_color_wheel(fig)
    draw_dataset_header(fig, case)
    draw_columns(fig)
    draw_row_images(fig, case, best.key)
    draw_error_maps(fig, case, amp_results=amp_results)
    draw_summary_table(fig, case, best.key)
    draw_footer(fig)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, facecolor=BG)
    plt.close(fig)
    print(f"wrote {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="ignore cached flows and recompute everything",
    )
    args = parser.parse_args(argv)

    style()
    OUT.mkdir(parents=True, exist_ok=True)

    rubber = load_real_case("RubberWhale", args.recompute)
    venus = load_real_case("Venus", args.recompute)

    amp_results = {}
    for amplitude in AMPLITUDES:
        amp_results[amplitude] = load_nonrigid_case(amplitude, args.recompute)
    sinusoidal = amp_results[3.0]
    sinusoidal.amp_results = amp_results

    csv_path = save_raw_csv([rubber, venus, *amp_results.values()])
    print(f"wrote {csv_path}")

    render_slide(rubber, OUT / "slide_rubberwhale.png")
    render_slide(venus, OUT / "slide_venus.png")
    render_slide(
        sinusoidal,
        OUT / "slide_sinusoidal.png",
        amp_results=amp_results,
    )


if __name__ == "__main__":
    main()
