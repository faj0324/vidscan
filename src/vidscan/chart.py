"""Detections-over-time chart: one line per class, binned by time.

Colors and mark specs follow the dataviz skill's validated palette: fixed
categorical order (never cycled), 2px lines, hairline recessive gridlines,
a legend for 2+ series. Classes past the palette's 5 slots fold into a
muted "Other" line rather than generating a 6th hue.
"""

from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

SERIES_COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7"]
OTHER_COLOR = INK_MUTED
OTHER_LABEL = "Other"


def _bin_size(duration_s):
    """Pick a bin width so a typical video gets roughly 30-60 bins."""
    if duration_s <= 60:
        return 1
    if duration_s <= 300:
        return 5
    return 10


def _empty_chart(outpath):
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.text(0.5, 0.5, "No detections", ha="center", va="center",
             color=INK_MUTED, fontsize=12, transform=ax.transAxes)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.savefig(outpath, facecolor=SURFACE)
    plt.close(fig)


def plot_detections_over_time(report: dict, outpath):
    frames = report["frames"]
    duration = report["duration_s"] or 1
    bin_s = _bin_size(duration)

    counts = defaultdict(lambda: defaultdict(int))  # class -> bin index -> count
    for f in frames:
        b = int(f["t"] // bin_s)
        for d in f["detections"]:
            counts[d["class"]][b] += 1

    if not counts:
        _empty_chart(outpath)
        return

    totals = {cls: sum(bins.values()) for cls, bins in counts.items()}
    ranked = sorted(totals, key=totals.get, reverse=True)
    top, rest = ranked[:len(SERIES_COLORS)], ranked[len(SERIES_COLORS):]

    n_bins = int(duration // bin_s) + 1
    xs = [b * bin_s for b in range(n_bins)]

    series = [(cls, SERIES_COLORS[i], [counts[cls].get(b, 0) for b in range(n_bins)])
              for i, cls in enumerate(top)]
    if rest:
        other_ys = [sum(counts[c].get(b, 0) for c in rest) for b in range(n_bins)]
        series.append((OTHER_LABEL, OTHER_COLOR, other_ys))

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    for cls, color, ys in series:
        ax.plot(xs, ys, color=color, linewidth=2, solid_capstyle="round",
                 solid_joinstyle="round", zorder=3, label=cls)

    ax.set_xlabel(f"Time (s, {bin_s}s bins)", color=INK_SECONDARY, fontsize=10)
    ax.set_ylabel("Detections per bin", color=INK_SECONDARY, fontsize=10)
    ax.set_title("Detections over time", color=INK_PRIMARY, fontsize=12, pad=14, loc="left")

    ax.yaxis.grid(True, color=GRIDLINE, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(axis="x", colors=INK_MUTED, labelsize=9)
    ax.tick_params(axis="y", colors=INK_MUTED, labelsize=9)

    if len(series) > 1:
        ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK_SECONDARY)

    fig.tight_layout()
    fig.savefig(outpath, facecolor=SURFACE)
    plt.close(fig)
