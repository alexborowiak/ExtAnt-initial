"""Panels of where and how the forced change affects the mean and the variability.

Draws the output of response_change. Each function styles one panel (``charts.style_chart_ax``) and draws on it;
the notebook makes the figure and its axes (a GridSpec), then draws each panel and labels them, as everywhere
(``charts``). Each
experiment has its colour, FORCING_COLORS (hist-nat green, hist-GHG red, ...). The maps of these results are drawn
layer by layer with ``antarctica``, the area means with ``charts.plot_model_dots`` and
``charts.plot_scatter_by_forcing``, in notebooks plot_03a to plot_03d.

Sections
--------
1. The extremes' titles
2. Local: how the distribution shifts and widens at one grid point (``plot_point_distributions``,
   ``plot_quantile_shifts``)
3. Summary: what each corner of a scatter of two changes means (``plot_quadrant_labels``)
"""

import numpy as np
import xarray as xr

from ..statistics.kde import kde
from . import charts
from .constants import FORCING_COLORS, INK, INK_2

# ---------------------------------------------------------------------------
# 1. The extremes' titles
# ---------------------------------------------------------------------------

#(t): The titles of the extremes' maps and zonal means (notebook plot_03c), by their names in ``rc.EXTREMES``
EXTREME_TITLES = {
    "mean_change": "Mean",
    "low_extreme_change": "Low extremes",
    "high_extreme_change": "High extremes",
    "width_change": "Width",
}


# ---------------------------------------------------------------------------
# 2. Local: how the distribution shifts and widens at one grid point
# ---------------------------------------------------------------------------

def plot_point_distributions(samples, shift_ds, experiment, summary_ds=None, units="°C", ax=None):
    """At one grid point: the distribution of the final years in hist-nat and in ``experiment`` (pooled members and
    years), with arrows from each hist-nat quantile (Q05, Q50, Q95) to the experiment's.

    Equal arrows are a pure shift. A box in the corner gives the width in each, and the test results if given.

    Args:
        samples (dict[str, xr.DataArray]): ``rc.final_years`` output, including hist-nat and ``experiment``.
        shift_ds (xr.Dataset): ``significance.quantile_shift`` of ``experiment`` against hist-nat.
        experiment (str): The experiment drawn against hist-nat.
        summary_ds (xr.Dataset | None): ``rc.change_summary`` at this model, experiment, season and point; adds the
            test results to the box.
        units (str): Units of the variable.
        ax (matplotlib.axes.Axes | None): Where to draw; a new figure with one panel if None.

    Returns:
        matplotlib.axes.Axes: The axis, with a legend of the two distributions.
    """
    if ax is None:
        ax = charts.one_panel(panel_width=6.0)
    charts.style_chart_ax(ax)
    #(c): The two distributions, sharing one kernel bandwidth
    pooled = {name: samples[name].stack(sample=("member", "year")).dropna("sample") for name in ("hist-nat", experiment)}
    values = np.concatenate([p.values for p in pooled.values()])
    bandwidth = min(float(p.std()) * p.size ** (-1 / 5) for p in pooled.values())
    x = np.linspace(values.min() - 4 * bandwidth, values.max() + 4 * bandwidth, 600)
    grid = xr.DataArray(x, dims="x")
    peak = 0
    for name, sample in pooled.items():
        density = kde(sample, grid, "sample", bandwidth).values
        peak = max(peak, density.max())
        colour = FORCING_COLORS.get(name, INK)
        ax.fill_between(x, density, color=colour, alpha=0.18, lw=0)
        ax.plot(x, density, color=colour, lw=2, label=f"{name} ({sample.size} values)")
        for level in (0.05, 0.5, 0.95):
            q = float(sample.quantile(level))
            ax.plot([q, q], [0, np.interp(q, x, density)], color=colour, lw=1.1, ls=(0, (3, 2)))

    #(c): Three bands, bottom to top: the curves, the quantile arrows, then the legend and test results
    for k, level in enumerate((0.05, 0.5, 0.95)):
        start = float(shift_ds["reference_quantiles"].sel(quantile=level))
        end = float(shift_ds["experiment_quantiles"].sel(quantile=level))
        height = peak * (1.1 + 0.12 * k)
        ax.annotate("", xy=(end, height), xytext=(start, height),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, shrinkA=0, shrinkB=0))
        ax.text(max(start, end) + 0.02 * np.ptp(x), height, f"ΔQ{round(level * 100):02d} = {end - start:+.2f} {units}",
                va="center", fontsize=8, color=INK)
    ax.set_ylim(0, peak * 1.9)
    ax.legend(loc="upper left", frameon=False)

    width = {name: float(p.quantile(0.95) - p.quantile(0.05)) for name, p in pooled.items()}
    lines = [f"Width Q95 − Q05: {width['hist-nat']:.2f} → {width[experiment]:.2f} {units}"]
    if summary_ds is not None:
        lines += [
            f"Mean: {float(summary_ds['mean_change']):+.2f} {units}, mean test p = {float(summary_ds['mean_pvalue']):.2g}, "
            f"S/N = {float(summary_ds['signal_to_noise']):.1f}",
            f"Width: {float(summary_ds['width_change']):+.2f} {units}, bootstrap p = {float(summary_ds['width_pvalue']):.2g}",
        ]
    ax.text(0.99, 0.98, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=8,
            color=INK_2, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    return ax


def plot_quantile_shifts(shifts, experiment=None, ax=None):
    """At one grid point: the change in every quantile against hist-nat, for every experiment, with its bootstrap
    5-95% range.

    A flat curve is a pure shift. A rising curve means the warm tail warms faster than the cold tail (the
    distribution widens upwards); a falling curve, the cold tail warms faster.

    Args:
        shifts (dict[str, xr.Dataset]): Experiment -> ``significance.quantile_shift`` against hist-nat.
        experiment (str | None): The experiment drawn thicker, e.g. the one of ``plot_point_distributions``' panel.
        ax (matplotlib.axes.Axes | None): Where to draw; a new figure with one panel if None.

    Returns:
        matplotlib.axes.Axes: The axis, with a legend of the experiments.
    """
    if ax is None:
        ax = charts.one_panel()
    charts.style_chart_ax(ax)
    ax.axhline(0, color="0.6", lw=0.8)
    for name, shift_ds in shifts.items():
        colour = FORCING_COLORS.get(name, INK)
        percent = 100 * shift_ds["quantile"].values
        ax.fill_between(percent, shift_ds["shift_lower"], shift_ds["shift_upper"], color=colour, alpha=0.18, lw=0)
        ax.plot(percent, shift_ds["shift"], color=colour, lw=2.2 if name == experiment else 1.4, marker="o", ms=3,
                label=name)
    ax.set_xlim(0, 100)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    return ax


# ---------------------------------------------------------------------------
# 3. Summary: what each corner of a scatter of two changes means
# ---------------------------------------------------------------------------

#(t): Each change a scatter can show: its axis label, and what its low and high ends mean
SCATTER_LABELS = {
    "mean_change": ("Mean response (°C)", "cooler", "warmer"),
    "width_change": ("Change in width Q95 − Q05 (°C)", "narrower", "wider"),
    "upper_tail_change": ("Warm-tail change Δ(Q95 − Q50) (°C)", "warm tail shorter", "warm tail longer"),
    "lower_tail_change": ("Cold-tail change Δ(Q50 − Q05) (°C)", "cold tail shorter", "cold tail longer"),
    "tail_asymmetry": ("Tail asymmetry, warm − cold tail change (°C)", "cold tail stretches more",
                       "warm tail stretches more"),
}


def plot_quadrant_labels(x, y, ax=None):
    """In each corner of a scatter of two changes, what a point there means: e.g. 'warmer / wider' at the top right.

    Args:
        x, y (str): The changes on the x and y axes, keys of ``SCATTER_LABELS``, e.g. 'mean_change' and
            'width_change'.
        ax (matplotlib.axes.Axes | None): Where to write, e.g. a panel of ``charts.plot_scatter_by_forcing``; a new
            figure if None.

    Returns:
        matplotlib.axes.Axes: The axis. Its axis labels are ``SCATTER_LABELS[x][0]`` and ``SCATTER_LABELS[y][0]``.
    """
    if ax is None:
        ax = charts.one_panel()
    charts.style_chart_ax(ax)
    _, x_low, x_high = SCATTER_LABELS[x]
    _, y_low, y_high = SCATTER_LABELS[y]
    corners = {(0.98, 0.98, "right", "top"): f"{x_high}\n{y_high}", (0.02, 0.98, "left", "top"): f"{x_low}\n{y_high}",
               (0.02, 0.02, "left", "bottom"): f"{x_low}\n{y_low}",
               (0.98, 0.02, "right", "bottom"): f"{x_high}\n{y_low}"}
    for (corner_x, corner_y, ha, va), text in corners.items():
        ax.text(corner_x, corner_y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=7, color="0.55",
                multialignment=ha)
    return ax
