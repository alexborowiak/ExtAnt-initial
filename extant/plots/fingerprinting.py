"""Panels of the optimal fingerprinting (notebook fingerprinting_02); the calculations are in ``extant.fingerprinting``.

Each ``plot_*(..., ax=None)`` styles one panel (``charts.style_chart_ax``) and draws on it (a new figure if ``ax``
is None); the notebook makes the figure and its axes and labels them. Each signal is drawn in its colour
(``SIGNAL_COLORS``), the observations in black.

    plot_entry_table         a table of regions x seasons: the observations, a fingerprint, the fit
    plot_scaling_factors     β and its range for one signal set, OLS and TLS, with lines at 0 and 1
    plot_attributable_trends each signal's attributable trend in one region, each season, beside the observed
    plot_model_betas         β with every model's own fingerprints, and leaving each model out
    plot_correlations        the correlation of the fingerprints, or of the β's across the Monte Carlo trials
    plot_residual_null       the residual consistency test: the observed statistic against the pseudo-observations'
"""

import numpy as np
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.image import AxesImage

from . import charts
from .charts import MODEL_MARKERS
from .constants import FORCING_COLORS

#(t): Each signal: its forcing's colour, and for the combinations their nearest
#(t): (ALL is historical's; ANT orange, apart from it; OTH, the forcings other than GHG, a blue-grey)
SIGNAL_COLORS = {'ALL': FORCING_COLORS['historical'], 'ANT': '#d95f02', 'NAT': FORCING_COLORS['hist-nat'],
                 'GHG': FORCING_COLORS['hist-GHG'], 'AER': FORCING_COLORS['hist-aer'],
                 'O3': FORCING_COLORS['hist-totalO3'], 'OTH': '#5d6fb3'}

#(t): Markers of the two fits
METHOD_MARKERS = {"ols": "o", "tls": "D"}


def plot_entry_table(table: xr.DataArray, scale: dict, row_dim: str = "region", col_dim: str = "season",
                     ax: Axes | None = None) -> AxesImage:
    """For comparing the observations, the fingerprints and the fit: a table of regions (rows) x seasons (columns),
    each cell coloured on ``scale`` (its ``levels`` and ``cmap``) and labelled with its value.

    Returns the cells, for a colour bar; tables side by side on one scale share one bar.
    """
    if ax is None:
        ax = charts.one_panel(panel_width=1.9)
    charts.style_chart_ax(ax)
    rows, columns = list(table[row_dim].values), list(table[col_dim].values)
    values = table.transpose(row_dim, col_dim).values
    image = ax.imshow(values, cmap=scale["cmap"], vmin=scale["levels"][0], vmax=scale["levels"][-1], aspect="auto")
    for (r, c), value in np.ndenumerate(values):
        if np.isfinite(value):
            ax.text(c, r, f"{value:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    ax.grid(False)
    return image


def plot_scaling_factors(set_ds: xr.Dataset, ax: Axes | None = None) -> Axes:
    """For detection and attribution: β (marker) and the 5th to 95th percentile of its Monte Carlo trials (line) for
    one signal set, every signal (rows, in its colour) and fit (marker), with lines at 0 and 1 (dashed).

    Clear of 0: the signal is detected. Across 1: the models' response has the observed size. ``set_ds`` has ``beta``
    on (fit, signal) and ``trial_quantiles`` on (quantile, fit, signal), NaN for a signal not in the set.
    """
    if ax is None:
        ax = charts.one_panel(panel_width=5.0)
    charts.style_chart_ax(ax)
    methods = list(set_ds["fit"].values)
    signals = list(set_ds["beta"].dropna("signal", how="all")["signal"].values)
    for y, signal in enumerate(signals):
        for k, method in enumerate(methods):
            cell = set_ds.sel(signal=signal, fit=method)
            row_y = y + (k - (len(methods) - 1) / 2) * 0.25
            ax.plot(cell["trial_quantiles"].values, [row_y, row_y], color=SIGNAL_COLORS[signal], lw=1.6)
            ax.plot(float(cell["beta"]), row_y, marker=METHOD_MARKERS[method], ms=5, color=SIGNAL_COLORS[signal],
                    mec="white", mew=0.6)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.axvline(1, color="0.4", lw=0.8, ls="--")
    ax.set_yticks(range(len(signals)), signals)
    ax.set_ylim(len(signals) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    return ax


def plot_attributable_trends(observed: xr.DataArray, attributable: xr.Dataset, observed_label: str,
                             col_dim: str = "season", ax: Axes | None = None) -> Axes:
    """For attribution: each signal's attributable trend, its fingerprint times β (bars), with the 5th to 95th
    percentile of its fingerprint times the Monte Carlo trials' β (lines), beside the observed trend (black diamonds),
    each season, in one region.

    ``observed`` is on (col_dim); ``attributable`` has ``trend`` on (signal, col_dim) and ``trial_quantiles`` on
    (quantile, signal, col_dim). The bars are labelled with their signal and the diamonds with ``observed_label``, so
    ``ax.get_legend_handles_labels()`` gives the legend.
    """
    if ax is None:
        ax = charts.one_panel(panel_width=6.0)
    charts.style_chart_ax(ax)
    columns = list(observed[col_dim].values)
    signals = list(attributable["signal"].values)
    width = 0.8 / (len(signals) + 1)
    for k, signal in enumerate(signals):
        cell = attributable.sel({"signal": signal, col_dim: columns})
        x = np.arange(len(columns)) - 0.4 + (k + 0.5) * width
        ax.bar(x, cell["trend"].values, width=0.9 * width, color=SIGNAL_COLORS[signal], alpha=0.8, label=signal)
        quantiles = cell["trial_quantiles"].transpose("quantile", col_dim).values
        ax.vlines(x, quantiles[0], quantiles[-1], color="0.25", lw=0.8)
    x = np.arange(len(columns)) - 0.4 + (len(signals) + 0.5) * width
    ax.plot(x, observed.sel({col_dim: columns}).values, ls="none", marker="D", ms=5, color="k", label=observed_label)
    ax.axhline(0, color="0.5", lw=0.7)
    ax.set_xticks(range(len(columns)), columns)
    ax.grid(axis="x", visible=False)
    return ax


def plot_model_betas(beta: xr.Dataset, each_model: xr.DataArray, left_out: xr.DataArray,
                     ax: Axes | None = None) -> Axes:
    """For the robustness check: β of the multi-model fingerprints (line) with the 5th to 95th percentile of its Monte
    Carlo trials (band), beside β with each model's own fingerprints (markers) and with each model left out (crosses).

    ``beta`` has ``beta`` on (signal) and ``trial_quantiles`` on (quantile, signal); ``each_model`` and ``left_out``
    are β on (model, signal). Model k's marker is ``charts.MODEL_MARKERS[k]``, in the k-th shade of its signal's
    colour (``charts.model_shades``).
    """
    if ax is None:
        ax = charts.one_panel(panel_width=5.5)
    charts.style_chart_ax(ax)
    signals = list(beta["signal"].values)
    models = list(each_model["model"].values)
    for y, signal in enumerate(signals):
        cell = beta.sel(signal=signal)
        low_end, high_end = cell["trial_quantiles"].values
        ax.fill_betweenx([y - 0.3, y + 0.3], low_end, high_end, color=SIGNAL_COLORS[signal], alpha=0.25, lw=0)
        ax.plot([float(cell["beta"])] * 2, [y - 0.3, y + 0.3], color=SIGNAL_COLORS[signal], lw=2)
        shades = charts.model_shades(SIGNAL_COLORS[signal], len(models))
        for k, model in enumerate(models):
            ax.plot(float(each_model.sel(model=model, signal=signal)), y - 0.12, ls="none",
                    marker=MODEL_MARKERS[k % len(MODEL_MARKERS)], color=shades[k], ms=5, mec="white", mew=0.4)
            ax.plot(float(left_out.sel(model=model, signal=signal)), y + 0.15, ls="none", marker="x",
                    color="0.25", ms=4)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.axvline(1, color="0.4", lw=0.8, ls="--")
    ax.set_yticks(range(len(signals)), signals)
    ax.set_ylim(len(signals) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    return ax


def plot_correlations(matrix: xr.DataArray, ax: Axes | None = None) -> AxesImage:
    """For the collinearity check: a correlation matrix (a square DataArray, its two dims labelled alike), each cell
    labelled with its value. Above about 0.8 two signals cannot be told apart.

    Returns the cells, for a colour bar.
    """
    if ax is None:
        ax = charts.one_panel(panel_width=3.0, panel_height=3.0)
    charts.style_chart_ax(ax)
    names = [str(v) for v in matrix[matrix.dims[0]].values]
    image = ax.imshow(matrix.values, cmap="RdBu_r", vmin=-1, vmax=1)
    for (r, c), value in np.ndenumerate(matrix.values):
        ax.text(c, r, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(value) > 0.6 else "k")
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(length=0)
    ax.grid(False)
    return image


def plot_residual_null(statistic: float, null: np.ndarray, ax: Axes | None = None) -> Axes:
    """For the residual consistency test of one signal set: the statistic of every pseudo-observation (grey histogram)
    and the observed statistic (black line)."""
    if ax is None:
        ax = charts.one_panel()
    charts.style_chart_ax(ax)
    #(c): TLS's pseudo-observations have a long tail (near-degenerate refits); the axis stops past the observed value
    #(c): and their 99th percentile, so the bulk stays visible
    end = 1.15 * max(statistic, np.percentile(null, 99))
    ax.hist(np.clip(null, None, end), bins=np.linspace(0, end, 41), color="0.75")
    ax.axvline(statistic, color="k", lw=1.8)
    ax.set_xlim(0, end)
    return ax
