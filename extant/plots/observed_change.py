"""Panels for the observed-change analysis; the calculations are in observed_change.

The record rates (``plot_record_rates`` and its legend entries, ``record_rate_legend_handles``). Colour follows the
experiment (FORCING_COLORS), and the observations are black. The fingerprinting's panels are in ``plots.fingerprinting``.
"""

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import charts
from .constants import ERA5_COLOR, FORCING_COLORS, INK, INK_2

# ---------------------------------------------------------------------------
# Record rates
# ---------------------------------------------------------------------------

def plot_record_rates(curves, kind, product, experiments=("hist-nat", "historical"), ax=None):
    """Cumulative record highs or lows: an observation product against chance and against each experiment's members.

    With no change, records arrive ever more slowly (the dashed curve,
    1 + 1/2 + ... + 1/n per season). Warming keeps record highs coming and
    starves record lows. The product above hist-nat's band means more records than
    natural variability gives.

    Args:
        curves (xr.Dataset): ``oc.record_curves`` output for the product.
        kind (str): 'highs' or 'lows' (a value of its ``kind`` dim).
        product (str): The product's name, written with its count of records, e.g. 'era5'.
        experiments (Sequence[str]): Experiments whose member ranges are drawn.
        ax (matplotlib.axes.Axes | None): Where to draw; a new figure with one panel if None.

    Returns:
        matplotlib.axes.Axes: The axis.
    """
    if ax is None:
        ax = charts.one_panel(panel_width=4.5)
    charts.style_chart_ax(ax)
    years = curves["year"].values
    for experiment in experiments:
        members = curves["members"].sel(experiment=experiment, kind=kind).dropna("member", how="all")
        colour = FORCING_COLORS.get(experiment, INK)
        low, mid, high = members.quantile([0.05, 0.5, 0.95], dim="member").transpose("quantile", "year").values
        ax.fill_between(years, low, high, color=colour, alpha=0.18, lw=0, step="post")
        ax.step(years, mid, where="post", color=colour, lw=1.4)
    ax.plot(years, curves["expected"], color=INK_2, lw=1.2, ls=(0, (4, 2)))
    ax.step(years, curves["obs"].sel(kind=kind), where="post", color=ERA5_COLOR, lw=2.2)
    final = float(curves["obs"].sel(kind=kind).isel(year=-1))
    expected_final = float(curves["expected"].isel(year=-1))
    ax.text(0.02, 0.97, f"{product}: {final:.0f} record {kind} · chance: {expected_final:.1f}",
            transform=ax.transAxes, va="top", fontsize=8, color=INK_2)
    return ax


def record_rate_legend_handles(experiments=("hist-nat", "historical")):
    """The legend entries of ``plot_record_rates``: the observation product, chance, and each experiment's members."""
    handles = [Line2D([], [], color=ERA5_COLOR, lw=2.2, label="Observation product"),
               Line2D([], [], color=INK_2, lw=1.2, ls=(0, (4, 2)), label="No change (1 + 1/2 + … + 1/n)")]
    return handles + [Patch(color=FORCING_COLORS.get(e, INK), alpha=0.35, label=f"{e} members 5–95% (line: median)")
                      for e in experiments]
