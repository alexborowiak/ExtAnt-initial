"""How many record highs and lows the observations set.

Sections
--------
1. Record rates         how many record highs and lows the observations set, against chance and the members
"""

import numpy as np
import xarray as xr

from . import obs_evaluation as ev
from .statistics import records


# ---------------------------------------------------------------------------
# 1. Record rates
# ---------------------------------------------------------------------------

def record_curves(ensembles, obs, pool_seasons=True):
    """Cumulative record highs and lows through the record, for an observation product and each experiment's members.

    With no change at all, year k is a record with probability 1/k, so the
    expected count after n years is 1 + 1/2 + ... + 1/n. Warming makes record
    highs more frequent and record lows rarer. Pooling the four seasons adds
    their counts (4x the expected count), which makes the comparison far less
    noisy than one season's ~4 records.

    Args:
        ensembles (dict[str, xr.DataArray]): Experiment -> members on (member, year, season), over the years compared.
        obs (xr.DataArray): The observation product on (year, season), over the same years.
        pool_seasons (bool): Sum the counts over seasons.

    Returns:
        xr.Dataset: ``obs`` (kind, year), ``members`` (experiment, member, kind, year),
        and ``expected`` (year), with ``kind`` = ["highs", "lows"].
    """
    def curves(da):
        both = xr.concat([records.cumulative_records(da, high=True), records.cumulative_records(da, high=False)],
                         dim=xr.Variable("kind", ["highs", "lows"]))
        return both.sum("season") if pool_seasons else both

    members, observed = {}, None
    for experiment, ensemble in ensembles.items():
        ensemble, aligned_obs = ev.align(ensemble, obs)
        members[experiment] = curves(ensemble).assign_coords(member=np.arange(ensemble.sizes["member"]))
        observed = curves(aligned_obs) if observed is None else observed
    stacked = xr.concat(list(members.values()), dim=xr.Variable("experiment", list(members)), join="outer")

    #(c): Expected cumulative count for a stationary series, from each season's valid years
    valid = aligned_obs.notnull()
    rank = valid.cumsum("year").where(valid)
    expected = (1 / rank).fillna(0).cumsum("year")
    expected = expected.sum("season") if pool_seasons else expected
    return xr.Dataset({"obs": observed, "members": stacked, "expected": expected})
