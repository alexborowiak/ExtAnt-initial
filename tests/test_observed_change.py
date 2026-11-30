"""Checks of observed_change on synthetic data with a known answer."""

import numpy as np
import pytest
import xarray as xr

from extant.statistics import records
from extant import observed_change as oc

RNG = np.random.default_rng(8)
YEARS = np.arange(1979, 2015)
SEASONS = ["DJF", "JJA", "MAM", "SON"]


def _series(n, signal, noise=0.3):
    """Members (or, with n=None, one series) of ``signal`` + noise, on ``signal``'s (year, season)."""
    if n is None:
        return signal + noise * xr.DataArray(RNG.standard_normal(signal.shape), dims=signal.dims, coords=signal.coords)
    members = xr.DataArray(RNG.standard_normal((n, *signal.shape)), dims=("member", *signal.dims),
                           coords=signal.coords)
    return (signal + noise * members).transpose("member", ...)


@pytest.fixture(scope="module")
def world():
    """Forced responses with distinct shapes: an accelerating ANT trend and NAT volcanic dips."""
    t = (YEARS - YEARS[0]) / 35
    ant = xr.DataArray(np.repeat((1.5 * t ** 2)[:, None], 4, axis=1), dims=("year", "season"),
                       coords={"year": YEARS, "season": SEASONS})
    dips = np.zeros(YEARS.size)
    dips[[3, 12, 13, 25]] = -1.0
    nat = xr.DataArray(np.repeat(dips[:, None], 4, axis=1), dims=("year", "season"),
                       coords={"year": YEARS, "season": SEASONS})
    ensembles = {"historical": _series(40, ant + nat), "hist-nat": _series(30, nat)}
    obs = _series(None, 0.7 * ant + 1.0 * nat)
    return ensembles, obs


def test_record_curves(world):
    ensembles, obs = world
    curves = oc.record_curves(ensembles, obs)
    final = curves["obs"].isel(year=-1)
    np.testing.assert_allclose(final.sel(kind="highs"), float(records.record_highs(obs).sum()))
    np.testing.assert_allclose(final.sel(kind="lows"), float(records.record_lows(obs).sum()))
    np.testing.assert_allclose(curves["expected"].isel(year=-1), 4 * records.expected_records(YEARS.size))
    assert set(curves["members"].experiment.values) == set(ensembles)
