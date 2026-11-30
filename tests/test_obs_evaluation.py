"""Checks of obs_evaluation against independent reference implementations.

Run with ``pytest tests``. Running this file directly also prints a calibration
table (how often each test flags a statistic in synthetic worlds where the
answer is known): ``python tests/test_obs_evaluation.py 200``.
"""

import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

if __name__ == "__main__":
    import conftest  # noqa: F401  (sets the import path when run as a script)

from extant import obs_evaluation as ev
from extant.statistics import kde, trend
from extant.statistics.significance import pvalue_two_sided

RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# 1. Aligning
# ---------------------------------------------------------------------------

def test_align_masks_and_drops():
    ens, obs = ev.simulate_ensemble(n_members=5, years=np.arange(1979, 1990))
    ens = ens.copy()
    ens[0] = np.nan                                            # an all-NaN member
    ens.loc[dict(member=2, year=1983, season="JJA")] = np.nan  # one missing sample
    obs = obs.sel(year=slice(1981, None))                      # a shorter record
    e, o = ev.align(ens, obs)
    assert e.sizes["member"] == 4 and e.year.min() == 1981
    assert np.isnan(o.sel(year=1983, season="JJA")) and e.sel(year=1983, season="JJA").isnull().all()
    assert o.notnull().sum() == e.isel(member=0).notnull().sum() == 9 * 4 - 1


def test_align_refuses_kelvin_against_celsius():
    ens, obs = ev.simulate_ensemble(n_members=5, years=np.arange(1979, 1990))
    with pytest.raises(ValueError, match="K"):
        ev.align(ens + 273.15, obs)


# ---------------------------------------------------------------------------
# 2. Treatments
# ---------------------------------------------------------------------------

def test_anomalies_over_a_reference_period():
    da = xr.DataArray(np.arange(10.0), dims="year", coords={"year": np.arange(2000, 2010)})
    np.testing.assert_allclose(ev.treat(da, "anomaly", reference=slice(2000, 2001)).values, np.arange(10.0) - 0.5)
    np.testing.assert_allclose(ev.treat(da, "anomaly").values, np.arange(10.0) - 4.5)


# ---------------------------------------------------------------------------
# 4. Outside the members' 5-95% range, and field significance
# ---------------------------------------------------------------------------

def test_outside_member_quantile_range():
    """The docstring's example: members 1, ..., 20 have quantiles 1.95, 10.5 and 19.05."""
    members = xr.DataArray(np.arange(1.0, 21.0), dims="member")
    observed = xr.DataArray([19.5, 19.0, np.nan], dims="point")
    result = ev.outside_member_quantile_range(members, observed)
    np.testing.assert_allclose(result.quantiles, [1.95, 10.5, 19.05])
    np.testing.assert_array_equal(result.outside, [1.0, 0.0, np.nan])


def test_percent_area_outside_member_range():
    """Outside over the points making up a quarter of the cos-latitude weighted area: 25%."""
    lat = np.rad2deg(np.arccos([0.25, 0.75]))
    outside = xr.DataArray([[1.0, 1.0], [0.0, 0.0]], dims=("lat", "lon"), coords={"lat": lat, "lon": [0.0, 90.0]})
    np.testing.assert_allclose(ev.percent_area_outside_member_range(outside), 25)


def _map_world(n_members=25, noise=1.0, seed=0):
    """Independent (ensemble, obs) at every point of a small polar grid: a perfect model if noise == 1."""
    rng = np.random.default_rng(seed)
    coords = {"year": np.arange(1979, 2014), "season": ["DJF", "MAM", "JJA", "SON"],
              "lat": np.linspace(-85.0, -50.0, 5), "lon": np.arange(0.0, 360.0, 60.0)}
    shape = tuple(len(v) for v in coords.values())
    ens = xr.DataArray(noise * rng.standard_normal((n_members, *shape)), dims=("member", *coords),
                       coords=coords)
    obs = xr.DataArray(rng.standard_normal(shape), dims=tuple(coords), coords=coords)
    return ev.align(ens, obs)


def test_field_significance():
    """A model with too much noise has ERA5's standard deviation below its members' 5% over much of the map, more than
    the members are by chance; a perfect model is field significant about 10% of the time."""
    ens, obs = _map_world(noise=1.6)
    noisy = ev.outside_member_range_with_field_significance(ens.std("year"), obs.std("year"))
    assert bool(noisy.field_significant.all())
    perfect = [ev.outside_member_range_with_field_significance(ens.std("year"), obs.std("year")).field_significant
               for ens, obs in (_map_world(seed=seed) for seed in range(20))]
    assert float(xr.concat(perfect, "world").mean()) < 0.3


# ---------------------------------------------------------------------------
# 5. Rank histograms
# ---------------------------------------------------------------------------

def _explicit_leave_one_out_counts(ens, obs):
    """Reference: rank obs against each leave-one-out sub-ensemble and average the histograms."""
    n = ens.sizes["member"]
    total = 0
    for m in range(n):
        total = total + ev.rank_counts(ev.ensemble_rank(ens.drop_isel(member=m), obs), n, "year")
    return total / n


def test_leave_one_out_counts_equal_explicit_loop():
    ens, obs = ev.align(*ev.simulate_ensemble(n_members=7, noise=1.0, obs_noise=1.5))
    fast = ev.leave_one_out_counts(ev.ensemble_rank(ens, obs), 7, "year")
    explicit = _explicit_leave_one_out_counts(ens, obs)
    np.testing.assert_allclose(fast.transpose(*explicit.dims), explicit)


def test_pseudo_observation_ranks_equal_explicit():
    ens, _ = ev.simulate_ensemble(n_members=6)
    ranks = ev.pseudo_observation_ranks(ens)
    for m in range(6):
        explicit = (ens.drop_isel(member=m) < ens.isel(member=m)).sum("member")
        np.testing.assert_array_equal(ranks.isel(member=m).values, explicit.values)


def test_rank_statistics_flat_and_u_shaped():
    flat = xr.DataArray(np.full(11, 5.0), dims="rank", coords={"rank": np.arange(11)})
    stats = ev.rank_statistics(flat)
    np.testing.assert_allclose(stats.dispersion, 1.0)
    np.testing.assert_allclose(stats.mean_rank, 0.5)
    np.testing.assert_allclose(stats.outside, 200 / 11)
    u_shape = flat.copy(data=[20.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20.0])
    assert float(ev.rank_statistics(u_shape).dispersion) > 1


def test_regroup_ranks_keeps_flat_flat_and_total():
    for n in (7, 50, 63):
        flat = xr.DataArray(np.full(n, 100 / n), dims="rank", coords={"rank": np.arange(n)})
        grouped = ev.regroup_ranks(flat, 10)
        np.testing.assert_allclose(grouped, 10.0)
        np.testing.assert_allclose(grouped.sum(), 100.0)


def test_rank_histogram_test_shapes_and_frequencies():
    ens, obs = ev.align(*ev.simulate_ensemble(n_members=30))
    pooled = ev.rank_histogram_test(ens, obs, pool_dims=("year", "season"))
    assert pooled.sizes["rank"] == 30 and pooled.sizes["statistic"] == len(ev.RANKS)
    np.testing.assert_allclose(pooled.obs_frequency.sum("rank"), 100)
    np.testing.assert_allclose(pooled.pseudo_frequency.sum("rank"), 100)
    assert "season" in ev.rank_histogram_test(ens, obs).percentile.dims
    #(c): ERA5's p-value is the two-sided rank p-value among the pseudo-observations' summaries
    np.testing.assert_allclose(pooled.pvalue, pvalue_two_sided(pooled.members, pooled.era5, dim="member"))


# ---------------------------------------------------------------------------
# 8-9. Distributions and plumes
# ---------------------------------------------------------------------------

def test_pooled_kde_is_the_member_mean_and_anomalies_are_centred():
    ens, obs = ev.align(*ev.simulate_ensemble(n_members=8, bias=2))
    summary = ev.distribution_summary(ens, obs)
    raw = summary["raw"]
    np.testing.assert_allclose(raw.ensemble_kde, raw.member_kde.mean("member"))
    pooled = kde.kde(ens, raw.x, ("year", "member"), raw.bandwidth)
    np.testing.assert_allclose(raw.ensemble_kde.transpose(*pooled.dims), pooled, rtol=1e-10)
    np.testing.assert_allclose(summary["anomaly"].obs.mean("year"), 0, atol=1e-12)


def test_plume_outside_frequency():
    ens, obs = ev.align(*ev.simulate_ensemble(n_members=9, bias=10))
    plume = ev.ensemble_plume(ens, obs)
    frequency = ev.outside_frequency(plume, ("year", "season"))
    assert float(frequency.below) == 100 and float(frequency.above) == 0
    assert float(plume["expected_outside"]) == 20.0


# ---------------------------------------------------------------------------
# Calibration (run this file directly)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 8. Spatial evaluation (Suarez-Gutierrez et al., 2021, section 2.2.2)
# ---------------------------------------------------------------------------

#(t): 60 independent grid points, one per "season" of the toy ensembles
SPATIAL_CELLS = [f"cell{i}" for i in range(60)]


def _spatial(n_members=50, thresholds="fixed", **world):
    ens, obs = ev.align(*ev.simulate_ensemble(n_members=n_members, seasons=SPATIAL_CELLS, seed=1, **world))
    whole = ev.spatial_evaluation(ens, obs, thresholds=thresholds)
    early = ev.spatial_evaluation(ens, obs, period=slice(1979, 1996), thresholds=thresholds)
    late = ev.spatial_evaluation(ens, obs, period=slice(1997, 2013), thresholds=thresholds)
    return whole, ev.period_comparison(whole, early, late)


@pytest.mark.parametrize("world, diagnosis, period", [
    ({}, "adequate", "no problem over the whole record"),
    ({"trend": 2.0}, "signal overestimated", "problem changes: forced response"),
    ({"trend": -1.5}, "signal underestimated", "problem changes: forced response"),
    ({"noise": 0.5}, "variability too small", "same problem in both: variability"),
    ({"noise": 2.0}, "variability too large", "same problem in both: variability"),
])
def test_spatial_evaluation_diagnoses_known_worlds(world, diagnosis, period):
    """Most grid points of each toy world get its diagnosis (step 7) and its period verdict (step 8)."""
    whole, periods = _spatial(**world)
    codes = {name: code for code, name in ev.DIAGNOSES.items()}
    period_codes = {name: code for code, name in ev.PERIOD_DIAGNOSES.items()}
    assert float((whole.diagnosis == codes[diagnosis]).mean()) > 0.6
    assert float((periods == period_codes[period]).mean()) > 0.6


def test_spatial_evaluation_of_a_perfect_model_matches_theory():
    whole, _ = _spatial()
    np.testing.assert_allclose(float(whole.below.mean()), 100 / 51, atol=1)
    np.testing.assert_allclose(float(whole.above.mean()), 100 / 51, atol=1)
    assert 65 < float(whole.central.mean()) < 80
    assert (whole.n_years == 35).all() and (whole.n_members == 50)


def test_spatial_evaluation_signal_and_noise_bias():
    """A model warming too fast has ERA5's trend below its members' 5-95% range (+1); too much noise, its detrended
    standard deviation (+1)."""
    signal, _ = _spatial(trend=2.0)
    noise, _ = _spatial(noise=2.0)
    assert float((signal.signal_bias == 1).mean()) > 0.9 and float((noise.noise_bias == 1).mean()) > 0.9


def test_perfect_model_thresholds():
    """Not in the paper: each member against the others sets the thresholds, so a perfect model passes ~90%."""
    whole, _ = _spatial(thresholds="perfect_model")
    assert float(whole.adequate.mean()) > 0.75
    assert float(whole.below_threshold.min()) >= 0 and float(whole.central_threshold.mean()) > 75
    # Any ensemble size can be tested this way; the fixed 10% needs at least MIN_MEMBERS
    assert _spatial(n_members=10, thresholds="perfect_model")[0].adequate.notnull().all()
    assert _spatial(n_members=10)[0].adequate.isnull().all()


def test_central_of_others_equals_explicit_loop():
    values = np.random.default_rng(0).standard_normal((7, 12))
    ours = ev._central_of_others(values, *ev.CENTRAL_RANGE)
    for m in range(values.shape[-1]):
        low, high = np.quantile(np.delete(values, m, axis=-1), ev.CENTRAL_RANGE, axis=-1)
        np.testing.assert_array_equal(ours[:, m], (values[:, m] >= low) & (values[:, m] <= high))


def test_adequate_area_and_count():
    adequate = xr.DataArray([[1.0, 0.0], [np.nan, 1.0]], dims=("lat", "lon"), coords={"lat": [-80.0, -60.0], "lon": [0, 90]})
    table = xr.Dataset({"adequate": adequate})
    weights = np.cos(np.deg2rad([-80.0, -60.0]))
    np.testing.assert_allclose(float(ev.adequate_area(table)), 100 * (weights[0] + weights[1]) / (2 * weights[0] + weights[1]))
    counts = ev.adequate_count(xr.concat([table, table.fillna(0)], "model"))
    np.testing.assert_array_equal(counts.n_adequate, [[2, 0], [0, 2]])
    np.testing.assert_array_equal(counts.n_tested, [[2, 2], [1, 2]])


def calibration(n_worlds=100, n_members=40):
    """Fraction of synthetic worlds in which each check flags each scenario (a perfect model: ~10%)."""
    table = {}
    for scenario, kwargs in ev.SCENARIOS.items():
        flags = []
        for seed in range(n_worlds):
            ens, obs = ev.align(*ev.simulate_ensemble(n_members=n_members, seed=seed, **kwargs))
            ds = xr.Dataset({"members": ens, "era5": obs})
            statistics = xr.concat([ds.mean("year"), ds.map(trend.detrend).std("year", ddof=1), ds.map(trend.trend)],
                                   dim=xr.Variable("statistic", ["mean", "std", "trend"]))
            outside = ev.outside_member_quantile_range(statistics["members"], statistics["era5"])["outside"]
            ranks_a = ev.rank_histogram_test(ens, obs, "anomaly", ("year", "season"), keep_histograms=False)
            ranks_d = ev.rank_histogram_test(ens, obs, "detrended", ("year", "season"), keep_histograms=False)
            row = {f"{s} outside 5-95% (per season)": float(outside.sel(statistic=s).mean())
                   for s in outside.statistic.values}
            row.update({
                "rank dispersion (anomaly)": float(ranks_a.verdict.sel(statistic="dispersion") != 0),
                "rank dispersion (detrended)": float(ranks_d.verdict.sel(statistic="dispersion") != 0),
                "rank trend (anomaly)": float(ranks_a.verdict.sel(statistic="rank_trend") != 0),
            })
            flags.append(row)
        table[scenario] = pd.DataFrame(flags).mean()
    return pd.DataFrame(table)


if __name__ == "__main__":
    worlds = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print(f"Fraction flagged over {worlds} synthetic worlds (40 members, 35 years x 4 seasons):")
    print(calibration(worlds).round(2))
