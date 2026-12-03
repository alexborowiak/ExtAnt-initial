"""Significance: p-values, and every test that resamples members. Each works on any ensembles, on (member, year, ...).

All resampling works on whole members, so each member's time series stays intact.

    weighted_member_sums                     each trial's weighted sum over the members, the step every resampling shares
    pvalue_two_sided                         a p-value from any set of samples (bootstrap trials, permutations)
    bootstrap_member_mean                    the ensemble mean of members drawn with replacement (``resample_weights``,
                                             ``resample_members``)
    quantile_shift                           the change in every quantile, with its bootstrap range
    create_bootstrap_tree, bootstrap_draws,  the hist-nat bootstrap: member-windows drawn with replacement, and any
    bootstrap_trials                         statistic of each trial's values (the width, the mean)
    member_block_pvalue                      the permutation test of a difference in means (``permutation_weights``)
    model_agreement, significant_counts,     how many models agree
    significant_sign, robust_sign
    ttest_welch                              Welch's t-test

The width test and the mean test (notebooks calc_02a and calc_02b, sections *Quantiles, Width and Tails* and *Mean
Change and Signal to Noise*) compare an experiment's final years with hist-nat's over the same years. Their null is a
bootstrap of hist-nat alone: its members, the forced response removed, are cut into windows that miss the volcanic
eruptions (``create_bootstrap_tree``), and each trial draws some of those member-windows with replacement
(``bootstrap_draws``) and takes the statistic of their values pooled (``bootstrap_trials``).
"""

import numpy as np
import scipy.special
import xarray as xr

from ..utils.datatree import skip_empty

# ---------------------------------------------------------------------------
# Weighted sums over the members, for resampling
# ---------------------------------------------------------------------------

def _weighted_sums(values, weights):
    return values @ weights.T


def weighted_member_sums(values, weights):
    """Each trial's weighted sum over the members: ``values`` (member, ...) and ``weights`` (trial, member).

    One matrix product per dask block, so the result keeps the blocks of
    ``values`` with the trials added. ``xr.dot`` gives the same numbers, but
    dask's einsum splits every block into hundreds of small ones (about 2,500
    tasks for one full-size node instead of 5), which a whole tree of them
    turns into more tasks than the scheduler can hold.

    Example: values [8, 10, 9, 12, 14] (one per member) and the weights
    [[0, 1, 0, 0, 1], [0.25, 0, 0.5, 0.25, 0]] give [10 + 14, 0.25 * 8 + 0.5 * 9 + 0.25 * 12] = [24, 9.5]:
    the first row adds up the two members a trial drew, the second averages four
    draws with replacement (member 2 drawn twice).

    Args:
        values (xr.DataArray | xr.Dataset): On (member, ...).
        weights (np.ndarray): (trial, member): row k is how much each member counts in trial k.

    Returns:
        The type of ``values``, with ``member`` replaced by ``trial`` (first, numbered from 0).
    """
    if values.chunks:
        values = values.chunk({"member": -1})
    out = xr.apply_ufunc(
        _weighted_sums, values,
        input_core_dims=[["member"]], output_core_dims=[["trial"]],
        kwargs={"weights": weights}, dask="parallelized", output_dtypes=[np.float64],
        dask_gufunc_kwargs={"output_sizes": {"trial": weights.shape[0]}},
    )
    return out.transpose("trial", ...).assign_coords(trial=np.arange(weights.shape[0]))


# ---------------------------------------------------------------------------
# The p-value of a value against a set of samples
# ---------------------------------------------------------------------------

def pvalue_two_sided(samples, observed, dim="trial", method="tails"):
    """Two-sided resampling p-value, with the +1 correction; NaN where ``observed`` is NaN.

    Args:
        samples (xr.DataArray): Null distribution along ``dim``.
        observed (xr.DataArray): Observed statistic.
        dim (str): Sample dimension.
        method (str): "tails" doubles the smaller one-sided tail (clipped to 1);
            "abs" counts samples with |sample| >= |observed|, assuming a null centred on 0.

    Returns:
        xr.DataArray: p-values with ``dim`` reduced.
    """
    n = samples.sizes[dim]

    if method == "abs":
        pvalue = ((np.abs(samples) >= np.abs(observed)).sum(dim) + 1) / (n + 1)
    else:
        upper = ((samples >= observed).sum(dim) + 1) / (n + 1)
        lower = ((samples <= observed).sum(dim) + 1) / (n + 1)
        pvalue = (2 * np.minimum(upper, lower)).clip(max=1)
    #(c): NaN compares False with everything, which would otherwise give the smallest p-value there is
    return pvalue.where(observed.notnull())


# ---------------------------------------------------------------------------
# Members drawn with replacement
# ---------------------------------------------------------------------------

def resample_members(da, n_trials, rng, n_samples=None, replace=True, member_dim="member"):
    """Draw members for each trial, returning ``da`` with a new ``trial`` dim.

    Args:
        n_samples (int | None): Members per trial; defaults to all members.
        replace (bool): True for a bootstrap; False for distinct members per trial.
    """
    n_members = da.sizes[member_dim]
    n_samples = n_members if n_samples is None else n_samples

    if replace:
        idx = rng.integers(0, n_members, size=(n_trials, n_samples))
    else:
        idx = np.argsort(rng.random((n_trials, n_members)), axis=1)[:, :n_samples]

    return da.isel({member_dim: xr.DataArray(idx, dims=("trial", member_dim))})


def resample_weights(n_members, n_trials, rng):
    """How often each member is drawn in each trial of a bootstrap with replacement, as a share of the draws.

    Trial k draws ``n_members`` members at random with replacement; row k
    holds how many times each member was drawn, over ``n_members``. A row
    times the members' values is then the mean of the members drawn, so every
    trial is one matrix product.

    Example: 4 members, and a trial draws members [2, 0, 2, 3]: member 2 twice,
    0 and 3 once, 1 never, so its row is [1, 0, 2, 1] / 4 = [0.25, 0, 0.5, 0.25].
    Notebook calc_02c (section *Probability Ratios*) checks trial 0.

    Returns:
        np.ndarray: (n_trials, n_members); every row sums to 1.
    """
    #(c): Each trial's members drawn, with replacement: (trial, draw)
    draws = rng.integers(0, n_members, size=(n_trials, n_members))
    #(c): Each draw compared with every member, (trial, draw, member), and the matches added up over the draws
    counts = (draws[:, :, None] == np.arange(n_members)).sum(axis=1)
    return counts / n_members


@skip_empty
def bootstrap_member_mean(members, n_trials=1000, seed=0):
    """The ensemble mean of members drawn with replacement, ``n_trials`` times.

    Each trial draws as many members as there are, with replacement, and
    averages them (``resample_weights``). Calls with the same seed and the same
    number of members draw the same members, so two things made from one
    ensemble (hist-nat's own chance and its shift-only chance, against the
    moved thresholds) are resampled together, and their ratio keeps its pairing.

    Args:
        members (xr.Dataset | xr.DataArray): On (member, ...), e.g. ``probability_ratio.member_exceedance`` output.
        n_trials (int): Trials.
        seed (int): Random seed.

    Returns:
        The same type, with ``member`` replaced by ``trial`` (first, numbered from 0).
    """
    weights = resample_weights(members.sizes["member"], n_trials, np.random.default_rng(seed))
    return weighted_member_sums(members, weights)


#(t): Quantile levels for the quantile-shift curve
SHIFT_QUANTILES = np.round(np.arange(0.05, 0.951, 0.05), 2)


def quantile_shift(experiment, reference, quantiles=SHIFT_QUANTILES, n_boot=1000, seed=0):
    """Change in each quantile, experiment minus reference, pooling members and years, with a bootstrap range.

    The bootstrap resamples whole members (with replacement) in both
    ensembles, as in ``resample_members``, so each member's years
    stay together.

    Args:
        experiment, reference (xr.DataArray): Samples on (member, year), e.g. from ``response_change.final_years``.
        quantiles (Sequence[float]): Quantile levels.
        n_boot (int): Bootstrap resamples.
        seed (int): Random seed.

    Returns:
        xr.Dataset:
            experiment_quantiles, reference_quantiles   (quantile)
            shift                                       (quantile) experiment minus reference
            shift_lower, shift_upper                    (quantile) bootstrap 5-95% range
    """
    pool = ("member", "year")
    rng = np.random.default_rng(seed)
    exp_q = experiment.quantile(quantiles, dim=pool)
    ref_q = reference.quantile(quantiles, dim=pool)
    boot = (resample_members(experiment, n_boot, rng).quantile(quantiles, dim=pool)
            - resample_members(reference, n_boot, rng).quantile(quantiles, dim=pool))
    #(c): Move the quantile levels aside so xarray's (fast) quantile over trials can add its own dim
    band = (boot.rename(quantile="level").quantile([0.05, 0.95], dim="trial")
            .rename(quantile="bootstrap", level="quantile"))
    return xr.Dataset({
        "experiment_quantiles": exp_q,
        "reference_quantiles": ref_q,
        "shift": exp_q - ref_q,
        "shift_lower": band.sel(bootstrap=0.05, drop=True),
        "shift_upper": band.sel(bootstrap=0.95, drop=True),
    })


# ---------------------------------------------------------------------------
# The hist-nat bootstrap of the width and of the mean
# ---------------------------------------------------------------------------

@skip_empty
def create_bootstrap_tree(ds, window, last_years):
    """Every member cut into the ``window``-year windows that end in ``last_years``, the windows stacked as members.

    Each window is labelled by its last year (``window_end``), as ``rolling(...).construct`` labels it, and only
    complete windows are kept: those ending ``window - 1`` years or more after the first year. NaN inside a window
    (a season of another SAM phase, say) stay, so the bootstrap skips them.

    Example: members 0 and 1 over 1850-2014, ``window=21`` and ``last_years=[1870, 1935, 1950]``: each member gives
    the windows 1850-1870, 1915-1935 and 1930-1950, so ``member`` becomes 2 x 3 = 6 member-windows
    (member_true, window_end), and ``year`` 0-20, the year within the window.

    Args:
        ds (xr.Dataset | xr.DataArray): On (member, year, ...).
        window (int): Years in a window.
        last_years (Sequence[int]): The years the windows end in; those outside ``ds`` are ignored.

    Returns:
        The same type, ``member`` stacked from (member_true, window_end), ``year`` the position in the window.
    """
    complete = ds.year >= ds.year[0] + window - 1
    return (ds.rolling(year=window).construct('window')
            .sel(year=ds.year.isin(last_years) & complete)
            .rename(member='member_true', year='window_end')
            .stack(member=['member_true', 'window_end'])
            .rename(window='year'))


def bootstrap_draws(n_pool, n_draws, n_trials, seed=0):
    """Which members each bootstrap trial draws: ``n_draws`` positions in the pool at random, repeats allowed.

    Example: a pool of 5 and 3 draws. A trial drawing [4, 1, 4] uses member 4 twice and member 1 once, so member
    4's values count twice in that trial.

    Args:
        n_pool (int): Members in the pool (e.g. hist-nat's members x windows).
        n_draws (int): Draws per trial.
        n_trials (int): Trials.
        seed (int): Random seed: the same seed and pool size give the same draws.

    Returns:
        np.ndarray: (trial, draw) positions in the pool.
    """
    return np.random.default_rng(seed).integers(0, n_pool, size=(n_trials, n_draws))


@skip_empty
def bootstrap_trials(pool, func, n_draws, n_trials, chunks=None, seed=0, **kwargs):
    """Each bootstrap trial's statistic: ``func`` of its draws' values pooled, from ``bootstrap_draws``.

    Every trial draws ``n_draws`` members of the pool with replacement and ``func`` reduces its
    (draw, year) values, e.g. ``qc.quantile_range`` with ``dims=('draw', 'year')`` for the width or
    ``xr.Dataset.mean`` with ``dim=['draw', 'year']`` for the mean. Every grid point uses the same draws, and the
    same seed and pool size give the same draws, so the width and the mean are tested on the same trials.
    The draws are picked inside each block (``_block_trials``), so the drawn values only exist inside one task at a
    time. ``func`` runs on the cluster block by block, so it must come from a module the cluster has (an uploaded
    package, xarray), not from a notebook.

    Example: a pool of 200 member-windows of 21 years and 10 draws. Trial 0 draws positions [17, 152, 17, 88, ...]:
    member-window 17 twice, so its 21 values count twice among the trial's 210, and the width is Q95 - Q05 of those
    210.

    Args:
        pool (xr.Dataset | xr.DataArray): On (member, year, ...), e.g. ``create_bootstrap_tree`` output.
        func: Reduces one block on (trial, draw, year, ...) to (trial, ...).
        n_draws (int): Draws per trial.
        n_trials (int): Trials.
        chunks (dict | None): Chunks of the other dims, e.g. ``{'season': 1, 'lat': 10, 'lon': 20}``. A task holds
            n_trials x n_draws x years values at each of its block's points, so keep blocks small.
        seed (int): Random seed.
        **kwargs: Passed on to ``func``.

    Returns:
        The same type, with ``member`` and ``year`` replaced by ``trial`` (numbered from 0, the first dim), lazy.
    """
    draws_arr = bootstrap_draws(pool.sizes['member'], n_draws, n_trials, seed)

    #(c): The draws are positions, so the member index goes: xarray can't index a MultiIndex with a 2-D array
    member_coords = [name for name, coord in pool.coords.items() if 'member' in coord.dims]
    pool = pool.drop_vars(member_coords).chunk({**(chunks or {}), 'member': -1, 'year': -1})

    #(c): What one block returns, so dask knows the result's shape without running func: (trial, ...)
    template = pool.isel(member=0, year=0, drop=True).astype(float).expand_dims(trial=np.arange(n_trials))

    trials = xr.map_blocks(_block_trials, pool, kwargs={'func': func, 'draws_arr': draws_arr, **kwargs}, template=template)

    return trials


def _block_trials(block, func, draws_arr, **kwargs):
    """One block's trials: its members picked by ``draws_arr`` (numpy indexing, in memory), then reduced by ``func``.

    Example: a block of 120 member-windows × 21 years at 50 points, with draws_arr of shape (1000, 10), becomes
    (1000, 10, 21, 50) values, which ``func`` reduces to (1000, 50).

    Args:
        block (xr.Dataset | xr.DataArray): One block of the pool, on (member, year, ...), every member and year.
        func: Reduces (trial, draw, year, ...) to (trial, ...).
        draws_arr (np.ndarray): (trial, draw) positions in the pool, from ``bootstrap_draws``.
        **kwargs: Passed on to ``func``.

    Returns:
        The same type, on (trial, ...).
    """
    draws_da = xr.DataArray(draws_arr, dims=['trial', 'draw'], coords={'trial': np.arange(len(draws_arr))})

    drawn = block.isel(member=draws_da)

    block_trials = func(drawn, **kwargs).transpose('trial', ...)

    return block_trials

    

# @skip_empty
# def bootstrap_trials(pool, func, n_draws, n_trials, chunks=None, seed=0, **kwargs):
#     """Each bootstrap trial's statistic: ``func`` of its draws' values pooled, from ``bootstrap_draws``.

#     Every trial draws ``n_draws`` members of the pool with replacement and ``func`` reduces its
#     (draw, year) values, e.g. ``qc.quantile_range`` with ``dims=('draw', 'year')`` for the width or
#     ``xr.Dataset.mean`` with ``dim=['draw', 'year']`` for the mean. Every grid point uses the same draws, and the
#     same seed and pool size give the same draws, so the width and the mean are tested on the same trials.
#     ``func`` runs on the cluster block by block, so it must come from a module the cluster has (an uploaded package,
#     xarray), not from a notebook.

#     Example: a pool of 200 member-windows of 21 years and 10 draws. Trial 0 draws positions [17, 152, 17, 88, ...]:
#     member-window 17 twice, so its 21 values count twice among the trial's 210, and the width is Q95 - Q05 of those
#     210.

#     Args:
#         pool (xr.Dataset | xr.DataArray): On (member, year, ...), e.g. ``create_bootstrap_tree`` output.
#         func: Reduces one block on (trial, draw, year, ...) to (trial, ...).
#         n_draws (int): Draws per trial.
#         n_trials (int): Trials.
#         chunks (dict | None): Chunks of the other dims, e.g. ``{'season': 1, 'lat': 10, 'lon': 20}``. A block holds
#             n_trials x n_draws x years values at each of its points, so keep blocks small.
#         seed (int): Random seed.
#         **kwargs: Passed on to ``func``.

#     Returns:
#         The same type, with ``member`` and ``year`` replaced by ``trial`` (numbered from 0), lazy.
#     """
#     draws_da = xr.DataArray(bootstrap_draws(pool.sizes['member'], n_draws, n_trials, seed),
#                             dims=['trial', 'draw'], coords={'trial': np.arange(n_trials)})
#     #(c): The draws are positions, so the member index goes: xarray can't index a MultiIndex with a 2-D array
#     member_coords = [name for name, coord in pool.coords.items() if 'member' in coord.dims]
#     pool_trials = (pool.drop_vars(member_coords)
#                    .chunk({**(chunks or {}), 'member': -1, 'year': -1})
#                    .isel(member=draws_da))
#     #(c): What one block returns, so dask knows the result's shape without running func: (trial, ...)
#     template = pool_trials.isel(draw=0, year=0, drop=True).astype(float)
#     return xr.map_blocks(func, pool_trials, kwargs=kwargs, template=template)


# ---------------------------------------------------------------------------
# The permutation test of a difference in means, whole members relabelled
# ---------------------------------------------------------------------------

def permutation_weights(n_permutations, n_exp, n_nat, rng):
    """Random relabellings of ``n_exp + n_nat`` members, each as a row of weights.

    A row has +1/n_exp on the members relabelled as the experiment and
    -1/n_nat on the rest, so ``weights @ member_means`` is each relabelling's
    difference in means. The experiment's members come first in the pool.

    Example: 3 experiment members and 2 hist-nat ones, pooled. The random
    numbers [0.6, 0.2, 0.9, 0.1, 0.4] sort to the order [3, 1, 4, 0, 2], so
    pooled members 3, 1 and 4 are relabelled as the experiment:
    [-1/2, 1/3, -1/2, 1/3, 1/3]. Notebook calc_02b (section *Mean Change and Signal to Noise*) checks the first row.

    Returns:
        np.ndarray: (n_permutations, n_exp + n_nat).
    """
    #(c): One random number per pooled member; their order shuffles the members
    order = np.argsort(rng.random((n_permutations, n_exp + n_nat)), axis=1)
    weights = np.full((n_permutations, n_exp + n_nat), -1 / n_nat)
    #(c): The first n_exp members of each shuffle are relabelled as the experiment
    np.put_along_axis(weights, order[:, :n_exp], 1 / n_exp, axis=1)
    return weights


def _member_block_pvalue(experiment, hist_nat, n_permutations, batch_size, seed):
    """Two-sided permutation p-values of the difference in means, for arrays on (..., member)."""
    n_exp, n_nat = experiment.shape[-1], hist_nat.shape[-1]
    observed = experiment.mean(-1) - hist_nat.mean(-1)
    pooled = np.nan_to_num(np.concatenate([experiment, hist_nat], axis=-1))
    rng = np.random.default_rng(seed)
    at_least = np.zeros(observed.shape)
    at_most = np.zeros(observed.shape)
    for start in range(0, n_permutations, batch_size):
        weights = permutation_weights(min(batch_size, n_permutations - start), n_exp, n_nat, rng)
        differences = pooled @ weights.T
        at_least += (differences >= observed[..., None]).sum(-1)
        at_most += (differences <= observed[..., None]).sum(-1)
    pvalue = np.minimum(1, 2 * np.minimum(at_least + 1, at_most + 1) / (n_permutations + 1))
    return np.where(np.isfinite(observed), pvalue, np.nan)


@skip_empty
def member_block_pvalue(experiment, hist_nat, n_permutations=5000, batch_size=500, seed=0):
    """Permutation p-value of the difference in means, experiment minus hist-nat, permuting whole members.

    Give it each member's mean over the years tested (e.g. the final
    ``WINDOW`` years): permuting member means is permuting whole members, each
    keeping its years together. A pooled t-test treats every member-year as
    independent, but a member's years are serially correlated; members are
    independent realisations, so this test respects that correlation.

    Each permutation relabels the pooled members, as many as the experiment
    has as the experiment and the rest as hist-nat (``permutation_weights``,
    the experiment's members first), and takes the difference in means. The
    p-value is two-sided, with the +1 correction, as in
    ``pvalue_two_sided``. The permutations are drawn in batches of
    ``batch_size``, one matrix product each, from ``np.random.default_rng(seed)``.

    Args:
        experiment, hist_nat (xr.DataArray | xr.Dataset): Member means on (member, ...); the numbers of
            members may differ.
        n_permutations (int): Relabellings.
        batch_size (int): Relabellings per matrix product.
        seed (int): Random seed.

    Returns:
        The same type, without ``member``; NaN where the difference in means is NaN.
    """
    if experiment.chunks:
        experiment = experiment.chunk({"member": -1})
    if hist_nat.chunks:
        hist_nat = hist_nat.chunk({"member": -1})
    return xr.apply_ufunc(
        _member_block_pvalue, experiment, hist_nat,
        input_core_dims=[["member"], ["member"]], exclude_dims={"member"},
        kwargs=dict(n_permutations=n_permutations, batch_size=batch_size, seed=seed),
        dask="parallelized", output_dtypes=[float],
    )


# ---------------------------------------------------------------------------
# How many models agree
# ---------------------------------------------------------------------------

def model_agreement(change, significant=None, dim="model", *, sign_threshold, significant_threshold):
    """Collapse a per-model field into a multi-model summary (IPCC AR6 "advanced approach").

    Args:
        change (xr.DataArray): Per-model change, with ``dim``.
        significant (xr.DataArray | None): Per-model boolean significance.
        sign_threshold (float): Fraction of models that must share the sign of the median (``config.SIGN_THRESHOLD``).
        significant_threshold (float): Fraction of models that must be significant
            (``config.SIGNIFICANT_THRESHOLD``).

    Returns:
        xr.Dataset: ``median``, ``n_models``, ``sign_agreement`` and, with
        ``significant``, ``significant_fraction`` plus the three mutually exclusive
        categories ``robust`` (significant and agreeing), ``conflicting``
        (significant but disagreeing) and ``no_signal`` (too few significant).
    """
    valid = change.notnull()
    n_models = valid.sum(dim)
    median = change.median(dim)
    sign_agreement = (np.sign(change) == np.sign(median)).where(valid).sum(dim) / n_models

    out = {"median": median, "n_models": n_models, "sign_agreement": sign_agreement}

    if significant is not None:
        significant_fraction = (significant.astype(bool) & valid).sum(dim) / n_models
        is_significant = significant_fraction >= significant_threshold
        agrees = sign_agreement >= sign_threshold
        out.update(
            significant_fraction=significant_fraction,
            robust=is_significant & agrees,
            conflicting=is_significant & ~agrees,
            no_signal=~is_significant & (n_models > 0),
        )

    return xr.Dataset(out)


def significant_counts(change, significant, dim="model"):
    """How many models have a significant increase, and how many a significant decrease.

    A model with no data at a point (NaN change) counts in neither.

    Args:
        change (xr.DataArray): Per-model change, with ``dim``.
        significant (xr.DataArray): Per-model boolean significance, the same dims.
        dim (str): The dim counted over.

    Returns:
        xr.DataArray: Counts with a ``direction`` dim of ["increase", "decrease"], and ``dim`` reduced.
    """
    increase = (significant & (change > 0)).sum(dim)
    decrease = (significant & (change < 0)).sum(dim)
    return xr.concat([increase, decrease], dim=xr.Variable("direction", ["increase", "decrease"]))


def significant_sign(change, significant):
    """+1 where a change is significant and positive, -1 significant and negative, 0 not significant; NaN without data."""
    return np.sign(change).where(significant, 0).where(change.notnull())


def robust_sign(change, significant, threshold, dim="model"):
    """Where the models agree: +1 where at least ``threshold`` of them have a significant increase, -1 a decrease.

    0 elsewhere, and NaN where no model has data. The fraction is of the
    models with data at each point, so with six models and a threshold of
    0.66 four must agree; with two, both. Both signs cannot pass a threshold
    above one half.

    Args:
        change (xr.DataArray): Per-model change, with ``dim``.
        significant (xr.DataArray): Per-model boolean significance, the same dims.
        threshold (float): Fraction of the models that must have a significant change of one sign
            (``config.SIGNIFICANT_THRESHOLD``, after the IPCC AR6 advanced approach).
        dim (str): The dim counted over.

    Returns:
        xr.DataArray: -1, 0 or +1 (float, for the NaN), ``dim`` reduced.
    """
    counts = significant_counts(change, significant, dim)
    n_models = change.notnull().sum(dim)
    increase = counts.sel(direction="increase", drop=True) >= threshold * n_models
    decrease = counts.sel(direction="decrease", drop=True) >= threshold * n_models
    return (increase.astype(float) - decrease.astype(float)).where(n_models > 0)


# ---------------------------------------------------------------------------
# Welch's t-test
# ---------------------------------------------------------------------------

@skip_empty
def ttest_welch(da1, da2, dims=("year", "member"), variable=None):
    """Welch's t-test across ``dims``, returning ``t`` and the two-sided ``p``.

    Takes two DataArrays, or two Datasets (as ``xr.map_over_datasets`` gives them) with ``variable`` naming the one
    tested. Missing values are left out: n is the number of values there are, as for the means and variances.

    Example: 10 members × 21 years is 210 values, but a SAM phase keeps about a third of the seasons (the rest NaN), so
    n is about 70, not 210. Counting 210 would make the standard error too small and p far too small.
    """
    if isinstance(da1, xr.Dataset):
        da1, da2 = da1[variable], da2[variable]

    #(c): The values that are there, not the size of the array
    n1 = da1.count(dims)
    n2 = da2.count(dims)

    m1, m2 = da1.mean(dims), da2.mean(dims)
    v1, v2 = da1.var(dims, ddof=1), da2.var(dims, ddof=1)

    se2 = v1 / n1 + v2 / n2
    t = (m1 - m2) / np.sqrt(se2)

    df = se2**2 / (
        (v1 / n1) ** 2 / (n1 - 1)
        + (v2 / n2) ** 2 / (n2 - 1)
    )

    p = 2 * scipy.special.stdtr(df, -np.abs(t))

    return xr.Dataset({"t": t, "p": p})
