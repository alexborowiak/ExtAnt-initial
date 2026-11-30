"""Optimal fingerprinting (notebook fingerprinting_01): how much of each forcing's simulated pattern of trends is in the
observed trends, y = β₁x₁ + β₂x₂ + ... + ε.

The fits work on numpy arrays: the observations y (n,), the fingerprints X (n, k), the noise covariance C (n, n), noise
samples (s, n) and the fingerprints' effective ensemble sizes n_eff (k,).

The method follows Allen and Tett (1999, Clim. Dyn.), Allen and Stott (2003, Clim. Dyn.) and Ribes, Planton and Terray
(2013, Clim. Dyn.: regularised optimal fingerprinting); Hegerl and Zwiers (2011, WIREs Clim. Change) review it.

Sections
--------
1. Regions and signal sets
2. Fingerprints and effective ensemble sizes
3. Noise: samples, the covariance
4. Fitting: prewhitening, OLS and TLS
5. Uncertainty: Monte Carlo
6. The residual consistency test
"""

import numpy as np
import xarray as xr

from .utils.datatree import skip_empty

# ---------------------------------------------------------------------------
# 1. Regions and signal sets
# ---------------------------------------------------------------------------

#(t): Regions as lat/lon selections on the LESFMIP grid (boxes; which to use is still open)
REGIONS = {
    "Antarctica (90–65°S)": {"lat": slice(-90, -65)},
    "Antarctic Peninsula": {"lat": slice(-75, -62.5), "lon": slice(-75, -55)},
    "Southern Ocean (65–50°S)": {"lat": slice(-65, -50)},
}

#(t): The signal sets, from one signal to four: each signal is a sum of experiments' responses, with coefficients.
#(t): ANT is historical minus hist-nat; OTH (aerosols and ozone) is hist-aer plus hist-totalO3. Every set with more
#(t): than one signal assumes the single forcings add up
SIGNAL_SETS = {
    "1 signal": {"ALL": {"historical": 1}},
    "2 signals": {"ANT": {"historical": 1, "hist-nat": -1}, "NAT": {"hist-nat": 1}},
    "3 signals": {"GHG": {"hist-GHG": 1}, "OTH": {"hist-aer": 1, "hist-totalO3": 1}, "NAT": {"hist-nat": 1}},
    "4 signals": {"GHG": {"hist-GHG": 1}, "AER": {"hist-aer": 1}, "O3": {"hist-totalO3": 1}, "NAT": {"hist-nat": 1}},
}

#(t): The signal set shown step by step, and the fit of the final result (total least squares)
MAIN_SET = "4 signals"
METHOD = "tls"


# ---------------------------------------------------------------------------
# 2. Fingerprints and effective ensemble sizes
# ---------------------------------------------------------------------------

def coefficients(signals: dict, experiments: list[str]) -> xr.DataArray:
    """For the fingerprints: how much of each experiment's response goes into each signal, on (signal, experiment).

    Example: ANT = historical - hist-nat gives 1 for historical, -1 for hist-nat and 0 for every other experiment.
    """
    return xr.DataArray([[float(signal.get(experiment, 0)) for experiment in experiments]
                         for signal in signals.values()],
                        dims=("signal", "experiment"), coords={"signal": list(signals), "experiment": list(experiments)})


def model_fingerprints(ensemble_means: xr.DataArray, signals: dict) -> xr.DataArray:
    """Each signal's fingerprint in each model: its experiments' ensemble means, on (model, experiment, entry), times
    their coefficients and added up, on (signal, model, entry). NaN where a model doesn't have one of its experiments.

    Example: ANT in a model whose historical ensemble mean is (0.3, 0.1) and hist-nat's (0.05, 0.0) is (0.25, 0.1).
    """
    weights = coefficients(signals, list(ensemble_means["experiment"].values))
    used = weights != 0
    #(c): Missing experiments are filled with 0 for the sum, then the signals that needed one are blanked
    total = (weights * ensemble_means.fillna(0)).sum("experiment")
    complete = (ensemble_means.notnull() | ~used).all("experiment")
    return total.where(complete).transpose("signal", "model", ...)


def effective_members(members: xr.DataArray, signals: dict) -> xr.DataArray:
    """For total least squares and the Monte Carlo: how much internal variability is left in each signal's multi-model
    fingerprint, as an effective ensemble size on (signal), from the members of each model and experiment, on (model,
    experiment).

    A signal Σ cₑ x̄ₑ averaged over M models with mₑⱼ members of experiment e has n_eff = M² / Σⱼ Σₑ cₑ² / mₑⱼ. Only
    the models with all of the signal's experiments count, as in ``model_fingerprints``.

    Example: one experiment in two models with 10 and 40 members: n_eff = 4 / (1/10 + 1/40) = 32.
    """
    weights = coefficients(signals, list(members["experiment"].values))
    used = weights != 0
    complete = (members.notnull() | ~used).all("experiment")
    inverse = (weights ** 2 / members).where(used, 0).sum("experiment").where(complete)
    n_models = complete.sum("model")
    return (n_models ** 2 / inverse.sum("model")).rename("n_eff")


def model_effective_members(members: xr.DataArray, signals: dict) -> xr.DataArray:
    """For the robustness check: the effective ensemble size of each model's own fingerprint, 1 / Σₑ cₑ² / mₑ, on
    (signal, model).

    Example: ANT = historical - hist-nat with 10 and 20 members: 1 / (1/10 + 1/20) = 6.7.
    """
    weights = coefficients(signals, list(members["experiment"].values))
    used = weights != 0
    complete = (members.notnull() | ~used).all("experiment")
    return (1 / (weights ** 2 / members).where(used, 0).sum("experiment")).where(complete).rename("n_eff")


# ---------------------------------------------------------------------------
# 3. Noise: samples, the covariance
# ---------------------------------------------------------------------------

@skip_empty
def ensemble_anomalies(members: xr.Dataset, dim: str = "member") -> xr.Dataset:
    """For the noise samples: each member minus its ensemble's mean, scaled by √(m / (m - 1)).

    Removing the ensemble mean removes the forced response, but also a 1/m share of each member's own noise, which the
    scaling puts back. Example: with 5 members the anomalies are multiplied by √(5/4) = 1.12.
    """
    m = members.sizes[dim]
    return (members - members.mean(dim)) * np.sqrt(m / (m - 1))


def pool_samples(tree: xr.DataTree, variable: str) -> xr.DataArray:
    """For the noise covariances: every member of every node of a tree of ``ensemble_anomalies`` as one set of noise
    samples, on (sample, entry), in two independent halves (``half`` 0 and 1).

    The halves alternate within each ensemble (its first, third, ... members in half 0, its second, fourth, ... in
    half 1), so each half has members of every model and experiment. ``model``, ``experiment`` and ``member`` label
    each sample.
    """
    pieces = []
    for node in tree.leaves:
        da = node[variable].transpose("member", "entry")
        n = da.sizes["member"]
        pieces.append(da.rename(member="sample").assign_coords(
            model=("sample", [node.parent.name] * n), experiment=("sample", [node.name] * n),
            member=("sample", [str(m) for m in da["member"].values]), half=("sample", np.arange(n) % 2)))
    samples = xr.concat(pieces, dim="sample")
    return samples.drop_vars("sample").assign_coords(sample=np.arange(samples.sizes["sample"]))


def ledoit_wolf(samples: np.ndarray) -> tuple[np.ndarray, float]:
    """For the noise covariances: Ledoit and Wolf's (2004, J. Multivar. Anal., 88, 365-411) shrunk covariance of noise
    samples (s, n) with a mean of zero, and how much it was shrunk (λ, 0 to 1).

    The sample covariance S of a few hundred samples in a few dozen entries is noisy, and its smallest eigenvalues far
    too small, which inverting it turns into the largest weights. So it is moved part of the way towards μ I, the
    mean variance μ in every entry: Σ = (1 - λ) S + λ μ I, with λ estimated from the samples (the same numbers as
    ``sklearn.covariance.ledoit_wolf(samples, assume_centered=True)``).

    Example: λ = 0.2 and S's eigenvalues [4, 1, 0.01], whose mean is μ = 1.67, give 0.8 * [4, 1, 0.01] + 0.2 * 1.67 =
    [3.53, 1.13, 0.34]: the smallest goes from 0.01 to 0.34, so its weight in the fit drops from 100 to 3. If S is 2
    from μ I (delta) and 0.5 of that is sampling noise (beta), λ = 0.25.
    """
    X = np.asarray(samples, dtype=float)
    n_samples, n_entries = X.shape
    sample_covariance = X.T @ X / n_samples
    variances = np.diag(sample_covariance)
    mu = variances.sum() / n_entries
    #(c): delta: how far S is from μI; beta: how much of that distance is sampling noise (each over n_entries)
    squared = X ** 2
    beta_sum = np.sum(squared.T @ squared)
    delta_sum = np.sum((X.T @ X) ** 2) / n_samples ** 2
    beta = (beta_sum / n_samples - delta_sum) / (n_entries * n_samples)
    delta = (delta_sum - 2 * mu * variances.sum() + n_entries * mu ** 2) / n_entries
    shrinkage = min(beta, delta) / delta
    covariance = (1 - shrinkage) * sample_covariance + shrinkage * mu * np.eye(n_entries)
    return covariance, float(shrinkage)


# ---------------------------------------------------------------------------
# 4. Fitting: prewhitening, OLS and TLS
# ---------------------------------------------------------------------------

def inverse_sqrt(covariance: np.ndarray) -> np.ndarray:
    """For prewhitening: P = C^(-1/2), from C's eigendecomposition, so that noise with covariance C has the identity
    covariance after P (P C Pᵀ = I).

    Example: C = diag(4, 1) gives P = diag(0.5, 1).
    """
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    return eigenvectors @ np.diag(eigenvalues ** -0.5) @ eigenvectors.T


def fit_ols(y: np.ndarray, X: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """The scaling factors β (k,) by generalised least squares, β = (Xᵀ C⁻¹ X)⁻¹ Xᵀ C⁻¹ y, as ordinary least squares
    after prewhitening y and X by P = C^(-1/2).

    It treats the fingerprints as exact, so with noisy ones (few members, e.g. ozone) β is biased towards 0.

    Example: y = (2, 1), one fingerprint (1, 1) and C = diag(4, 1): β = (2/4 + 1) / (1/4 + 1) = 1.2.
    """
    P = inverse_sqrt(covariance)
    return np.linalg.lstsq(P @ X, P @ y, rcond=None)[0]


def fit_tls(y: np.ndarray, X: np.ndarray, covariance: np.ndarray, n_eff: np.ndarray) -> np.ndarray:
    """The scaling factors β (k,) by total least squares (Allen and Stott, 2003, Clim. Dyn., 21, 477-491), which allows
    each fingerprint noise of 1/n_eff of the observations'.

    y and X are prewhitened, so y's noise has a variance of 1, and each fingerprint is scaled by √n_eff, so its noise
    has a variance of 1 too. β then comes from the direction in which Z = [Xs, y] varies least, its last right
    singular vector v: βs = -v[:k] / v[k], and β = βs √n_eff.

    Example: 2 entries, one fingerprint, and y = 2 x exactly, so Z = [[1, 2], [2, 4]]. Z times [2, -1] is [0, 0], so
    v = [2, -1] / √5 and β = -(2 / √5) / (-1 / √5) = 2.
    """
    P = inverse_sqrt(covariance)
    scale = np.sqrt(np.asarray(n_eff, dtype=float))
    Z = np.column_stack([(P @ X) * scale, P @ y])
    v = np.linalg.svd(Z)[2][-1]
    return -v[:-1] / v[-1] * scale


def fit(y: np.ndarray, X: np.ndarray, covariance: np.ndarray, n_eff: np.ndarray | None = None,
        method: str = "ols") -> np.ndarray:
    """For the steps that run either fit: ``fit_ols`` or ``fit_tls``, by name ("ols" or "tls")."""
    if method == "ols":
        return fit_ols(y, X, covariance)
    if method == "tls":
        return fit_tls(y, X, covariance, n_eff)
    raise ValueError(f"method must be 'ols' or 'tls', got {method!r}")


def fit_each(y: xr.DataArray, fingerprints: xr.DataArray, n_eff: xr.DataArray, covariance: np.ndarray,
             method: str = "ols") -> xr.DataArray:
    """For the robustness check: ``fit`` with every set of fingerprints along any other dim (e.g. each model's own), on
    every observed vector along any other dim (e.g. obs).

    y is on (entry, ...), the fingerprints on (signal, entry, ...) and n_eff on (signal, ...); β is on their other dims
    and (signal), NaN where a fingerprint is missing (a model without one of its experiments).
    """
    def one(y_arr, X, n):
        if not np.all(np.isfinite(X)):
            return np.full(X.shape[1], np.nan)
        return fit(y_arr, X, covariance, n, method)

    return xr.apply_ufunc(one, y, fingerprints, n_eff, input_core_dims=[["entry"], ["entry", "signal"], ["signal"]],
                          output_core_dims=[["signal"]], vectorize=True).rename("beta")


def ols_covariance(X: np.ndarray, covariance_1: np.ndarray, covariance_2: np.ndarray) -> np.ndarray:
    """For checking the Monte Carlo range: the covariance of the OLS β, A C₂ Aᵀ with A = (Xᵀ C₁⁻¹ X)⁻¹ Xᵀ C₁⁻¹, where C₁
    weighted the fit and C₂ is an independent estimate of the noise. It leaves out the fingerprints' noise.

    Example: one fingerprint (1, 1) and C₁ = C₂ = diag(4, 1): A = (0.2, 0.8), so A C₂ Aᵀ = 0.16 + 0.64 = 0.8.
    """
    inverse = np.linalg.inv(covariance_1)
    A = np.linalg.solve(X.T @ inverse @ X, X.T @ inverse)
    return A @ covariance_2 @ A.T


# ---------------------------------------------------------------------------
# 5. Uncertainty: Monte Carlo
# ---------------------------------------------------------------------------

def _perturbed(y, X, noise, n_eff, rng):
    """For the Monte Carlo and the residual test: y plus one noise sample, and each fingerprint plus another divided by
    √n_eff, all drawn at random (with replacement) from the noise samples."""
    picks = rng.integers(0, noise.shape[0], size=X.shape[1] + 1)
    y_new = y + noise[picks[0]]
    X_new = X + noise[picks[1:]].T / np.sqrt(np.asarray(n_eff, dtype=float))
    return y_new, X_new


def monte_carlo(y: np.ndarray, X: np.ndarray, covariance: np.ndarray, noise: np.ndarray, n_eff: np.ndarray,
                method: str = "ols", n_trials: int = 1000, seed: int = 0) -> np.ndarray:
    """For β's range: the fit repeated on noisy copies of the observations and the fingerprints, giving the β of every
    trial, (n_trials, k).

    Each trial adds a noise sample, drawn with replacement from ``noise`` (the half not used for the fit's covariance),
    to y, and to each fingerprint another divided by √n_eff, then refits with the same covariance. The 5th to 95th
    percentiles of the trials' β are the usual 90% range of detection and attribution.
    """
    rng = np.random.default_rng(seed)
    betas = np.empty((n_trials, X.shape[1]))
    for trial in range(n_trials):
        y_new, X_new = _perturbed(y, X, noise, n_eff, rng)
        betas[trial] = fit(y_new, X_new, covariance, n_eff, method)
    return betas


# ---------------------------------------------------------------------------
# 6. The residual consistency test
# ---------------------------------------------------------------------------

def residual_statistic(y: np.ndarray, X: np.ndarray, beta: np.ndarray, covariance: np.ndarray) -> float:
    """For the residual consistency test: rᵀ C⁻¹ r, with r = y - Xβ, how big what the fit leaves over is in units of
    internal variability.

    Example: r = (1, 2) and C = diag(1, 4): 1 + 4/4 = 2.
    """
    residual = y - X @ beta
    return float(residual @ np.linalg.solve(covariance, residual))


def residual_test(y: np.ndarray, X: np.ndarray, beta: np.ndarray, covariance_1: np.ndarray, covariance_2: np.ndarray,
                  noise: np.ndarray, n_eff: np.ndarray, method: str = "ols", n_trials: int = 1000,
                  seed: int = 0) -> dict:
    """Whether what the fit leaves over is as large as internal variability alone would make it: the residual
    consistency test (Allen and Tett, 1999, Clim. Dyn., 15, 419-434).

    The observed statistic rᵀ C₂⁻¹ r is compared with the same statistic for n_trials pseudo-observations, Xβ plus a
    noise sample, each fitted the same way (with C₁ and the fingerprints perturbed as in ``monte_carlo``). The p-value
    is the share of them at least as large, (1 + count) / (n_trials + 1); below 0.05 the fit is inconsistent and its β
    should not be trusted. Returns ``statistic``, ``null`` (the pseudo-observations' statistics) and ``pvalue``.

    Example: 1000 pseudo-observations, 12 of them with a statistic at least the observed one: p = 13 / 1001 = 0.013.
    """
    rng = np.random.default_rng(seed)
    observed = residual_statistic(y, X, beta, covariance_2)
    expected = X @ beta
    null = np.empty(n_trials)
    for trial in range(n_trials):
        y_new, X_new = _perturbed(expected, X, noise, n_eff, rng)
        beta_new = fit(y_new, X_new, covariance_1, n_eff, method)
        null[trial] = residual_statistic(y_new, X_new, beta_new, covariance_2)
    pvalue = (1 + np.sum(null >= observed)) / (n_trials + 1)
    return {"statistic": observed, "null": null, "pvalue": float(pvalue)}
