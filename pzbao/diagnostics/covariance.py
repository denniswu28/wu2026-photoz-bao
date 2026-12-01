"""Reusable covariance diagnostics. Inputs and experiment choices are explicit arguments."""

from __future__ import annotations

import numpy as np

from pzbao.artifacts import resolve_saved_path

from ..covariance import tune_shot_noise_rescaling

import copy

from pathlib import Path

import hashlib

import importlib.util

import json

from scipy.linalg import cho_factor, cho_solve

from scipy.special import eval_legendre, spherical_jn


def leave_one_out_calibration(components, vectors, realization_ids, *, search_limits, points):
    """Repeat the configured scalar objective after omitting each realization in turn.

    The smooth radial target, RascalC components and estimator weights stay fixed. The
    resulting spread describes sensitivity to the calibration vectors, not independent
    validation or uncertainty propagated through the full shared-input calculation.
    """
    values = np.asarray(vectors, dtype=float)
    identifiers = np.asarray(realization_ids)
    if (
        values.ndim != 2
        or values.shape[0] < 3
        or values.shape[1] < 1
        or (not np.all(np.isfinite(values)))
        or (identifiers.shape != (values.shape[0],))
        or (identifiers.dtype.kind not in "iu")
        or np.any(identifiers < 0)
        or (len(np.unique(identifiers)) != len(identifiers))
    ):
        raise ValueError(
            "calibration needs finite vectors and at least three unique integer mock IDs"
        )

    def calibrate(sample):
        return tune_shot_noise_rescaling(
            components,
            np.atleast_2d(np.cov(sample, rowvar=False, ddof=1)),
            search_limits=search_limits,
            points=points,
        )

    full = calibrate(values)
    omitted = []
    for index, identifier in enumerate(identifiers):
        result = calibrate(np.delete(values, index, axis=0))
        omitted.append(
            {
                "omitted_realization_id": int(identifier),
                "calibration_realization_ids": np.delete(identifiers, index).tolist(),
                "delta_from_full": result["shot_noise_rescaling"] - full["shot_noise_rescaling"],
                **result,
            }
        )
    return {
        "method": "leave_one_realization_out",
        "fixed_inputs": ["radial_selection", "covariance_components", "estimator_weights"],
        "interpretation": "Sensitivity to calibration vectors conditional on the published shared inputs; not independent coverage validation or full-chain uncertainty propagation.",
        "realization_ids": identifiers.tolist(),
        "full_ensemble": full,
        "leave_one_out": omitted,
    }


def covariance_intervention(current, *, scale=1.0, historical=None, mode="full"):
    current = np.asarray(current, dtype=float)
    if current.ndim != 2 or current.shape[0] != current.shape[1]:
        raise ValueError("covariance must be square")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("covariance scale must be finite and positive")
    matrices = [current] if historical is None else [current, np.asarray(historical, dtype=float)]
    for matrix in matrices:
        if matrix.shape != current.shape or not np.all(np.isfinite(matrix)):
            raise ValueError("covariance matrices must have identical finite axes")
        np.testing.assert_allclose(matrix, matrix.T, rtol=0, atol=1e-12)
        np.linalg.cholesky(matrix)
    if historical is None:
        if mode != "full":
            raise ValueError("historical covariance identity is required for decomposition")
        return current * scale
    historical = matrices[1]
    if mode == "full":
        result = historical
    elif mode == "amplitude":
        result = current * np.exp(np.mean(np.log(np.diag(historical) / np.diag(current))))
    elif mode == "correlation":
        ratio = np.sqrt(np.diag(current) / np.diag(historical))
        result = historical * ratio[:, None] * ratio[None, :]
    else:
        raise ValueError("unknown covariance decomposition")
    np.linalg.cholesky(result)
    return result * scale


def covariance_metrics(matrix, vectors):
    """Project scatter without ever inverting the rank-deficient sample covariance."""
    matrix = np.asarray(matrix, dtype=float)
    vectors = np.asarray(vectors, dtype=float)
    if vectors.ndim != 2 or vectors.shape[1] != matrix.shape[0] or len(vectors) != 25:
        raise ValueError("covariance diagnostic requires all 25 compatible vectors")
    covariance_intervention(matrix)
    scatter = np.cov(vectors, rowvar=False, ddof=1)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    residual = vectors - vectors.mean(axis=0)
    whitened = np.linalg.solve(np.linalg.cholesky(matrix), residual.T).T
    return {
        "diagonal": np.diag(matrix).tolist(),
        "scatter_diagonal": np.diag(scatter).tolist(),
        "variance_over_mock_scatter": (np.diag(matrix) / np.diag(scatter)).tolist(),
        "eigenvalues": eigenvalues.tolist(),
        "condition_number": float(eigenvalues[-1] / eigenvalues[0]),
        "eigenmode_scatter_over_prediction": (
            np.diag(eigenvectors.T @ scatter @ eigenvectors) / eigenvalues
        ).tolist(),
        "whitened_residual_norm_squared": np.sum(whitened**2, axis=1).tolist(),
        "mean_scaling": "individual covariance divided by 25 exactly once",
    }


class Unavailable(ValueError):
    """A required scientific input is missing or incompatible; never impute it."""


def infer_counts(dd, power):
    """Use companion NGC header and verified uniform-weight cap-summed DD."""
    north = int(power["data_size1"])
    weight = float(power["sum_data_weights1"]) / north if north > 0 else np.nan
    occupied = np.asarray(dd["ncounts"]) > 0
    if (
        north <= 0
        or not np.isfinite(weight)
        or weight <= 0
        or (not dd["autocorr"])
        or (not occupied.any())
    ):
        raise Unavailable("invalid historical auto-count/header metadata")
    ratio = np.asarray(dd["wcounts"])[occupied] / np.asarray(dd["ncounts"])[occupied]
    error = float(np.max(np.abs(ratio / weight**2 - 1)))
    remainder = float(dd["wnorm"]) / weight**2 - north * (north - 1)
    if not np.isfinite(error) or error > 1e-08 or (not np.isfinite(remainder)) or (remainder < 0):
        raise Unavailable("historical DD and uniform header weights disagree")
    root = (1 + np.sqrt(1 + 4 * remainder)) / 2
    integer_error = float(abs(root - round(root)))
    if integer_error > 0.01 or round(root) <= 0:
        raise Unavailable("historical SGC count has no positive integer solution")
    return ({"NGC": north, "SGC": int(round(root))}, error, integer_error)


def common_historical_matrix(matrices, metadata, expected_poles, actual_poles):
    """Consume a documented per-realization matrix, never infer scale from amplitude.

    Even identical matrices in 25 individual profiles do not prove cov_scale=1.
    A directly saved normalization declaration is required for the mean crossover.
    """
    if list(actual_poles) != list(expected_poles):
        raise Unavailable("historical and current fitted multipoles differ")
    values = np.asarray(matrices, dtype=float)
    if len(values) != 25 or len(metadata) != 25:
        raise Unavailable("historical covariance requires all 25 individual products")
    for attrs in metadata:
        declarations = [
            container
            for container in (attrs, attrs.get("observable", {}))
            if isinstance(container, dict)
        ]
        scales = [c["cov_scale"] for c in declarations if "cov_scale" in c]
        labels = [
            c["covariance_normalization"] for c in declarations if "covariance_normalization" in c
        ]
        if not scales and (not labels):
            raise Unavailable("historical covariance normalization is not directly recorded")
        if any((float(s) != 1.0 for s in scales)) or any((s != "individual_mock" for s in labels)):
            raise Unavailable("historical covariance is not documented as single-realization C")
    matrix = covariance_intervention(values[0])
    for candidate in values[1:]:
        if not np.array_equal(candidate, matrix):
            raise Unavailable("historical mocks use different matrices; no common mean covariance")
    return matrix


def swap_covariance(saved, matrix):
    """Replace only the likelihood matrices, keeping vectors/window byte-identical."""
    changed = copy.deepcopy(saved)
    matrix = covariance_intervention(matrix)
    if matrix.shape != saved["arrays"]["covariance"].shape:
        raise Unavailable("historical covariance dimension differs")
    count = len(saved["arrays"]["realization_ids"])
    if count != 25:
        raise ValueError("the crossover requires 25 mocks")
    changed["arrays"].update(covariance=matrix, mean_covariance=matrix / count)
    for key in ("vectors", "separations", "fit_edges", "multipoles", "realization_ids"):
        np.testing.assert_array_equal(changed["arrays"][key], saved["arrays"][key])
    for key in saved["window"]:
        np.testing.assert_array_equal(changed["window"][key], saved["window"][key])
    return changed


def require_attainable(counts, preparation, case, bin_names, mock_ids):
    if preparation["realization_ids"] != mock_ids:
        raise Unavailable("availability evidence belongs to another mock cohort")
    evidence = {}
    for cap in ("NGC", "SGC"):
        available = np.asarray(
            preparation["conditions"][case["condition"]][cap]["attainable_counts_by_mock"]
        )
        if (
            available.shape != (len(mock_ids), len(bin_names))
            or available.dtype.kind not in "iu"
            or np.any(available < 0)
        ):
            raise Unavailable("invalid per-mock attainable-count evidence")
        evidence[cap] = dict(zip(bin_names, available.min(axis=0).tolist()))
        for name in bin_names:
            if counts[cap][name] > evidence[cap][name]:
                raise Unavailable(
                    f"{name} {cap}: historical target {counts[cap][name]} exceeds common availability {evidence[cap][name]}"
                )
    return evidence


def covariance_correlation(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or (not np.isfinite(matrix).all())
        or (not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-14))
        or np.any(np.diag(matrix) <= 0)
    ):
        raise ValueError("invalid covariance axes, symmetry or diagonal")
    sd = np.sqrt(np.diag(matrix))
    return matrix / np.outer(sd, sd)


_bgs_depth_robustness_MATCHED_KEYS = (
    "route",
    "cap",
    "geometry",
    "realization_ids",
    "run_name",
    "code_commit",
    "analysis_config_sha256",
    "ordering",
    "seed",
    "nthread",
    "random_coordinate_state",
    "data_count",
    "random_count",
    "multipoles",
    "separation_edges_mpc_h",
)


def check_matched_caps(previous, actual, high):
    if any((actual[key] != previous[key] for key in _bgs_depth_robustness_MATCHED_KEYS)):
        raise ValueError("deeper cap changes more than numerical integration depth")
    if actual["n_loops"] != high:
        raise ValueError("deeper cap did not execute the requested depth")


def compare_matrices(reference, candidate):
    """Retain signed differences and generalized eigenvalues for a matched matrix pair."""
    from scipy.linalg import eigvalsh

    reference, candidate = np.asarray(reference), np.asarray(candidate)
    if (
        reference.shape != candidate.shape
        or reference.ndim != 2
        or reference.shape[0] != reference.shape[1]
    ):
        raise ValueError("covariance axes differ")
    for matrix in (reference, candidate):
        if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T):
            raise ValueError("covariance is non-finite or asymmetric")
        np.linalg.cholesky(matrix)
    return {
        "difference": candidate - reference,
        "diagonal_ratio": np.diag(candidate) / np.diag(reference),
        "generalized_eigenvalues": eigvalsh(candidate, reference),
    }


def plot_correlation(matrix, *, ax=None):
    from ..figures.style import axes

    ax = axes(ax)
    correlation = covariance_correlation(matrix)
    artist = ax.imshow(correlation, vmin=-1, vmax=1, cmap="RdBu_r", origin="lower")
    ax.set(xlabel="Vector index", ylabel="Vector index")
    return ax, {"correlation": correlation, "artist": artist}


CONFIG = Path(__file__).resolve().parents[1] / "config/analysis.yaml"
BINS = ("BGS1", "BGS2", "LRG1", "LRG2", "LRG3")
TIERS = ("native", "sigma_0.001", "sigma_0.003", "sigma_0.01", "sigma_0.03")
STATES = ("prereconstruction", "postreconstruction")
REVISION = "2.11-F3"


def require(value, message):
    if not value:
        raise ValueError(message)


class Inputs:
    def __init__(self):
        self.hashes = {}

    def read(self, path, expected=None):
        path = resolve_saved_path(path).resolve()
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        require(
            self.hashes.setdefault(str(path), digest) == digest
            and (expected is None or expected == digest),
            f"Changed input: {path}",
        )
        return data

    def json(self, path):
        return json.loads(self.read(path))

    def verify(self):
        for path, digest in list(self.hashes.items()):
            self.read(path, digest)


def noise_moments(volume, density, p0):
    """FKP radial moments; uniform density gives (1/n²V, 1/nV, 1/V)."""
    volume, density = np.asarray(volume, float), np.asarray(density, float)
    require(
        volume.shape == density.shape and volume.ndim == 1 and len(volume) > 0,
        "Radial volume/density axes differ",
    )
    require(
        np.isfinite(volume).all()
        and np.isfinite(density).all()
        and np.all(volume > 0)
        and np.all(density >= 0)
        and np.isfinite(p0)
        and p0 > 0,
        "Invalid radial density or volume",
    )
    weights = 1 / (1 + density * p0)
    normalization = np.sum(volume * density**2 * weights**2)
    require(normalization > 0, "Empty selection")
    return np.array(
        [np.sum(volume * density**m * weights**4) / normalization**2 for m in (2, 3, 4)]
    )


def forecast_sigma_perp(artifact, target_density):
    """Use the existing exact displacement-noise variance, without adding a baseline."""
    require(
        artifact["kind"] == "analytic_postreconstruction_sigma_perp"
        and artifact["formula"]["version"] == 2
        and artifact["p_shot"] == 1.0,
        "Unidentified reconstruction response",
    )
    n = float(artifact["attained_density_h3_mpc3"])
    rec = float(artifact["reconstruction_variance_mpc_h2"])
    shot = float(artifact["shot_noise_variance_mpc_h2"])
    require(
        np.isfinite([n, target_density, rec, shot]).all() and min(n, target_density, rec, shot) > 0,
        "Invalid reconstruction inputs",
    )
    np.testing.assert_allclose(
        np.sqrt(rec + shot), artifact["analytic_center_mpc_h"], rtol=1e-12, atol=1e-12
    )
    return float(np.sqrt(rec + shot * n / target_density))


def unreconstructed_damping(linear_power, drag_scale_mpc_h, growth_rate):
    """The transverse-damping formula in the limit S -> 0, with parallel = (1 + f) transverse.

    Without reconstruction the whole displacement field damps the peak and no displacement-noise
    term exists: Sigma_perp^2 = (2/3) int dk/(2 pi^2) P_lin(k, z_eff) [1 - j0(k r_d)], on the
    quadrature grid of the post-reconstruction term.
    """
    from pzbao.theory import _damping_wavenumber_grid, _one_minus_spherical_j0

    k = _damping_wavenumber_grid()
    power = np.asarray(linear_power(k), float)
    require(
        power.shape == k.shape
        and np.isfinite(power).all()
        and np.all(power >= 0)
        and np.isfinite([drag_scale_mpc_h, growth_rate]).all()
        and drag_scale_mpc_h > 0
        and growth_rate >= 0,
        "Invalid unreconstructed damping inputs",
    )
    integrand = power * _one_minus_spherical_j0(k, drag_scale_mpc_h)
    perp = float(np.sqrt((2 / 3) * np.trapz(integrand, k) / (2 * np.pi**2)))
    require(np.isfinite(perp) and perp > 0, "Invalid unreconstructed damping")
    return perp, float((1 + growth_rate) * perp)


def trapezoid_weights(x):
    x = np.asarray(x, float)
    require(
        x.ndim == 1 and len(x) > 1 and np.isfinite(x).all() and np.all(np.diff(x) > 0),
        "Invalid integration axis",
    )
    result = np.empty_like(x)
    result[0], result[-1] = (x[1] - x[0]) / 2, (x[-1] - x[-2]) / 2
    result[1:-1] = (x[2:] - x[:-2]) / 2
    return result


def gaussian_xi_covariance(
    k, mu, muweights, power, separations, shell_volumes, window, moments, multipoles=(0, 2, 4)
):
    """Full angular Gaussian signal covariance plus analytically integrated Poisson noise.

    The window projects native fine radial cells and physical multipoles into the
    fitted vector. This is a fixed-window approximation, not RascalC integration.
    """
    k, mu, muweights, power, s, shells, w = map(
        np.asarray, (k, mu, muweights, power, separations, shell_volumes, window)
    )
    a2, a3, a4 = np.asarray(moments, float)
    require(
        power.shape == (len(k), len(mu))
        and muweights.shape == mu.shape
        and s.shape == shells.shape
        and w.shape[1] == len(s) * len(multipoles),
        "Gaussian covariance axes differ",
    )
    require(
        all(np.isfinite(x).all() for x in (power, s, shells, w, moments))
        and np.all(power >= 0)
        and np.all(shells > 0)
        and min(a2, a3, a4) > 0,
        "Invalid Gaussian covariance inputs",
    )
    require(np.all((mu > 0) & (mu < 1)) and np.all(muweights > 0), "Invalid half-range rule")
    np.testing.assert_allclose(muweights.sum(), 1.0, atol=1e-12, rtol=0)
    signal = a4 * power**2 + 2 * a3 * power
    radial = [spherical_jn(ell, s[:, None] * k[None, :]) for ell in multipoles]
    angular = [eval_legendre(ell, mu) for ell in multipoles]
    measure = k**2 * trapezoid_weights(k) / np.pi**2
    blocks = []
    for i, ell in enumerate(multipoles):
        row = []
        for j, other in enumerate(multipoles):
            angular_signal = signal @ (muweights * angular[i] * angular[j])
            sign = (-1.0) ** ((ell + other) // 2)
            scale = sign * (2 * ell + 1) * (2 * other + 1)
            block = (radial[i] * (measure * angular_signal * scale)) @ radial[j].T
            if ell == other:
                block += np.diag(2 * (2 * ell + 1) * a2 / shells)
            row.append(block)
        blocks.append(row)
    covariance = w @ np.block(blocks) @ w.T
    covariance = (covariance + covariance.T) / 2
    np.linalg.cholesky(covariance)
    return covariance


def joint_information(jacobian, covariance, prior_precision, names):
    """Marginalize the complete parameter space before taking the AP determinant."""
    j, c, prior = map(lambda x: np.asarray(x, float), (jacobian, covariance, prior_precision))
    require(
        j.ndim == 2
        and c.shape == (j.shape[0],) * 2
        and prior.shape == (j.shape[1],) * 2
        and len(names) == j.shape[1]
        and len(set(names)) == len(names),
        "Fisher axes differ",
    )
    require(all(np.isfinite(x).all() for x in (j, c, prior)), "Nonfinite Fisher inputs")
    np.testing.assert_allclose(c, c.T, rtol=1e-12, atol=0)
    fisher = j.T @ cho_solve(cho_factor(c, lower=True), j) + prior
    scale = np.sqrt(np.diag(fisher))
    require(np.isfinite(scale).all() and np.all(scale > 0), "Unconstrained forecast coordinate")
    normalized = fisher / scale[:, None] / scale[None, :]
    inverse = cho_solve(cho_factor(normalized, lower=True), np.eye(len(names)))
    inverse /= scale[:, None] * scale[None, :]
    indices = [names.index(name) for name in ("qiso", "qap")]
    joint = inverse[np.ix_(indices, indices)]
    factor = np.linalg.cholesky(joint)
    return dict(
        fom=float(1 / np.prod(np.diag(factor))),
        covariance=joint.tolist(),
        parameter_names=list(names),
        condition_number=float(np.linalg.cond(normalized)),
    )


def ratio_terms(current, density, total):
    require(
        np.isfinite([current, density, total]).all() and min(current, density, total) > 0,
        "FoMs must be positive and finite",
    )
    rn, rt = density / current, total / current
    return dict(
        density_ratio=float(rn),
        total_ratio=float(rt),
        density_contribution=float(rn - 1),
        area_contribution=float(rt - rn),
    )


def paired_gains(rows):
    """Density changes reconstruction gain by R_density,post / R_density,pre."""
    result = []
    for name in BINS:
        for tier in TIERS:
            pair = {
                r["route"]["reconstruction_state"]: r
                for r in rows
                if r["route"]["measurement_bin"] == name and r["route"]["condition"] == tier
            }
            if len(pair) != 2 or any(r["status"] != "available" for r in pair.values()):
                continue
            pre, post = (pair[s] for s in STATES)
            gains = {
                arm: post["results"][arm]["fom"] / pre["results"][arm]["fom"]
                for arm in ("current", "target", "noise_only", "target_area")
            }
            ratio = post["density_ratio"] / pre["density_ratio"]
            np.testing.assert_allclose(gains["target"] / gains["current"], ratio, rtol=1e-12)
            result.append(
                dict(
                    measurement_bin=name,
                    condition=tier,
                    density_target_available=pre["density_target_available"],
                    reconstruction_gain=gains,
                    density_reconstruction_gain_ratio=ratio,
                    density_reconstruction_gain_percent=100 * (ratio - 1),
                )
            )
    return result


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configured_target_fsky(inputs=None):
    """Read the forecast setting without importing a frozen science checkout's defaults."""
    import yaml

    inputs = Inputs() if inputs is None else inputs
    schema_path = CONFIG.with_name("schema_validation.py")
    inputs.read(schema_path)
    schema = load_module("forecast_configuration_schema", schema_path)
    config = yaml.load(inputs.read(CONFIG), Loader=schema._UniqueKeyLoader)
    schema.validate_analysis_config(config)
    return config["reporting"]["forecast_target_fsky"]


def area_factor(cap_areas, target_fsky):
    full_sky = 4 * np.pi * (180 / np.pi) ** 2
    require(
        set(cap_areas) == {"NGC", "SGC"}
        and all(np.isfinite(v) and v > 0 for v in cap_areas.values())
        and 0 < sum(cap_areas.values()) <= full_sky
        and 0 < target_fsky <= 1,
        "Invalid forecast footprint or sky fraction",
    )
    return target_fsky * full_sky / sum(cap_areas.values())


def radial_cells(preparation, run, route, cosmology):
    """Normalize the frozen radial shape to the attained count in each bin/cap."""
    config = run["config"]
    spec = config["tracers"][route["tracer"]]
    shell = next(x for x in spec["measurement_bins"] if x["name"] == route["measurement_bin"])
    volumes, densities = [], []
    for cap in ("NGC", "SGC"):
        group = preparation["conditions"][route["condition"]][cap]
        edges = np.asarray(group["radial"]["z_edges"])
        counts = np.asarray(group["radial"]["mean_counts"])
        mask = (edges[:-1] >= shell["zmin"] - 1e-10) & (edges[1:] <= shell["zmax"] + 1e-10)
        local = np.r_[edges[:-1][mask], edges[1:][mask][-1]]
        np.testing.assert_allclose(local[[0, -1]], [shell["zmin"], shell["zmax"]], atol=1e-10)
        volume = np.diff(np.asarray(cosmology.comoving_radial_distance(local)) ** 3)
        volume *= spec["footprint"]["area_deg2"][cap] * (np.pi / 180) ** 2 / 3
        np.testing.assert_allclose(volume.sum(), group["volumes_mpc_h3"][shell["name"]], rtol=1e-9)
        count = counts[mask]
        require(
            np.isfinite(count).all() and np.all(count >= 0) and count.sum() > 0,
            "Invalid frozen radial shape",
        )
        count = count * group["counts"][shell["name"]] / count.sum()
        volumes.extend(volume)
        densities.extend(count / volume)
    return np.asarray(volumes), np.asarray(densities)


def parameter_point(likelihood, metadata, config, tracer):
    for param in list(likelihood.all_params.select(solved=True)):
        param.update(derived=False)
    parameters = list(likelihood.varied_params)
    names = [p.name for p in parameters]
    point = {p.name: float(p.value) for p in parameters}
    centers = metadata["damping_prior"]["centers_mpc_h"]
    point.update(
        qiso=1.0,
        qap=1.0,
        b1=config["tracers"][tracer]["reconstruction"]["fiducial_bias"],
        sigmaper=centers["sigma_perp"],
        sigmapar=centers["sigma_parallel"],
        sigmas=centers["sigma_streaming"],
    )
    require(set(point) == set(names), "Unexpected native forecast parameter namespace")
    priors, steps = [], []
    for p in parameters:
        require(p.prior.dist in ("norm", "uniform"), "Unsupported native prior curvature")
        priors.append(1 / p.prior.scale**2 if p.prior.dist == "norm" else 0.0)
        delta = p.delta
        steps.append(min(float(delta[1]), float(delta[2])) / 2)
    require(np.all(np.asarray(steps) > 0), "Missing native derivative steps")
    return names, point, np.asarray(steps), np.diag(priors)


def derivative_matrix(likelihood, observable, names, point, steps):
    columns = []
    for name, step in zip(names, steps):
        param = likelihood.all_params[name]
        lo, hi = param.prior.limits
        require(
            lo < point[name] - step and point[name] + step < hi,
            f"Forecast derivative touches support: {name}",
        )
        likelihood(**dict(point, **{name: point[name] + step}))
        plus = np.array(observable.flattheory, dtype=float)
        likelihood(**dict(point, **{name: point[name] - step}))
        minus = np.array(observable.flattheory, dtype=float)
        columns.append((plus - minus) / (2 * step))
    likelihood(**point)
    return np.column_stack(columns)


def native_power(theory, point):
    """Capture angular signal at the point already evaluated by the parent likelihood.

    Creating a separate child pipeline reinitializes the calculator and discards
    an instance-level projection hook. Replay only its native calculate method,
    with the existing dependency state and resolved input values instead.
    """
    power = theory.pt
    parameters = dict(power.runtime_info.input_values)
    for name, basename in power.runtime_info.input_names.items():
        if name in point:
            np.testing.assert_allclose(parameters[basename], point[name], rtol=0, atol=0)
    saved_poles = np.array(power.power, dtype=float, copy=True)
    capture = {}
    original = power.to_poles

    def record(pkmu):
        capture["pkmu"] = np.array(pkmu, dtype=float)
        return original(pkmu)

    power.to_poles = record
    try:
        power.calculate(**parameters)
    finally:
        power.to_poles = original
    require("pkmu" in capture, "Native angular power was not evaluated")
    np.testing.assert_allclose(power.power, saved_poles, rtol=1e-12, atol=1e-12)
    mu = np.asarray(power.mu).ravel()
    nodes, weights = np.polynomial.legendre.leggauss(2 * len(mu))
    np.testing.assert_allclose(mu, nodes[len(mu) :], atol=1e-12, rtol=0)
    weights = (weights[len(mu) :] + weights[len(mu) - 1 :: -1]) / 2
    return np.asarray(power.k), mu, weights, capture["pkmu"]


def _forecast_setup(run, route, *, target_fsky, n_realizations, unreconstructed_prereconstruction):
    """Everything a route's forecast evaluates: likelihood, window, densities, moments, points.

    Shared by forecast_route and forecast_classes so both evaluate one class identically.
    """
    from pzbao import catalog, covariance, likelihood as native_likelihood, selection

    config = run["config"]
    require(
        "density_run" not in config["selection"],
        "A matched-density run has no forecast target: its tier targets are the primary's",
    )
    provider = covariance.likelihood_covariance_run(run, route)
    saved = covariance.read_route_covariance(provider, route)
    validity = covariance.projected_structural_verdict(
        {key: saved["arrays"][key] for key in ("c2", "c3", "c4")},
        shot_noise_rescaling=saved["metadata"]["shot_noise"]["shot_noise_rescaling"],
    )
    require(validity["structural_test_passes"], "Invalid source covariance for forecast")
    theory, observable, likelihood, metadata, arrays, _ = native_likelihood._route_likelihood(
        run, dict(route, realization_id=None), method="mcmc"
    )
    require(
        metadata["ap_mode"] == "qisoqap" and config["fitting"]["broadband_model"] == "power3",
        "Expected joint power3 likelihood",
    )
    identity = {
        key: run["metadata"][key] for key in ("run_name", "code_commit", "analysis_config_sha256")
    }
    identity.update(route)
    nmock = len(arrays["realization_ids"])
    normalization = nmock if n_realizations is None else int(n_realizations)
    require(
        1 <= normalization <= nmock, "Forecast normalization must be 1 to the realization count"
    )
    np.testing.assert_array_equal(arrays["realization_ids"], np.arange(25))
    source = run.get("source_run", run)
    preparation = selection.read_preparation(source, route["tracer"])
    cosmology = catalog.build_mock_cosmology(config)
    volume, density = radial_cells(preparation, run, route, cosmology)
    attained = float(np.sum(volume * density) / volume.sum())
    np.testing.assert_allclose(attained, metadata["attained_density_h3_mpc3"], rtol=1e-12)
    tier = next(t for t in config["selection"]["tiers"] if t["label"] == route["condition"])
    target = (tier["target_nbar_h3_mpc3"] or {}).get(route["measurement_bin"])
    target_density = np.full_like(density, target) if target is not None else density.copy()
    p0 = config["tracers"][route["tracer"]]["fkp_p0_h3_mpc3"]
    moments = {
        "current": noise_moments(volume, density, p0),
        "target": noise_moments(volume, target_density, p0),
    }
    names, current_point, steps, prior = parameter_point(
        likelihood, metadata, config, route["tracer"]
    )
    if unreconstructed_prereconstruction and route["reconstruction_state"] == "prereconstruction":
        interpolator = cosmology.get_fourier().pk_interpolator(of="delta_m")
        perp, parallel = unreconstructed_damping(
            lambda k: interpolator(k, z=metadata["z_eff"]),
            float(cosmology.rs_drag),
            metadata["fitting_growth_rate"],
        )
        current_point.update(sigmaper=perp, sigmapar=parallel)
    target_point = dict(current_point)
    if target is not None and route["reconstruction_state"] == "postreconstruction":
        target_point["sigmaper"] = forecast_sigma_perp(
            metadata["analytic_transverse_damping"], target
        )
    native_edges = np.asarray(saved["window"]["sedges"])
    s = np.asarray(observable.wmatrix.sin)
    centers = 0.75 * np.diff(native_edges**4) / np.diff(native_edges**3)
    selection = np.array(
        [np.flatnonzero(np.isclose(centers, value, rtol=0, atol=1e-9)).item() for value in s]
    )
    shells = 4 * np.pi / 3 * np.diff(native_edges**3)[selection]
    window = np.asarray(observable.wmatrix.matrix_full)
    require(tuple(observable.wmatrix.ellsin) == (0, 2, 4), "Changed window multipoles")
    areas = config["tracers"][route["tracer"]]["footprint"]["area_deg2"]
    factor = area_factor(areas, target_fsky)
    return dict(
        validity=validity,
        theory=theory,
        observable=observable,
        likelihood=likelihood,
        metadata=metadata,
        identity=identity,
        normalization=normalization,
        attained=attained,
        target=target,
        volume=volume,
        target_density=target_density,
        p0=p0,
        moments=moments,
        names=names,
        current_point=current_point,
        target_point=target_point,
        steps=steps,
        prior=prior,
        s=s,
        shells=shells,
        window=window,
        areas=areas,
        factor=factor,
    )


def forecast_route(
    run,
    route,
    *,
    target_fsky,
    check_numerics=False,
    index=None,
    profile=None,
    n_realizations=None,
    unreconstructed_prereconstruction=False,
):
    """Calculate the retained conditional forecast from a loaded native run and explicit route.

    This opt-in diagnostic keeps the frozen window, priors and mean normalization. By default the
    data vector is the mean of the source's realizations (C/25); ``n_realizations=1`` forecasts
    one survey, as a single-realization precision comparison needs. The prior curvature is the
    same in both. It writes no products and does not replace the run covariance or measured results.

    The model is evaluated at the damping-prior centres. ``unreconstructed_prereconstruction``
    instead evaluates a pre-reconstruction route at the unreconstructed transverse and parallel
    damping (decision of 2026-11-21); priors and post-reconstruction routes are unaffected.
    """
    setup = _forecast_setup(
        run,
        route,
        target_fsky=target_fsky,
        n_realizations=n_realizations,
        unreconstructed_prereconstruction=unreconstructed_prereconstruction,
    )
    if profile is None:
        profile = dict(parameters=[], unavailable_reason="No identified profile supplied.")
    validity, theory, observable, likelihood, metadata = (
        setup[key] for key in ("validity", "theory", "observable", "likelihood", "metadata")
    )
    identity, normalization, attained, target, moments = (
        setup[key] for key in ("identity", "normalization", "attained", "target", "moments")
    )
    names, current_point, target_point, steps, prior = (
        setup[key] for key in ("names", "current_point", "target_point", "steps", "prior")
    )
    s, shells, window, areas, factor = (
        setup[key] for key in ("s", "shells", "window", "areas", "factor")
    )
    results, debug = {}, {}
    for label, point in (("current", current_point), ("target", target_point)):
        jacobian = derivative_matrix(likelihood, observable, names, point, steps)
        k, mu, muweights, pkmu = native_power(theory, point)
        matrix = (
            gaussian_xi_covariance(k, mu, muweights, pkmu, s, shells, window, moments[label])
            / normalization
        )
        results[label] = joint_information(jacobian, matrix, prior, names)
        if label == "target":
            results["target_area"] = joint_information(jacobian, matrix / factor, prior, names)
        else:
            noise_only = (
                gaussian_xi_covariance(k, mu, muweights, pkmu, s, shells, window, moments["target"])
                / normalization
            )
            results["noise_only"] = joint_information(jacobian, noise_only, prior, names)
        if check_numerics:
            fine = derivative_matrix(likelihood, observable, names, point, steps / 2)
            finer = joint_information(fine, matrix, prior, names)
            keep = np.unique(np.r_[np.arange(0, len(k), 2), len(k) - 1])
            coarse = (
                gaussian_xi_covariance(
                    k[keep], mu, muweights, pkmu[keep], s, shells, window, moments[label]
                )
                / normalization
            )
            coarse_fom = joint_information(jacobian, coarse, prior, names)["fom"]
            debug[label] = dict(
                derivative_half_step_fom=finer["fom"],
                derivative_fractional_change=finer["fom"] / results[label]["fom"] - 1,
                integration_coarse_fom=coarse_fom,
                integration_fractional_change=coarse_fom / results[label]["fom"] - 1,
            )
    if target is None:
        np.testing.assert_allclose(results["target"]["fom"], results["current"]["fom"], rtol=1e-10)
    return dict(
        index=index,
        route=route,
        status="available",
        identity=identity,
        forecast_kind="conditional Gaussian Fisher; fixed RR window and z_eff",
        results=results,
        numerics=debug,
        n_mocks_normalization=normalization,
        attained_nbar=attained,
        target_nbar=target,
        density_target_available=target is not None,
        area_factor=factor,
        target_fsky=target_fsky,
        cap_area_deg2=areas,
        current_sigma_perp=current_point["sigmaper"],
        target_sigma_perp=target_point["sigmaper"],
        current_sigma_parallel=current_point.get("sigmapar"),
        target_sigma_parallel=target_point.get("sigmapar"),
        density_noise_only_ratio=results["noise_only"]["fom"] / results["current"]["fom"],
        **ratio_terms(
            results["current"]["fom"], results["target"]["fom"], results["target_area"]["fom"]
        ),
        source_profile=profile,
        source_covariance_validity=validity,
        baseline_priors={p.name: p.prior.__getstate__() for p in likelihood.varied_params},
        scientific_acceptance=False,
    )


# Combined SPHEREx forecast of disjoint redshift-precision classes in one volume
# (combined-constraint revision, 2026-11-30). SPHEREx assigns every galaxy to one quality sample;
# samples 1, 2 and 3 supply the tier targets 0.003, 0.01 and 0.03 (the source mapping recorded
# with the tier targets in pzbao/config/analysis.yaml), while tier 0.001 is a constructed
# quarter-density proxy and no SPHEREx sample. The classes share the volume, hence cosmic
# variance, and no galaxies, hence no shot noise.

#: The tiers that stand for SPHEREx quality samples 1, 2 and 3.
SPHEREX_SAMPLE_TIERS = ("sigma_0.003", "sigma_0.01", "sigma_0.03")
#: The dilations every class shares; every other forecast parameter belongs to one class.
SHARED_DILATIONS = ("qiso", "qap")


def cross_signal_moment(volume, density_a, density_b, p0):
    """The signal moment of two samples in one volume, a4_AB = sum V nA^2 wA^2 nB^2 wB^2 / (N_A N_B).

    With N_X = sum V nX^2 wX^2 and the FKP weights of noise_moments. For one sample it is that
    sample's a4; for uniform densities it is 1/V.
    """
    volume, a, b = (np.asarray(x, float) for x in (volume, density_a, density_b))
    require(
        volume.shape == a.shape == b.shape and volume.ndim == 1 and len(volume) > 0,
        "Radial volume/density axes differ",
    )
    require(
        np.isfinite(volume).all()
        and np.all(volume > 0)
        and all(np.isfinite(x).all() and np.all(x >= 0) for x in (a, b))
        and np.isfinite(p0)
        and p0 > 0,
        "Invalid radial density or volume",
    )
    wa, wb = 1 / (1 + a * p0), 1 / (1 + b * p0)
    na, nb = np.sum(volume * a**2 * wa**2), np.sum(volume * b**2 * wb**2)
    require(na > 0 and nb > 0, "Empty selection")
    return float(np.sum(volume * a**2 * wa**2 * b**2 * wb**2) / (na * nb))


def gaussian_xi_cross_covariance(
    k,
    mu,
    muweights,
    cross_power,
    separations,
    window_a,
    window_b,
    moment,
    multipoles=(0, 2, 4),
):
    """Gaussian covariance between the multipoles of two disjoint samples in one volume.

    Only the signal term a4_AB P_AB^2 survives: disjoint samples share no galaxies, so no
    shot-noise term couples them. The angular and radial integration is that of
    gaussian_xi_covariance, and each side carries its own window: W_A Sigma_AB W_B^T.
    """
    k, mu, muweights, power, s, wa, wb = map(
        np.asarray, (k, mu, muweights, cross_power, separations, window_a, window_b)
    )
    require(
        power.shape == (len(k), len(mu))
        and muweights.shape == mu.shape
        and wa.shape[1] == wb.shape[1] == len(s) * len(multipoles),
        "Gaussian cross covariance axes differ",
    )
    require(
        all(np.isfinite(x).all() for x in (power, s, wa, wb))
        and np.isfinite(moment)
        and moment > 0
        and np.all(power >= 0),
        "Invalid Gaussian cross covariance inputs",
    )
    require(np.all((mu > 0) & (mu < 1)) and np.all(muweights > 0), "Invalid half-range rule")
    np.testing.assert_allclose(muweights.sum(), 1.0, atol=1e-12, rtol=0)
    signal = moment * power**2
    radial = [spherical_jn(ell, s[:, None] * k[None, :]) for ell in multipoles]
    angular = [eval_legendre(ell, mu) for ell in multipoles]
    measure = k**2 * trapezoid_weights(k) / np.pi**2
    blocks = []
    for i, ell in enumerate(multipoles):
        row = []
        for j, other in enumerate(multipoles):
            angular_signal = signal @ (muweights * angular[i] * angular[j])
            scale = (-1.0) ** ((ell + other) // 2) * (2 * ell + 1) * (2 * other + 1)
            row.append((radial[i] * (measure * angular_signal * scale)) @ radial[j].T)
        blocks.append(row)
    return wa @ np.block(blocks) @ wb.T


def class_power(setup, point, *, sigmaper, sigmapar, pairwise_sigma):
    """A class's angular power at ``point`` with its damping and photo-z kernel replaced.

    Replays the model's own calculate, as native_power does, with the transverse and parallel
    damping and the pairwise photo-z scale substituted, then restores the model.
    """
    likelihood, power = setup["likelihood"], setup["theory"].pt
    likelihood(**point)
    parameters = dict(power.runtime_info.input_values)
    names = dict(power.runtime_info.input_names)
    parameters[names["sigmaper"]], parameters[names["sigmapar"]] = float(sigmaper), float(sigmapar)
    saved_poles = np.array(power.power, dtype=float, copy=True)
    original_scale, original_poles = power.photoz_pairwise_sigma_mpc_h, power.to_poles
    capture = {}

    def record(pkmu):
        capture["pkmu"] = np.array(pkmu, dtype=float)
        return original_poles(pkmu)

    power.to_poles, power.photoz_pairwise_sigma_mpc_h = record, float(pairwise_sigma)
    try:
        power.calculate(**parameters)
    finally:
        power.to_poles, power.photoz_pairwise_sigma_mpc_h = original_poles, original_scale
        power.power = saved_poles
    require("pkmu" in capture, "Native angular power was not evaluated")
    return capture["pkmu"]


def pair_power(a, b):
    """The cross power of two disjoint classes at the paper's damping model.

    A pair's BAO damping is the variance of its relative displacement: the residual displacement
    is common to the classes and their displacement noise and photo-z errors are independent, so
    a cross pair takes the mean of the two classes' squared damping scales, component by
    component, and the photo-z kernel sqrt(K_A K_B), the model kernel at the mean squared pairwise
    scale. Both templates are evaluated there and their geometric mean taken, which symmetrizes
    the small difference of effective redshift.
    """
    np.testing.assert_array_equal(a["k"], b["k"])
    np.testing.assert_array_equal(a["mu"], b["mu"])
    for x in (a, b):  # the replay reproduces the class's own power at its own parameters
        own = class_power(
            x["setup"],
            x["point"],
            sigmaper=x["point"]["sigmaper"],
            sigmapar=x["point"]["sigmapar"],
            pairwise_sigma=x["pairwise_sigma"],
        )
        np.testing.assert_allclose(own, x["pkmu"], rtol=1e-12, atol=0)
    pair = dict(
        sigmaper=np.sqrt((a["point"]["sigmaper"] ** 2 + b["point"]["sigmaper"] ** 2) / 2),
        sigmapar=np.sqrt((a["point"]["sigmapar"] ** 2 + b["point"]["sigmapar"] ** 2) / 2),
        pairwise_sigma=np.sqrt((a["pairwise_sigma"] ** 2 + b["pairwise_sigma"] ** 2) / 2),
    )
    pa = class_power(a["setup"], a["point"], **pair)
    pb = class_power(b["setup"], b["point"], **pair)
    require(np.all(pa * pb >= 0), "Negative cross power")
    return np.sqrt(pa * pb)


def stacked_class_information(classes, cross):
    """Fisher information of the classes' stacked multipoles with shared dilations.

    ``classes`` hold each class's jacobian, covariance, prior and parameter names; ``cross`` maps
    a pair of class indices (i < j) to the covariance between their multipoles. The dilations are
    shared and carry no prior curvature; every other parameter, with its prior, is per class.
    """
    names = list(SHARED_DILATIONS)
    for index, item in enumerate(classes):
        require(set(SHARED_DILATIONS) <= set(item["names"]), "A class lacks the shared dilations")
        names += [f"{name}@{index}" for name in item["names"] if name not in SHARED_DILATIONS]
    rows, prior = [], np.zeros(len(names))
    for index, item in enumerate(classes):
        block = np.zeros((item["jacobian"].shape[0], len(names)))
        for column, name in enumerate(item["names"]):
            shared = name in SHARED_DILATIONS
            target = names.index(name if shared else f"{name}@{index}")
            block[:, target] = item["jacobian"][:, column]
            curvature = float(np.asarray(item["prior"])[column, column])
            require(not shared or curvature == 0, "A shared dilation carries prior curvature")
            prior[target] += curvature
        rows.append(block)
    count = len(classes)
    matrix = np.block(
        [
            [
                (
                    classes[i]["covariance"]
                    if i == j
                    else cross[(i, j)] if i < j else np.asarray(cross[(j, i)]).T
                )
                for j in range(count)
            ]
            for i in range(count)
        ]
    )
    return joint_information(np.vstack(rows), (matrix + matrix.T) / 2, np.diag(prior), names)


def forecast_classes(run, routes, *, target_fsky, n_realizations=1):
    """Joint forecast of disjoint classes in one bin and state at their targets over SPHEREx.

    Every class is evaluated as forecast_route evaluates its target over the SPHEREx area (one
    survey by default; pre-reconstruction at the unreconstructed damping). The joint result
    stacks the classes' auto-correlation multipoles (no cross-correlations, so it is
    conservative) with the cross-class signal covariance of pair_power. The independent result
    drops the cross blocks (classes with independent errors; it bounds the figure of merit in the
    current bins but not every width). The correlated result sets P_AB^2 = P_A P_B, which differs
    from the joint result only at second order in the classes' wiggle-damping difference because
    they share the photo-z kernel form and the fiducial bias. Writes nothing.
    """
    require(len(routes) >= 1, "No class to combine")
    keys = ("tracer", "measurement_bin", "reconstruction_state")
    require(
        all({k: r[k] for k in keys} == {k: routes[0][k] for k in keys} for r in routes)
        and len({r["condition"] for r in routes}) == len(routes),
        "Classes must be distinct conditions of one bin and state",
    )
    classes = []
    for route in routes:
        setup = _forecast_setup(
            run,
            route,
            target_fsky=target_fsky,
            n_realizations=n_realizations,
            unreconstructed_prereconstruction=True,
        )
        require(setup["target"] is not None, "A combined class needs a density target")
        point = setup["target_point"]
        jacobian = derivative_matrix(
            setup["likelihood"], setup["observable"], setup["names"], point, setup["steps"]
        )
        k, mu, muweights, pkmu = native_power(setup["theory"], point)
        scale = setup["normalization"] * setup["factor"]
        covariance = (
            gaussian_xi_covariance(
                k,
                mu,
                muweights,
                pkmu,
                setup["s"],
                setup["shells"],
                setup["window"],
                setup["moments"]["target"],
            )
            / scale
        )
        classes.append(
            dict(
                route=route,
                setup=setup,
                point=point,
                names=setup["names"],
                prior=setup["prior"],
                jacobian=jacobian,
                covariance=covariance,
                k=k,
                mu=mu,
                muweights=muweights,
                pkmu=pkmu,
                scale=scale,
                pairwise_sigma=float(setup["theory"].pt.photoz_pairwise_sigma_mpc_h),
                single=joint_information(jacobian, covariance, setup["prior"], setup["names"]),
            )
        )
    require(
        len({item["scale"] for item in classes}) == 1, "Classes must share area and normalization"
    )
    pairs = [(i, j) for i in range(len(classes)) for j in range(i + 1, len(classes))]
    moments = {}
    for i, j in pairs:
        a, b = classes[i]["setup"], classes[j]["setup"]
        np.testing.assert_allclose(a["volume"], b["volume"], rtol=1e-12)
        np.testing.assert_array_equal(a["s"], b["s"])
        moments[i, j] = cross_signal_moment(
            a["volume"], a["target_density"], b["target_density"], a["p0"]
        )

    def blocks(model):
        result = {}
        for i, j in pairs:
            a, b = classes[i], classes[j]
            if model == "independent":
                result[i, j] = np.zeros((a["covariance"].shape[0], b["covariance"].shape[0]))
                continue
            power = pair_power(a, b) if model == "joint" else np.sqrt(a["pkmu"] * b["pkmu"])
            result[i, j] = (
                gaussian_xi_cross_covariance(
                    a["k"],
                    a["mu"],
                    a["muweights"],
                    power,
                    a["setup"]["s"],
                    a["setup"]["window"],
                    b["setup"]["window"],
                    moments[i, j],
                )
                / a["scale"]
            )
        return result

    results = {model: stacked_class_information(classes, blocks(model)) for model in MODELS}
    # Independent classes: the joint dilation information is the sum of the classes' own.
    np.testing.assert_allclose(
        np.linalg.inv(results["independent"]["covariance"]),
        sum(np.linalg.inv(item["single"]["covariance"]) for item in classes),
        rtol=1e-6,
    )
    best = max(classes, key=lambda item: item["single"]["fom"])
    return dict(
        route={k: routes[0][k] for k in keys},
        classes=[item["route"]["condition"] for item in classes],
        single={item["route"]["condition"]: item["single"] for item in classes},
        best_class=best["route"]["condition"],
        cross_signal_moments={
            f"{classes[i]['route']['condition']}x{classes[j]['route']['condition']}": value
            for (i, j), value in moments.items()
        },
        damping={
            item["route"]["condition"]: dict(
                sigma_perp=item["point"]["sigmaper"],
                sigma_parallel=item["point"]["sigmapar"],
                pairwise_photoz=item["pairwise_sigma"],
            )
            for item in classes
        },
        results=results,
        # Figure-of-merit checks only: a single width can be tighter than its independent value.
        joint_at_least_best=bool(results["joint"]["fom"] >= best["single"]["fom"] * (1 - 1e-9)),
        joint_at_most_independent=bool(
            results["joint"]["fom"] <= results["independent"]["fom"] * (1 + 1e-9)
        ),
        n_realizations_normalization=classes[0]["setup"]["normalization"],
        forecast_kind="multi-class Gaussian Fisher; shared dilations; fixed RR windows and z_eff",
        scientific_acceptance=False,
    )


#: The cross-covariance models forecast_classes evaluates: the damping model of pair_power, no
#: cross blocks (independent surveys), and fully correlated signal.
MODELS = ("joint", "independent", "correlated")
