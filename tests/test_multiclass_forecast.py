"""Combined SPHEREx forecast of disjoint redshift-precision classes (mock-free identities)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from pzbao.diagnostics import covariance as forecast

ROOT = Path(__file__).resolve().parents[1]


def _grid(points=24):
    k = np.linspace(0.005, 0.35, 220)
    nodes, weights = np.polynomial.legendre.leggauss(2 * points)
    mu = nodes[points:]
    muweights = (weights[points:] + weights[points - 1 :: -1]) / 2
    muweights = muweights / muweights.sum()
    wiggle = 1 + 0.08 * np.sin(k * 147.0) * np.exp(-((k * 8.0) ** 2) / 2)
    power = 2.0e4 / (1 + (k / 0.06) ** 2)[:, None] * wiggle[:, None] * (1 + 0.6 * mu**2) ** 2
    power = power * np.exp(-((k[:, None] * mu[None, :] * 10.0) ** 2))
    s = np.arange(50.0, 150.0, 4.0) + 2.0
    shells = 4 * np.pi / 3 * ((s + 2) ** 3 - (s - 2) ** 3)
    # The fitted vector keeps the monopole and quadrupole of the three native multipoles.
    window = np.zeros((2 * len(s), 3 * len(s)))
    window[: len(s), : len(s)] = np.eye(len(s))
    window[len(s) :, len(s) : 2 * len(s)] = np.eye(len(s))
    return k, mu, muweights, power, s, shells, window


def test_cross_signal_moment_reduces_to_the_auto_moment_and_to_one_over_the_volume():
    volume = np.array([1.0e8, 2.0e8, 1.5e8])
    density = np.array([3.0e-4, 2.0e-4, 1.0e-4])
    p0 = 1.0e4
    a4 = forecast.noise_moments(volume, density, p0)[2]
    np.testing.assert_allclose(forecast.cross_signal_moment(volume, density, density, p0), a4)
    other = np.array([1.0e-3, 5.0e-4, 8.0e-4])
    np.testing.assert_allclose(
        forecast.cross_signal_moment(volume, density, other, p0),
        forecast.cross_signal_moment(volume, other, density, p0),
    )
    uniform_a, uniform_b = np.full(3, 2.0e-4), np.full(3, 7.0e-4)
    np.testing.assert_allclose(
        forecast.cross_signal_moment(volume, uniform_a, uniform_b, p0), 1 / volume.sum()
    )


def test_two_disjoint_halves_average_to_one_sample_with_twice_its_noise_moment():
    """The exact Gaussian split identity that ties the cross block to the auto covariance.

    Two disjoint halves at n/2 with identical signal: the average of their autos and cross is the
    full sample's covariance with the pure-noise moment doubled, because the two autos omit the
    noise-free cross pairs between the halves.
    """
    k, mu, muweights, power, s, shells, window = _grid()
    volume, p0 = np.full(5, 2.0e8), 1.0e4
    full = np.full(5, 4.0e-4)
    half = full / 2
    auto_half = forecast.gaussian_xi_covariance(
        k, mu, muweights, power, s, shells, window, forecast.noise_moments(volume, half, p0)
    )
    cross = forecast.gaussian_xi_cross_covariance(
        k,
        mu,
        muweights,
        power,
        s,
        window,
        window,
        forecast.cross_signal_moment(volume, half, half, p0),
    )
    doubled = forecast.noise_moments(volume, full, p0) * np.array([2.0, 1.0, 1.0])
    expected = forecast.gaussian_xi_covariance(k, mu, muweights, power, s, shells, window, doubled)
    np.testing.assert_allclose((auto_half + cross) / 2, expected, rtol=1e-10, atol=0)


def _class(rng, data=12, nuisance=3, prior=0.5):
    names = ["qiso", "qap"] + [f"b{i}" for i in range(nuisance)]
    jacobian = rng.standard_normal((data, len(names)))
    curvature = np.diag([0.0, 0.0] + [prior] * nuisance)
    return dict(names=names, jacobian=jacobian, prior=curvature)


def _spd(rng, size):
    factor = rng.standard_normal((size, size))
    return factor @ factor.T + size * np.eye(size)


def test_stacked_information_of_one_class_and_of_independent_classes():
    rng = np.random.default_rng(3)
    classes = [_class(rng) for _ in range(3)]
    for item in classes:
        item["covariance"] = _spd(rng, item["jacobian"].shape[0])
    alone = forecast.stacked_class_information(classes[:1], {})
    own = forecast.joint_information(
        classes[0]["jacobian"], classes[0]["covariance"], classes[0]["prior"], classes[0]["names"]
    )
    np.testing.assert_allclose(alone["covariance"], own["covariance"], rtol=1e-10)
    zeros = {(i, j): np.zeros((12, 12)) for i in range(3) for j in range(i + 1, 3)}
    independent = forecast.stacked_class_information(classes, zeros)
    summed = sum(
        np.linalg.inv(
            forecast.joint_information(c["jacobian"], c["covariance"], c["prior"], c["names"])[
                "covariance"
            ]
        )
        for c in classes
    )
    np.testing.assert_allclose(np.linalg.inv(independent["covariance"]), summed, rtol=1e-8)


def test_a_correlated_second_class_never_loses_dilation_information():
    rng = np.random.default_rng(8)
    first, second = _class(rng), _class(rng)
    full = _spd(rng, 24)
    first["covariance"], second["covariance"] = full[:12, :12], full[12:, 12:]
    joint = forecast.stacked_class_information([first, second], {(0, 1): full[:12, 12:]})
    alone = forecast.joint_information(
        first["jacobian"], first["covariance"], first["prior"], first["names"]
    )
    difference = np.linalg.inv(joint["covariance"]) - np.linalg.inv(alone["covariance"])
    assert np.linalg.eigvalsh(difference).min() > -1e-9
    assert joint["fom"] >= alone["fom"]


def test_shared_dilations_may_not_carry_a_prior():
    rng = np.random.default_rng(1)
    item = _class(rng)
    item["covariance"] = _spd(rng, 12)
    item["prior"] = np.diag([1.0, 0.0, 0.5, 0.5, 0.5])
    with pytest.raises(ValueError, match="shared dilation carries prior curvature"):
        forecast.stacked_class_information([item], {})


def test_the_spherex_sample_tiers_are_configured_targets_and_exclude_the_proxy():
    config = yaml.safe_load((ROOT / "pzbao/config/analysis.yaml").read_text())
    tiers = {tier["label"]: tier for tier in config["selection"]["tiers"]}
    bins = {
        shell["name"]
        for tracer in config["tracers"].values()
        for shell in tracer["measurement_bins"]
    }
    for label in forecast.SPHEREX_SAMPLE_TIERS:
        assert set(tiers[label]["target_nbar_h3_mpc3"]) == bins
    # Tier 0.001 is the constructed quarter-density proxy of tier 0.003, not a SPHEREx sample.
    assert "sigma_0.001" not in forecast.SPHEREX_SAMPLE_TIERS
    for name in bins:
        np.testing.assert_allclose(
            tiers["sigma_0.001"]["target_nbar_h3_mpc3"][name],
            tiers["sigma_0.003"]["target_nbar_h3_mpc3"][name] / 4,
            rtol=1e-12,
        )
