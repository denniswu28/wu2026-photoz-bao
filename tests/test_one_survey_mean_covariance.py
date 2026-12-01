"""The one-survey refit of revision 2.23: the mean data vector with one survey's covariance."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from pzbao.config import (
    MEAN_ONE_SURVEY,
    MEAN_OVER_REALIZATIONS,
    UNIFIED_ONE_SURVEY,
    UNIFIED_PRIOR,
    derive_inference_config,
    load_analysis_config,
    validate_analysis_config,
    validate_inference_config,
)
from pzbao.run import stage_units

#: Footprint areas of the two caps and the reference area, as the configuration records them.
FOOTPRINT_DEG2 = {
    "LRG": 4530.177644444443 + 2552.158311111111,
    "BGS_BRIGHT-21.5": 5320.195111111109 + 2184.6091777777774,
}
REFERENCE_DEG2 = 30000.0


def test_the_definition_changes_only_the_prior_and_the_mean_covariance():
    config = load_analysis_config()
    derived = derive_inference_config(config, UNIFIED_ONE_SURVEY)
    validate_analysis_config(derived)
    validate_inference_config(config, derived, UNIFIED_ONE_SURVEY)
    assert config["fitting"]["covariance"]["mean_vector_scaling"] == MEAN_OVER_REALIZATIONS
    assert derived["fitting"]["covariance"]["mean_vector_scaling"] == MEAN_ONE_SURVEY
    # Apart from that scaling it is the unified prior refit.
    restored = deepcopy(derived)
    restored["fitting"]["covariance"]["mean_vector_scaling"] = MEAN_OVER_REALIZATIONS
    assert restored == derive_inference_config(config, UNIFIED_PRIOR)
    # The snapshot may not be read under the other definition, nor changed further.
    with pytest.raises(ValueError):
        validate_inference_config(config, derived, UNIFIED_PRIOR)
    altered = deepcopy(derived)
    altered["fitting"]["covariance"]["realization_scaling"] = "other"
    with pytest.raises(ValueError):
        validate_inference_config(config, altered, UNIFIED_ONE_SURVEY)
    # It derives from a primary measurement definition, like the unified prior refit.
    with pytest.raises(ValueError, match="primary measurement definition"):
        derive_inference_config(derived, UNIFIED_ONE_SURVEY)


def test_the_schema_admits_the_scaling_only_with_a_reference_area():
    config = derive_inference_config(load_analysis_config(), UNIFIED_ONE_SURVEY)
    unknown = deepcopy(config)
    unknown["fitting"]["covariance"]["mean_vector_scaling"] = "route_covariance"
    with pytest.raises(ValueError, match="mean_vector_scaling"):
        validate_analysis_config(unknown)
    without = deepcopy(config)
    del without["selection"]["veff_matched_density"]
    with pytest.raises(ValueError):
        validate_analysis_config(without)


def test_the_refit_keeps_every_route_and_realization_of_its_source():
    config = load_analysis_config()
    workload = next(iter(config["analysis"]["workloads"]))
    for stage in ("fit", "sample"):
        units = stage_units(stage, config, workload, inference_definition=UNIFIED_ONE_SURVEY)
        assert units == stage_units(stage, config, workload, inference_definition=UNIFIED_PRIOR)
        assert units
    with pytest.raises(ValueError, match="reuses measured vectors and covariances"):
        stage_units("cluster", config, workload, inference_definition=UNIFIED_ONE_SURVEY)


@pytest.fixture
def route_fixture(monkeypatch):
    """A route whose covariance arrays are known; returns (arrays, matrices given to the fit)."""
    import pzbao.covariance as covariance
    import pzbao.likelihood as likelihood
    import pzbao.selection as selection
    import pzbao.theory as theory

    rng = np.random.default_rng(20261122)
    root = rng.normal(size=(4, 4))
    matrix = root @ root.T + 4.0 * np.eye(4)
    arrays = {
        "vectors": rng.normal(size=(25, 4)),
        "separations": np.ones((25, 4)),
        "covariance": matrix,
        "mean_covariance": matrix / 25,
        "realization_ids": np.arange(25),
        "fit_edges": np.arange(5.0),
        "multipoles": np.array([0, 2]),
    }
    bins = {"LRG2": 0.7, "BGS2": 0.3}
    preparation = {
        "effective_redshifts": {
            "sigma_0.003": {
                **{name: {"z_eff": z} for name, z in bins.items()},
                "parent": {"z_eff": 0.7},
            }
        },
        "conditions": {
            "sigma_0.003": {
                cap: {
                    "counts": {name: 1000 for name in bins},
                    "volumes_mpc_h3": {name: 1e7 for name in bins},
                }
                for cap in ("NGC", "SGC")
            }
        },
    }
    captured = []

    def build(data, matrix, **kwargs):
        captured.append((np.array(data), np.array(matrix)))
        return None, SimpleNamespace(power_broadband_repair={}), None, {}

    monkeypatch.setattr(covariance, "likelihood_covariance_run", lambda run, route: run)
    monkeypatch.setattr(
        covariance,
        "read_route_covariance",
        lambda run, route: {
            "arrays": arrays,
            "window": {},
            "metadata": {"mean_covariance_interpretation": "fixture"},
        },
    )
    monkeypatch.setattr(selection, "read_preparation", lambda run, tracer: preparation)
    monkeypatch.setattr(theory, "transfer_damping_context", lambda *a, **k: None)
    fourier = SimpleNamespace(pk_interpolator=lambda of: (lambda k, z: 1.0))
    monkeypatch.setattr(
        likelihood,
        "build_mock_cosmology",
        lambda config: SimpleNamespace(
            efunc=lambda z: 1.4,
            growth_rate=lambda z: 0.8,
            get_fourier=lambda: fourier,
            rs_drag=100.0,
        ),
    )
    monkeypatch.setattr(likelihood, "analytic_postreconstruction_sigma_perp", lambda **k: {})
    monkeypatch.setattr(likelihood, "build_likelihood", build)
    return arrays, captured


def fit_inputs(config, tracer, measurement_bin, realization):
    import pzbao.likelihood as likelihood

    identity = {"run_name": "fixture", "code_commit": "d" * 40, "analysis_config_sha256": "e"}
    unit = {
        "tracer": tracer,
        "measurement_bin": measurement_bin,
        "condition": "sigma_0.003",
        "reconstruction_state": "prereconstruction",
        "realization_id": realization,
    }
    run = {"config": config, "metadata": identity}
    return likelihood._route_likelihood(run, unit, method="profiling")[3]


@pytest.mark.parametrize("tracer, measurement_bin", [("LRG", "LRG2"), ("BGS_BRIGHT-21.5", "BGS2")])
def test_the_mean_vector_takes_the_covariance_of_one_reference_area_survey(
    route_fixture, tracer, measurement_bin
):
    arrays, captured = route_fixture
    source = load_analysis_config()
    factor = FOOTPRINT_DEG2[tracer] / REFERENCE_DEG2
    assert 0.23 < factor < 0.26

    one_survey = derive_inference_config(source, UNIFIED_ONE_SURVEY)
    metadata = fit_inputs(one_survey, tracer, measurement_bin, None)
    data, matrix = captured[-1]
    np.testing.assert_allclose(data, arrays["vectors"].mean(axis=0), rtol=0, atol=0)
    np.testing.assert_allclose(matrix, arrays["covariance"] * factor, rtol=1e-15)
    assert metadata["mean_covariance_scaling"] == {
        "scaling": MEAN_ONE_SURVEY,
        "factor": pytest.approx(factor, rel=1e-15),
        "footprint_area_deg2": pytest.approx(FOOTPRINT_DEG2[tracer], rel=1e-15),
        "reference_area_deg2": REFERENCE_DEG2,
    }

    # A single realization keeps the route covariance under either definition.
    metadata = fit_inputs(one_survey, tracer, measurement_bin, 3)
    data, matrix = captured[-1]
    np.testing.assert_array_equal(data, arrays["vectors"][3])
    np.testing.assert_array_equal(matrix, arrays["covariance"])
    assert "mean_covariance_scaling" not in metadata

    # The unified prior refit keeps the covariance over the realization count.
    metadata = fit_inputs(
        derive_inference_config(source, UNIFIED_PRIOR), tracer, measurement_bin, None
    )
    np.testing.assert_array_equal(captured[-1][1], arrays["mean_covariance"])
    assert metadata["mean_covariance_scaling"] == {"scaling": MEAN_OVER_REALIZATIONS}


def test_a_reference_area_beyond_all_realizations_is_refused(route_fixture):
    config = derive_inference_config(load_analysis_config(), UNIFIED_ONE_SURVEY)
    config["selection"]["veff_matched_density"]["reference_area_deg2"] = (
        25 * FOOTPRINT_DEG2["LRG"] + 1.0
    )
    with pytest.raises(ValueError, match="all realizations together"):
        fit_inputs(config, "LRG", "LRG2", None)
