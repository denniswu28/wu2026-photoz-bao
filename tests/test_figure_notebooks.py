"""Notebook behavior and coordinate-level contracts, independent of campaign launchers."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pzbao.figures import data
from tests.notebook_helpers import ROOT, assert_saved_rows_match, notebook_namespace


@pytest.mark.parametrize("name", ["baseline", "comparisons", "forecasts"])
def test_blank_notebooks_do_not_run_science_or_write(name, monkeypatch, tmp_path):
    from pzbao import run

    monkeypatch.delenv("BAO_RUN_ROOT", raising=False)
    monkeypatch.setattr(run, "_science", lambda *a, **k: pytest.fail("Notebook started science"))
    before = {p for p in tmp_path.rglob("*")}
    namespace = notebook_namespace(name)
    assert namespace["figures"] == {}
    assert namespace["OUTPUT_DIR"] is None
    assert {p for p in tmp_path.rglob("*")} == before


def correlation_record():
    artists = []
    for axis in range(10):
        for tier in range(5 if axis % 2 == 0 else 4):
            curve = np.array([[40.0, tier + 1.0], [44.0, tier + 2.0]])
            artists.extend(
                [dict(axis=axis, kind="line", xy=curve), dict(axis=axis, kind="line", xy=curve[:1])]
            )
            artists.append(
                dict(axis=axis, kind="errorbar", xy=[[40.0, tier + 0.5], [40.0, tier + 1.5]])
            )
    return {"artists": artists}


def test_saved_pooled_coordinates_and_paired_scatter_survive_decoding():
    panels = data.saved_correlation_panels(correlation_record())
    assert len(panels) == 10
    assert len(panels[0]) == 5 and len(panels[1]) == 4
    for panel in panels:
        for row in panel.values():
            np.testing.assert_array_equal(row["error"], [0.5])
            assert row["curve"].shape == (2, 2)
    bad = correlation_record()
    bad["artists"][2]["xy"][0][0] = 41.0
    with pytest.raises(AssertionError):
        data.saved_correlation_panels(bad)


def overlay_fixture():
    ids = np.arange(25)
    pooled = {
        state: dict(
            ids=ids,
            pooled_separation=np.array([50.0, 54.0]),
            pooled=np.array([monopole, [1.0, 2.0]]),
            mean=np.full((2, 2), 100.0),
        )
        for state, monopole in zip(data.STATES, ([0.02, 0.03], [0.03, 0.05]))
    }
    mean_covariance = np.diag([0.0001, 0.0004, 9.0, 16.0])
    covariance = dict(
        realization_ids=ids,
        fit_edges=np.array([48.0, 52.0, 56.0]),
        multipoles=np.array([0, 2]),
        mean_covariance=mean_covariance,
        covariance=25 * mean_covariance,
    )
    return pooled, covariance


def test_reconstruction_overlay_preserves_pooled_values_and_mean_errors(tmp_path):
    pooled, covariance = overlay_fixture()
    decoded = data.reconstruction_overlay_values(
        pooled, covariance, measurement_bin="LRG1", condition="sigma_0.003"
    )
    data.write_json(tmp_path / "overlay.json", decoded)
    saved = json.loads((tmp_path / "overlay.json").read_text())
    assert saved["measurement_bin"] == "LRG1"
    assert saved["condition"] == "sigma_0.003"
    for state, expected in zip(data.STATES, ([50.0, 87.48], [75.0, 145.8])):
        np.testing.assert_allclose(np.asarray(saved[state]["curve"])[:, 1], expected)
        np.testing.assert_allclose(saved[state]["error"], [25.0, 58.32])
    # The mean covariance is already C/25; no second mean-error scaling is allowed.
    np.testing.assert_allclose(np.asarray(saved["residual"])[:, 1], [1.0, 1.0])


@pytest.mark.parametrize("failure", ["ids", "scaling", "coordinates"])
def test_reconstruction_overlay_rejects_incompatible_inputs(failure):
    pooled, covariance = overlay_fixture()
    if failure == "ids":
        pooled[data.STATES[0]]["ids"] = np.arange(1, 26)
    elif failure == "scaling":
        covariance["mean_covariance"] *= 25
    else:
        pooled[data.STATES[0]]["pooled_separation"][0] = 60.0
    with pytest.raises((ValueError, AssertionError)):
        data.reconstruction_overlay_values(
            pooled, covariance, measurement_bin="LRG1", condition="sigma_0.003"
        )


def fit_curve_fixture(overlay_state, shift=0.0):
    """What a mean fit saves beside its profile, for the monopole of ``overlay_state``."""
    separation = overlay_state["markers"][:, 0]
    monopole = overlay_state["markers"][:, 1] / separation**2
    return dict(
        multipoles=np.array([0, 2]),
        separation=separation,
        data=np.concatenate([monopole + shift, [9.0, 9.0]]),
        model=np.concatenate([monopole + 0.001, [8.0, 8.0]]),
    )


def test_mean_fit_model_is_the_saved_monopole_model_of_the_plotted_data():
    pooled, covariance = overlay_fixture()
    overlay = data.reconstruction_overlay_values(
        pooled, covariance, measurement_bin="LRG1", condition="sigma_0.003"
    )
    state = overlay[data.STATES[1]]
    model = data.mean_fit_monopole_model(fit_curve_fixture(state), state)
    np.testing.assert_allclose(model[:, 0], [50.0, 54.0])
    # s^2 times the saved model monopole, not the quadrupole and not the data.
    np.testing.assert_allclose(model[:, 1], [50.0**2 * 0.031, 54.0**2 * 0.051])
    # A fit of another data vector is refused: the plotted errors are 25 and 58.32.
    with pytest.raises(ValueError, match="plotted monopole"):
        data.mean_fit_monopole_model(fit_curve_fixture(state, shift=0.001), state)
    other_bins = fit_curve_fixture(state)
    other_bins["separation"] = other_bins["separation"] + 4.0
    with pytest.raises(ValueError, match="different separations"):
        data.mean_fit_monopole_model(other_bins, state)


def test_attached_models_come_from_the_mean_fit_units_of_the_fit_run(tmp_path):
    pooled, covariance = overlay_fixture()
    overlays = {
        condition: data.reconstruction_overlay_values(
            pooled, covariance, measurement_bin="LRG1", condition=condition
        )
        for condition in data.TIERS[:2]
    }
    read = []
    for condition, overlay in overlays.items():
        for state in data.STATES:
            unit = tmp_path / "fit" / "units" / f"LRG1--{condition}--{state}--mean"
            unit.mkdir(parents=True)
            np.savez(unit / "fit_curve.npz", **fit_curve_fixture(overlay[state]))
    sources = SimpleNamespace(read=lambda path, expected=None: read.append(Path(path)))
    data.attach_mean_fit_models(overlays, tmp_path, sources, measurement_bin="LRG1")
    assert len(read) == 4 and all(path.name == "fit_curve.npz" for path in read)
    for overlay in overlays.values():
        for state in data.STATES:
            np.testing.assert_allclose(
                overlay[state]["model"][:, 1],
                overlay[state]["markers"][:, 1] + 0.001 * overlay[state]["markers"][:, 0] ** 2,
            )


def profile_record(detection_by_condition):
    """A checked render_alpha_profile.py record whose profiles are distinct per sample."""
    from pzbao.figures.render_alpha_profile import CONDITIONS

    rows = []
    for index, condition in enumerate(CONDITIONS):
        alpha = np.linspace(0.8, 1.2, 9)
        rows.append(
            dict(
                measurement_bin="LRG1",
                condition=condition,
                reconstruction_state="postreconstruction",
                delta_chi2_detection=detection_by_condition[condition],
                points=dict(
                    qiso=alpha.tolist(),
                    delta_chi2=((alpha - 1.0) * (100 + index)).tolist(),
                    minus2_delta_logposterior=((alpha - 1.0) * (101 + index)).tolist(),
                ),
            )
        )
    return dict(producer_commit="a" * 40, producer_diff="", checks_passed=True, rows=rows)


def detection_fixture():
    return [
        dict(
            measurement_bin="LRG1",
            condition="desi_baseline" if condition == "native" else condition,
            reconstruction_state="postreconstruction",
            delta_chi2=800.0 - 100 * index,
        )
        for index, condition in enumerate(data.TIERS)
    ]


def test_saved_profile_rows_pair_each_detection_row_with_the_profile_of_its_fit():
    detection = detection_fixture()
    record = profile_record({tier: row["delta_chi2"] for tier, row in zip(data.TIERS, detection)})
    rows = data.saved_profile_rows(detection, record)
    assert [row["delta_chi2"] for row in rows] == [800.0, 700.0, 600.0, 500.0, 400.0]
    for row, scan in zip(rows, record["rows"]):
        assert row["qiso"] == scan["points"]["qiso"]
        # The drawn profile is -2 Delta ln posterior, not the data chi-square of the refits.
        assert row["minus2_delta_logposterior"] == scan["points"]["minus2_delta_logposterior"]
        assert "delta_chi2_profile" not in row


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d, r: r["rows"][2].update(delta_chi2_detection=599.0), "profile of the fit"),
        (lambda d, r: d[1].update(reconstruction_state="prereconstruction"), "profile of the fit"),
        (lambda d, r: d.pop(), "different samples"),
        (lambda d, r: r.update(checks_passed=False), "failed its checks"),
        (lambda d, r: r.update(producer_diff=" M pzbao/x.py\n"), "clean committed"),
    ],
)
def test_saved_profile_rows_refuse_a_profile_of_another_fit(change, message):
    detection = detection_fixture()
    record = profile_record({tier: row["delta_chi2"] for tier, row in zip(data.TIERS, detection)})
    change(detection, record)
    with pytest.raises(ValueError, match=message):
        data.saved_profile_rows(detection, record)


def test_lrg1_correlation_figure_pairs_states_per_tier_and_adds_square_bowls(tmp_path):
    namespace = notebook_namespace(
        "baseline",
        cells={"setup", "baseline-inputs", "baseline-style", "detection", "correlation"},
    )
    pooled, covariance = overlay_fixture()
    overlays = {
        condition: data.reconstruction_overlay_values(
            pooled, covariance, measurement_bin="LRG1", condition=condition
        )
        for condition in data.TIERS
    }
    # The lines are the best-fit models of the mean fits, which differ from the measured points.
    for overlay in overlays.values():
        for state, offset in zip(data.STATES, (1.0, 2.0)):
            overlay[state]["model"] = overlay[state]["markers"] + [0.0, offset]
    mean_fits = {}
    for condition in namespace["SIGMA_LABEL_TO_VALUE"]:
        key = ("LRG", 0.4, 0.6, condition, 15, "postrecon")
        mean_fits[key] = dict(chi2=10.0, detection=dict(chi2_smooth=30.0))
    # The profiles come from the saved record of the paper directory and must belong to these fits.
    record = profile_record({tier: 20.0 for tier in data.TIERS})
    source = tmp_path / "figures/source/baseline"
    source.mkdir(parents=True)
    (source / "alpha-profile.json").write_text(json.dumps(record))
    namespace["PAPER_DIR"] = tmp_path
    fig = namespace["lrg1_correlation_figure"](
        overlays, lambda ax: namespace["draw_detection"](ax, mean_fits)
    )
    try:
        assert len(fig.axes) == 5 * 2 + 1
        mains, bowl = fig.axes[0:10:2], fig.axes[10]
        for main, sigma in zip(mains, namespace["SIGMA_LABEL_TO_VALUE"].values()):
            pre, post = [line for line in main.lines if line.get_linestyle() != "None"]
            assert (pre.get_linestyle(), post.get_linestyle()) == ("-", "-")
            assert pre.get_color() == namespace["sigma_color"](sigma, "prerecon")
            np.testing.assert_allclose(pre.get_ydata(), [51.0, 88.48])
            np.testing.assert_allclose(post.get_ydata(), [77.0, 147.8])
            points = [line for line in main.lines if line.get_marker() == "o"]
            np.testing.assert_allclose(points[1].get_ydata(), [75.0, 145.8])
        # The bowl panel: each sample's saved profile through its computed points, and its
        # detection statistic across the prior.
        solid = [line for line in bowl.lines if line.get_linestyle() == "-"]
        dashed = [line for line in bowl.lines if line.get_linestyle() == "-."]
        assert len(solid) == len(dashed) == 5
        for line, scan in zip(solid, record["rows"]):
            np.testing.assert_allclose(line.get_xdata(), scan["points"]["qiso"])
            np.testing.assert_allclose(
                line.get_ydata(), scan["points"]["minus2_delta_logposterior"]
            )
        for line in dashed:
            np.testing.assert_allclose(line.get_ydata(), [20.0, 20.0])
        fig.canvas.draw()
        assert bowl.get_box_aspect() == 1 and not bowl.child_axes
        assert [text.get_text() for text in fig.legends[0].get_texts()][:3] == [
            "Pre-reconstruction",
            "Post-reconstruction",
            "Best-fit model",
        ]
        assert len(fig.legends[0].get_texts()) == 5
    finally:
        namespace["plt"].close(fig)


@pytest.mark.parametrize("wrong_release", [False, True])
def test_native_overlay_selects_the_requested_pair(tmp_path, monkeypatch, wrong_release):
    from pzbao import clustering, covariance
    from pzbao.diagnostics import clustering as diagnostics

    pooled, arrays = overlay_fixture()
    identity = dict(zip(data.IDENTITY, ("fixture", "a" * 40, "b" * 64)))
    run = dict(root=tmp_path, metadata=dict(identity))
    if wrong_release:
        run["metadata"]["run_name"] = "other"
    routes = [
        dict(
            tracer="LRG",
            measurement_bin="LRG1",
            condition="sigma_0.003",
            reconstruction_state=state,
        )
        for state in data.STATES
    ]

    def route_reader(root, selectors):
        assert selectors == dict(measurement_bin="LRG1", condition="sigma_0.003")
        return run, routes

    def covariance_reader(selected_run, route):
        assert selected_run is run and route == routes[1]
        return dict(directory=tmp_path, arrays=arrays)

    def measurement_reader(selected_run, route):
        assert selected_run is run and route in routes
        return [
            dict(
                identity=dict(route, cap="NGC+SGC", realization_id=mid),
                directory=tmp_path,
                counts=f"counts-{mid}.npy",
                estimator=(route["reconstruction_state"], mid),
            )
            for mid in range(25)
        ]

    def summarize(estimators, ids, edges):
        np.testing.assert_array_equal(ids, np.arange(25))
        np.testing.assert_array_equal(edges, arrays["fit_edges"])
        assert sorted(estimators) == ids
        return pooled[estimators[0][0]]

    class Sources:
        def read(self, path):
            return b"fixture"

    monkeypatch.setattr(data, "_run_routes", route_reader)
    monkeypatch.setattr(covariance, "read_route_covariance", covariance_reader)
    monkeypatch.setattr(clustering, "read_measurements", measurement_reader)
    monkeypatch.setattr(diagnostics, "summarize_estimators", summarize)
    options = dict(
        measurement_bin="LRG1",
        condition="sigma_0.003",
        expected_identity=identity,
        sources=Sources(),
    )
    if wrong_release:
        with pytest.raises(ValueError, match="another measurement release"):
            data.load_reconstruction_overlay(tmp_path, **options)
    else:
        decoded = data.load_reconstruction_overlay(tmp_path, **options)
        assert decoded["measurement_identity"] == identity
        assert decoded["measurement_bin"] == "LRG1"
        np.testing.assert_allclose(decoded["residual"][:, 1], [1.0, 1.0])


def test_saved_tables_do_not_require_historical_renderer_sources(tmp_path):
    (tmp_path / "provenance.json").write_text(
        json.dumps({"source_bytes": {"/retired/checkout/renderer.py": "old-source"}})
    )
    (tmp_path / "values.json").write_text('{"flagged": true, "delta_chi2": -2.5}')
    values = data.read_tables(tmp_path, ["values.json"])["values.json"]
    assert values == {"flagged": True, "delta_chi2": -2.5}


def test_save_cell_writes_figures_and_allows_plot_updates(tmp_path):
    namespace = notebook_namespace("baseline", cells={"setup"})
    fig, ax = namespace["plt"].subplots()
    (line,) = ax.plot([1.0, 2.0], [3.0, 4.0])
    namespace["show"](fig, "fixture")
    destination = tmp_path / "figures"
    namespace["destination_choice"] = destination
    notebook = json.loads((ROOT / "pzbao/figures/baseline.ipynb").read_text())
    cell = next(c for c in notebook["cells"] if c["id"] == "export")
    source = "".join(cell["source"]).replace("OUTPUT_DIR = None", "OUTPUT_DIR = destination_choice")
    exec(compile(source, "baseline:export", "exec"), namespace)
    assert {p.name for p in destination.iterdir()} == {"fixture.png", "fixture.pdf"}
    assert (destination / "fixture.pdf").stat().st_size > 0
    before = (destination / "fixture.png").read_bytes()
    line.set_ydata([4.0, 3.0])
    exec(compile(source, "baseline:export", "exec"), namespace)
    assert (destination / "fixture.png").read_bytes() != before
    np.testing.assert_array_equal(line.get_ydata(), [4.0, 3.0])


def test_survey_landscape_takes_the_spherex_sky_fraction_from_configuration():
    from pzbao.config import load_analysis_config

    notebook = json.loads((ROOT / "pzbao/figures/baseline.ipynb").read_text())
    cell = next(c for c in notebook["cells"] if c.get("id") == "survey-landscape")
    source = "".join(cell["source"])
    assert 'SPHEREX_FSKY = float(configuration["reporting"]["forecast_target_fsky"])' in source
    assert "0.75" not in source
    full_sky_deg2 = 4 * np.pi * (180 / np.pi) ** 2
    configured = load_analysis_config()["reporting"]["forecast_target_fsky"]
    assert configured == pytest.approx(30000.0 / full_sky_deg2, rel=1e-12)


def test_exported_spherex_volumes_use_the_configured_sky_fraction():
    from pzbao.config import load_analysis_config

    exported = json.loads((ROOT / "paper/figures/source/baseline/survey-veff.json").read_text())
    configured = load_analysis_config()["reporting"]["forecast_target_fsky"]
    assert {row["f_sky"] for row in exported["spherex"]} == {configured}


def test_distance_ratios_follow_the_fitted_ap_convention():
    """desilike: qpar = qiso * qap**(2/3) and qper = qiso * qap**(-1/3)."""
    notebook = json.loads((ROOT / "pzbao/figures/baseline.ipynb").read_text())
    source = "".join(
        next(c for c in notebook["cells"] if c.get("id") == "distance-ratios")["source"]
    )
    namespace = {"np": np}
    exec(source.split("def distance_ratio_figure")[0], namespace)
    convert = namespace["alpha_to_distance_ratios"]
    iso, ap = 1.02, 1.05
    covariance = np.array([[1.0e-4, 2.0e-5], [2.0e-5, 4.0e-4]])
    ratios = convert([iso, ap], covariance)
    qpar, qper = iso * ap ** (2 / 3), iso * ap ** (-1 / 3)
    assert ratios["D_H/r_d"]["value"] == pytest.approx(qpar)
    assert ratios["D_M/r_d"]["value"] == pytest.approx(qper)
    assert ratios["D_M/D_H"]["value"] == pytest.approx(qper / qpar)
    assert ratios["D_V/r_d"]["value"] == pytest.approx((qper**2 * qpar) ** (1 / 3))
    step = 1e-6
    for key, row in ratios.items():
        gradient = [
            (convert(np.add([iso, ap], delta), covariance)[key]["value"] - row["value"]) / step
            for delta in ((step, 0.0), (0.0, step))
        ]
        expected = np.sqrt(np.array(gradient) @ covariance @ np.array(gradient))
        assert row["error"] == pytest.approx(expected, rel=1e-4)


def test_replot_forms_the_saved_spherex_predictions_from_their_forecast_record():
    """Applying the paper's forecast record returns the saved rows; the comparison record, which
    carries no combined forecasts, changes only the predictions and leaves combined rows empty."""
    from pzbao.figures.replot_baseline import apply_spherex_forecast

    source = ROOT / "paper/figures/source"
    table = json.loads((source / "baseline/literature-comparison.json").read_text())
    current = json.loads((source / "forecast/spherex-prediction-unreconstructed.json").read_text())
    earlier = json.loads((source / "forecast/spherex-prediction.json").read_text())
    states = ("prerecon", "postrecon")

    def rows(rows_table):
        return rows_table["current"] + rows_table["joint_by_bin"]

    def everything_else(rows_table):
        stripped = json.loads(json.dumps(rows_table))
        for row in rows(stripped):
            for state in states:
                del row[state]["spherex_prediction"]
        return stripped

    assert apply_spherex_forecast(table, current) == table
    before = apply_spherex_forecast(table, earlier)
    assert everything_else(before) == everything_else(table)
    joint = [row for row in rows(before) if row["condition"] == "joint"]
    assert joint and all(
        row[state]["spherex_prediction"] is None for row in joint for state in states
    )
    # The class forecasts after reconstruction do not depend on the pre-reconstruction point.
    for old, new in zip(before["current"], table["current"]):
        if new["condition"] != "joint" and new["postrecon"]["spherex_prediction"] is not None:
            assert new["postrecon"]["spherex_prediction"]["sigma"] == pytest.approx(
                old["postrecon"]["spherex_prediction"]["sigma"], rel=2e-4
            )


def test_reform_joint_reproduces_every_saved_joint_table(monkeypatch):
    """The joint records and the rows formed from them re-form from the saved rows."""
    from types import SimpleNamespace

    from pzbao import catalog
    from pzbao.figures.replot_baseline import reform_joint_rows

    monkeypatch.setattr(
        catalog, "build_mock_cosmology", lambda config=None: SimpleNamespace(rs_drag=100.0)
    )
    source = ROOT / "paper/figures/source"
    record = source / "forecast/spherex-prediction-unreconstructed.json"
    tables = reform_joint_rows(ROOT, ROOT / "paper", record)
    for name, table in tables.items():
        saved = json.loads((source / "baseline" / f"{name}.json").read_text())
        if name == "literature-comparison":
            # The saved path names the checkout that rendered it.
            saved.pop("spherex_forecast"), table.pop("spherex_forecast")
        assert_saved_rows_match(json.loads(json.dumps(table)), saved, where=name)


def test_baseline_replot_draws_the_saved_rows_without_run_inputs(monkeypatch):
    """The survey, correlation-function, FoM, distance-ratio, paired-gain, literature, photo-z
    response, radial selection n(z) and gain-against-density figures redraw from their committed
    rows alone."""
    from types import SimpleNamespace

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_rgba

    from pzbao import catalog, run
    from pzbao.figures.replot_baseline import REPLOT_FIGURES, draw_from_saved_rows

    monkeypatch.setattr(run, "_science", lambda *a, **k: pytest.fail("Replot started science"))
    # Fig. 4 takes r_d from the configured cosmology; a stand-in keeps the test free of cosmoprimo.
    drag_scale = 100.0
    monkeypatch.setattr(
        catalog, "build_mock_cosmology", lambda config=None: SimpleNamespace(rs_drag=drag_scale)
    )
    namespace = draw_from_saved_rows(ROOT, ROOT / "paper")
    assert set(namespace["figures"]) == set(REPLOT_FIGURES)
    assert namespace["OUTPUT_DIR"] is None
    # Every figure is drawn at the width at which the manuscript prints it, with its titles and
    # axis labels at 9 pt and all other text at 8 pt, and nothing drawn beyond the canvas.
    from matplotlib.text import Text

    from pzbao.figures import style

    for name, figure in namespace["figures"].items():
        assert round(72 * figure.get_figwidth(), 6) in (246, 510), name
        sizes = {t.get_fontsize() for t in figure.findobj(Text) if t.get_text()}
        assert sizes == {8.0, 9.0}, (name, sizes)
        if shutil.which("pdflatex"):
            assert style.paper_figure_overhang(figure) <= 0.5, name
    # The correlation figure: in each of the five monopole panels the two lines are the saved
    # best-fit models of the fits to the mean data vector, and the points are the measurements.
    saved = json.loads((ROOT / "paper/figures/source/baseline/correlation.json").read_text())
    correlation = namespace["figures"]["fig_cf"]
    assert len(correlation.axes) == 5 * 2 + 1
    for main, condition in zip(correlation.axes[0:10:2], data.TIERS):
        lines = [line for line in main.lines if line.get_linestyle() != "None"]
        points = [line for line in main.lines if line.get_marker() == "o"]
        assert len(lines) == len(points) == 2
        for line, state in zip(lines, data.STATES):
            np.testing.assert_allclose(line.get_xydata(), saved[condition][state]["model"])
            measured = np.asarray(saved[condition][state]["markers"])[:, 1]
            assert not np.allclose(line.get_ydata(), measured)
            assert any(np.allclose(point.get_ydata(), measured) for point in points)
    legend = [text.get_text() for text in correlation.legends[0].get_texts()]
    assert "Best-fit model" in legend
    # Its lower-right panel draws the saved alpha_iso profiles with the saved detection statistic.
    profiles = data.saved_profile_rows(
        json.loads((ROOT / "paper/figures/source/baseline/detection.json").read_text()),
        json.loads((ROOT / "paper/figures/source/baseline/alpha-profile.json").read_text()),
    )
    bowl = correlation.axes[10]
    solid = [line for line in bowl.lines if line.get_linestyle() == "-"]
    dashed = [line for line in bowl.lines if line.get_linestyle() == "-."]
    for line, row in zip(solid, profiles):
        np.testing.assert_allclose(line.get_xdata(), row["qiso"])
        np.testing.assert_allclose(line.get_ydata(), row["minus2_delta_logposterior"])
    for line, row in zip(dashed, profiles):
        np.testing.assert_allclose(line.get_ydata(), [row["delta_chi2"]] * 2)
    assert len(solid) == len(dashed) == len(profiles) == 5
    # The single-realization figure: one panel per bin, every realization of the four classes as
    # a point at its half-widths before and after reconstruction, and the mean of the valid pairs
    # of each class with their standard deviation.
    pairs = data.realization_width_pairs(
        json.loads((ROOT / "paper/figures/source/baseline/profile-diagnostics.json").read_text())
    )
    quality = namespace["figures"]["fig_recon_quality"]
    assert len(quality.axes) == len(data.BINS)
    for ax, name in zip(quality.axes, data.BINS):
        members = [pairs[(name, tier)] for tier in data.TIERS if tier != "native"]
        small = [
            line for line in ax.lines if line.get_marker() == "o" and line.get_markersize() < 4
        ]
        open_points = sum(len(l.get_xdata()) for l in small if l.get_markerfacecolor() == "white")
        filled_points = sum(len(l.get_xdata()) for l in small if l.get_markerfacecolor() != "white")
        assert open_points == sum(not ok for m in members for *_, ok in m)
        assert filled_points == sum(ok for m in members for *_, ok in m)
        # Every realization with an interval in both states is drawn: all 100 except one fit at
        # 0.1 <= z < 0.2 that has no interval.
        assert open_points + filled_points == (99 if name == "BGS1" else 4 * 25)
        # One mean with error bars per class that has at least two valid pairs, faint where fewer
        # than 13 of the 25 pairs are valid.
        counts = [sum(ok for *_, ok in m) for m in members]
        assert len(ax.containers) == sum(n >= 2 for n in counts)
        assert [c.lines[0].get_alpha() for c in ax.containers] == [
            0.35 if n < 13 else 1.0 for n in counts if n >= 2
        ]
        # No line joins the points; the dotted line marks equal width before and after.
        assert not [line for line in ax.lines if line.get_linestyle() == "-"]
        dotted = [line for line in ax.lines if line.get_linestyle() == ":"]
        assert len(dotted) == 1 and list(dotted[0].get_xdata()) == list(dotted[0].get_ydata())
    # A dense sample: all 25 pairs are valid and the mean lies below the line of equal width.
    dense = np.array([(pre, post) for pre, post, ok in pairs[("BGS2", "sigma_0.001")] if ok])
    assert len(dense) == 25
    centre = quality.axes[1].containers[0].lines[0]
    assert (centre.get_xdata()[0], centre.get_ydata()[0]) == pytest.approx(
        tuple(dense.mean(axis=0))
    )
    assert dense.mean(axis=0)[1] < dense.mean(axis=0)[0]
    # Open and filled markers of one shape have the same outer diameter: sqrt(area) + edge.
    landscape = {
        c.get_label(): c for c in namespace["figures"]["fig_survey_landscape"].axes[0].collections
    }

    def outer(label):
        return np.sqrt(landscape[label].get_sizes()[0]) + landscape[label].get_linewidths()[0]

    assert outer("SPHEREx galaxy samples") == pytest.approx(outer("This work (mock samples)"))
    assert outer(r"DESI DR1, $0.1<z<0.4$") == pytest.approx(outer(r"DESI DR1, $0.4<z<1.1$"))
    legend = [t.get_text() for t in quality.legends[0].get_texts()]
    assert legend[-2:] == ["Mean and standard deviation", "Invalid interval"]
    forest = namespace["figures"]["fig_literature_comparison"]
    names = {t.get_text() for t in forest.axes[0].texts}
    # The 0.4 <= z < 0.6 joint row is named like the other bins' joint rows.
    assert "$0.4\\leq z<0.6$, joint" in names
    assert not any("four classes" in n for n in names)
    assert not any("tier" in n or "condition" in n for n in names | set(legend))
    # Fig. 4 marks the BAO wavenumber 2 pi / r_d of the configured cosmology in both panels.
    k_bao = 2 * np.pi / drag_scale
    for ax in namespace["figures"]["fig_los_damping"].axes:
        vertical = [line for line in ax.lines if len(set(line.get_xdata())) == 1]
        assert len(ax.lines) - len(vertical) == 12  # four classes by three wedges
        assert [line.get_xdata()[0] for line in vertical] == pytest.approx([k_bao])
        assert vertical[0].get_linestyle() == "--"
    # Categorical axes carry major ticks only; their continuous partners keep the minor ticks.
    for name in ("fig_survey_landscape", "fig_fom_2d"):
        for ax in namespace["figures"][name].axes:
            if ax.axison:  # not the FoM legend panel
                assert not ax.xaxis.get_minorticklocs().size
                assert ax.yaxis.get_minorticklocs().size
    # The n(z) key sits in the first panel, boxed on an opaque white face so it does not blend
    # with the shading, inside that panel and centred across it.
    radial = namespace["figures"]["fig_nz"]
    assert [ax.get_legend() is not None for ax in radial.axes] == [True] + [False] * 4
    key = radial.axes[0].get_legend()
    assert key.get_frame_on()
    assert key.get_frame().get_facecolor() == pytest.approx(to_rgba("white"))
    canvas = FigureCanvasAgg(radial)
    canvas.draw()
    box = key.get_window_extent(canvas.get_renderer())
    panel = radial.axes[0].get_window_extent(canvas.get_renderer())
    assert panel.x0 <= box.x0 and box.x1 <= panel.x1 and panel.y0 <= box.y0 and box.y1 <= panel.y1
    assert box.x0 - panel.x0 == pytest.approx(panel.x1 - box.x1, abs=1.0)
    # The gain against density: every main and matched sample once per panel, at the density and
    # effective volume of its saved rows, with the ratio of its saved posterior widths.
    source = ROOT / "paper/figures/source"
    summary = json.loads((source / "baseline/posterior-summary.json").read_text())
    volumes = json.loads((source / "baseline/precision-values.json").read_text())["rows"]
    matched = json.loads((source / "appendix/matched-density-posterior.json").read_text())["rows"]
    density = json.loads((source / "robustness/density.json").read_text())

    def width(rows, name, tier, state):
        (row,) = [
            r
            for r in rows
            if (r["measurement_bin"], r["condition"], r["reconstruction_state"], r["parameter"])
            == (name, tier, state, "qiso")
        ]
        return row

    expected, contact = [], 0
    for name in data.BINS:
        for tier in data.TIERS:
            (row,) = [r for r in volumes if (r["measurement_bin"], r["condition"]) == (name, tier)]
            pre, post = (width(summary, name, tier, state) for state in data.STATES)
            contact += pre["prior_contact"] or post["prior_contact"]
            expected.append(
                (
                    sum(cap["count"] for cap in row["caps"])
                    / row["volume_mpc_h3"]
                    * row["p0_mpc_h3"],
                    row["veff_mpc_h3"] / 1e9,
                    pre["sd"] / post["sd"],
                )
            )
    routes = sorted({(r["measurement_bin"], r["condition"]) for r in matched})
    assert len(routes) == 4
    for name, tier in routes:
        (row,) = [
            r
            for r in density["summary"]
            if (r["measurement_bin"], r["condition"], r["variant"], r["parameter"])
            == (name, tier, "matched", "qiso")
            and r["reconstruction_state"] == data.STATES[0]
        ]
        pre, post = (width(matched, name, tier, state) for state in data.STATES)
        contact += pre["prior_contact"] or post["prior_contact"]
        expected.append(
            (
                row["attained_nbar_h3_mpc3"] * density["matching"]["inputs"]["p0_h3_mpc3"],
                row["veff_attained_mpc_h3"] / 1e9,
                pre["sd"] / post["sd"],
            )
        )
    gain = namespace["figures"]["fig_gain_density"]
    assert [ax.get_xscale() for ax in gain.axes] == ["log", "log"]
    for column, ax in enumerate(gain.axes):
        markers = [line for line in ax.lines if line.get_gid() in ("main", "matched")]
        assert [line.get_gid() for line in markers].count("matched") == 4
        drawn = sorted((line.get_xdata()[0], line.get_ydata()[0]) for line in markers)
        assert drawn == pytest.approx(sorted((row[column], row[2]) for row in expected))
        # Open markers are the samples whose posterior reaches a prior bound in either state.
        assert sum(to_rgba(line.get_mfc()) == to_rgba("white") for line in markers) == contact
        # One arrow per matched sample, and the dotted line of no gain.
        assert sum(text.arrow_patch is not None for text in ax.texts) == 4
        assert [line.get_ydata()[0] for line in ax.lines if line.get_linestyle() == ":"] == [1.0]
    # The threshold of Sec. IV C: among the samples with sigma_0 <= 0.003, every one below
    # n P0 = 0.4 is widened by reconstruction and every one above is narrowed.
    precise = [row for row in expected[:25] if expected.index(row) % 5 < 3] + expected[25:]
    assert all((row[2] > 1) == (row[0] > 0.4) for row in precise)


def _paper_robustness_namespace(captured):
    namespace = notebook_namespace("comparisons", cells={"setup", "presentation-style"})
    namespace.update(
        run_robustness=None,
        scan_summary=None,
        transfer_intervals=[],
        transfer_alpha_iso=[],
        density_appendix=None,
        display=captured.append,
    )
    notebook = json.loads((ROOT / "pzbao/figures/comparisons.ipynb").read_text())
    cell = next(c for c in notebook["cells"] if c["id"] == "paper-robustness")
    exec(compile("".join(cell["source"]), "comparisons:paper-robustness", "exec"), namespace)
    assert namespace["figures"] == {}  # no inputs, no figures
    return namespace


def _bands(axis):
    from matplotlib.collections import PolyCollection

    return sum(isinstance(collection, PolyCollection) for collection in axis.collections)


def _bar_spans(axis):
    """Horizontal extent of every interval bar drawn in a panel."""
    from matplotlib.collections import LineCollection

    return sorted(
        (float(segment[0][0]), float(segment[-1][0]))
        for collection in axis.collections
        if isinstance(collection, LineCollection)
        for segment in collection.get_segments()
    )


def _band_spans(axis):
    from matplotlib.collections import PolyCollection

    return sorted(
        (float(extent.x0), float(extent.x1))
        for collection in axis.collections
        if isinstance(collection, PolyCollection)
        for extent in [collection.get_paths()[0].get_extents()]
    )


def _filled(axis):
    return sum(
        1
        for line in axis.lines
        if line.get_marker() == "o" and line.get_markerfacecolor() != "white"
    )


def test_paper_robustness_figures_draw_each_available_row_and_flag_the_rest():
    captured = []
    namespace = _paper_robustness_namespace(captured)
    means = []
    for name in data.BINS:
        for parameter in data.PARAMETERS:
            for variant in ("baseline", "pre", "flat", "pcs2", "reciso", "r25"):
                if (name, variant) == ("LRG3", "r25"):
                    continue  # stays missing in the grid
                value = 1.0 + (0.01 if variant == "flat" else 0.0)
                means.append(
                    dict(
                        measurement_bin=name,
                        parameter=parameter,
                        variant=variant,
                        status="available",
                        value=value,
                        minos_bounds=[value - 0.02, value + 0.02],
                        ordered_bounds=True,
                        half_width=0.02,
                        usable=(name, variant) != ("BGS1", "pre"),
                    )
                )
    namespace["paper_robustness_choices"](data.robustness_grid(means))
    # One forest figure per dilation, a panel per bin with the reference and five variants: LRG3
    # lacks its R25 row and BGS1's pre-reconstruction interval is drawn open.
    for suffix in ("iso", "ap"):
        choices = namespace["figures"][f"fig_robustness_choices_{suffix}"]
        assert len(choices.axes) == 5
        assert [_filled(axis) for axis in choices.axes] == [5, 6, 6, 6, 5]
        flat = [line.get_xdata()[0] for line in choices.axes[1].lines if line.get_marker() == "o"]
        assert flat[0] == pytest.approx(1.0) and flat[2] == pytest.approx(1.01)  # absolute values
        assert _bands(choices.axes[1]) == 1  # the reference interval band
    # A bin whose reference alpha_AP is prior-bounded is dropped from the alpha_AP figure only.
    bounded = [
        (
            dict(r, usable=False)
            if (r["measurement_bin"], r["parameter"], r["variant"]) == ("BGS2", "qap", "baseline")
            else r
        )
        for r in means
    ]
    namespace["paper_robustness_choices"](data.robustness_grid(bounded))
    assert len(namespace["figures"]["fig_robustness_choices_ap"].axes) == 4
    assert len(namespace["figures"]["fig_robustness_choices_iso"].axes) == 5

    summary = [
        dict(
            smoothing_mpc_h=radius,
            condition=tier,
            measurement_bin=name,
            parameter=parameter,
            reconstruction_state="postreconstruction",
            mean_fit_value=None if (radius, name[:3]) == (35.0, "LRG") else 1.0,
            mean_fit_half_width=0.02,
            mean_fit_bounds=[0.99, 1.03] if radius == 15.0 else [0.98, 1.02],
            mean_fit_usable=True,
            scatter=0.05 * (1 + (radius - 15) / 100),
        )
        for radius in (15.0, 25.0, 35.0)
        for tier in ("sigma_0.003", "sigma_0.01", "sigma_0.03")
        for name in data.BINS
        for parameter in data.PARAMETERS
    ]
    namespace["paper_robustness_smoothing"](summary)
    smoothing = namespace["figures"]["fig_robustness_smoothing"]
    # Two dilations by three conditions; each panel groups the radii of every bin.
    assert len(smoothing.axes) == 6
    assert [_filled(axis) for axis in smoothing.axes] == [3 * 2 + 2 * 3] * 6  # R35 has BGS only
    assert all(_bands(axis) == 5 for axis in smoothing.axes)  # one band per bin group
    # Bars and reference bands are the intervals themselves, off-centre at 15 Mpc/h here.
    for axis in smoothing.axes:
        spans = _bar_spans(axis)
        assert spans.count(pytest.approx((0.99, 1.03))) == 5
        assert spans.count(pytest.approx((0.98, 1.02))) == 5 + 2
        assert _band_spans(axis) == [pytest.approx((0.99, 1.03))] * 5
    assert not any(line.get_marker() == "s" for axis in smoothing.axes for line in axis.lines)
    note = captured[-1].data
    assert "R35 LRG1" in note and "R35 LRG3" in note and "R35 BGS1" not in note

    intervals = [
        dict(
            source_kind=kind,
            measurement_bin=name,
            condition=condition,
            parameter=parameter,
            status="missing" if (kind, name) == ("cross", "LRG3") else "complete",
            value=1.0,
            minos_bounds=[0.99, 1.05] if kind == "self" else [0.97, 1.03],
            half_width=0.03,
            usable=True,
        )
        for kind in ("pre", "self", "cross")
        for name in data.BINS
        for condition in ("sigma_0.01", "sigma_0.03")
        for parameter in data.PARAMETERS
    ]
    namespace["paper_robustness_transfer"](intervals)
    transfer = namespace["figures"]["fig_robustness_transfer"]
    # alpha_iso only: a panel per bin for each target condition, LRG3 without its cross entry.
    assert [_filled(axis) for axis in transfer.axes] == [3, 3, 3, 3, 2] * 2
    assert all(_bands(axis) == 1 for axis in transfer.axes)  # the self-recon band
    # The self-reconstruction interval is off-centre: its bar and band follow the bounds.
    for axis in transfer.axes:
        assert _band_spans(axis) == [pytest.approx((0.99, 1.05))]
        assert _bar_spans(axis).count(pytest.approx((0.99, 1.05))) == 1
        assert _bar_spans(axis).count(pytest.approx((0.97, 1.03))) in (1, 2)  # pre, cross

    density = dict(
        summary=[
            dict(
                variant=variant,
                measurement_bin=name,
                condition=condition,
                reconstruction_state=state,
                parameter=parameter,
                mean_fit_value=1.0,
                mean_fit_half_width=0.02,
                mean_fit_bounds=[0.99, 1.03],
                mean_fit_usable=True,
            )
            for variant in ("primary", "matched")
            for name in ("LRG2", "LRG3")
            for condition in ("sigma_0.001", "sigma_0.003")
            for state in data.STATES
            for parameter in data.PARAMETERS
        ]
    )
    namespace["paper_robustness_density"](density)
    # Four routes, each at both densities before and after reconstruction: circles at the target
    # density and squares at the matched density, so the two differ in shape as well as hue.
    for axis in namespace["figures"]["fig_robustness_density"].axes:
        assert _filled(axis) == 8
        assert _bar_spans(axis) == [pytest.approx((0.99, 1.03))] * 16
        assert sum(line.get_marker() == "s" for line in axis.lines) == 8
    legend = namespace["figures"]["fig_robustness_density"].legends[0]
    assert [handle.get_marker() for handle in legend.legend_handles] == ["o", "o", "s", "s"]
    # Rows are named by redshift range and precision, never by tracer bin.
    rows = [
        t.get_text()
        for t in namespace["figures"]["fig_robustness_density"].axes[0].get_yticklabels()
    ]
    assert len(rows) == 4 and not any("LRG" in t or "BGS" in t for t in rows)
    assert rows[0] == "$0.6\\leq z<0.8$\n$\\sigma_z/(1+z)=0.001$"
    assert set(namespace["figures"]) == {
        "fig_robustness_choices_iso",
        "fig_robustness_choices_ap",
        "fig_robustness_smoothing",
        "fig_robustness_transfer",
        "fig_robustness_density",
    }
    # Printed text as in the baseline figures: axis labels and titles at 9 pt, the rest at 8 pt,
    # in the paper fonts also when saved after the style context closes, as the renderers save.
    import io

    from matplotlib.text import Text

    for figure in namespace["figures"].values():
        assert {t.get_fontsize() for t in figure.findobj(Text) if t.get_text()} == {8.0, 9.0}
        saved = io.BytesIO()
        figure.savefig(saved, format="pdf")
        assert b"Cmr10" in saved.getvalue() and b"DejaVu" not in saved.getvalue()
    # The rows are categories: major ticks only, while the dilation axes keep their minor ticks.
    for figure in namespace["figures"].values():
        for ax in figure.axes:
            assert not ax.yaxis.get_minorticklocs().size
            assert ax.xaxis.get_minorticklocs().size


def test_saved_robustness_rows_carry_the_intervals_the_figures_draw():
    source = ROOT / "paper/figures/source/robustness"
    smoothing = json.loads((source / "smoothing.json").read_text())
    density = json.loads((source / "density.json").read_text())
    transfer = json.loads((source / "transfer.json").read_text())["intervals"]
    for row in smoothing + density["summary"]:
        low, high = row["mean_fit_bounds"]
        assert low <= row["mean_fit_value"] <= high
        assert (high - low) / 2 == pytest.approx(row["mean_fit_half_width"], rel=0, abs=1e-15)
    for row in transfer:
        if row["half_width"] is not None:
            low, high = row["minos_bounds"]
            assert (high - low) / 2 == pytest.approx(row["half_width"], rel=0, abs=1e-15)
    # A flat-bottomed profile: the best fit lies near the upper end of its interval, and the
    # cross-sigma_z sample figure draws the interval, not the best fit plus or minus its half-width.
    pre = next(
        r
        for r in transfer
        if (r["source_kind"], r["measurement_bin"], r["condition"], r["parameter"])
        == ("pre", "LRG3", "sigma_0.03", "qiso")
    )
    assert pre["value"] == pytest.approx(1.0718, abs=5e-5)
    assert pre["minos_bounds"] == pytest.approx([0.9251, 1.0893], abs=5e-5)
    # The figure draws the alpha_iso-only refits of the same mean data vectors (alpha_AP fixed
    # at 1), refitted from the transfer runs the robustness render names.
    cross_run, self_run = json.loads((source / "provenance.json").read_text())["runs"]["transfer"][
        0
    ]
    rows = data.saved_transfer_alpha_iso(
        source / "transfer-alpha-iso.json", self_run=self_run, cross_run=cross_run
    )
    iso = next(
        r
        for r in rows
        if (r["source_kind"], r["measurement_bin"], r["condition"]) == ("pre", "LRG3", "sigma_0.03")
    )
    assert iso["minos_bounds"] == pytest.approx([0.9925, 1.0257], abs=5e-5)
    namespace = _paper_robustness_namespace([])
    namespace["paper_robustness_transfer"](rows)
    panel = namespace["figures"]["fig_robustness_transfer"].axes[2 * len(data.BINS) - 1]
    assert pytest.approx(tuple(iso["minos_bounds"])) in _bar_spans(panel)
    assert pytest.approx(tuple(pre["minos_bounds"])) not in _bar_spans(panel)


def test_transfer_mean_fits_take_both_states_of_the_self_run_and_the_cross_targets(monkeypatch):
    from pzbao import run as driver

    targets = [
        dict(tracer="LRG", measurement_bin="LRG1", condition=c, reconstruction_state=s)
        for c in ("sigma_0.01", "sigma_0.03")
        for s in ("postreconstruction",)
    ]
    monkeypatch.setattr(driver, "load_run", lambda root: {"root": root})
    monkeypatch.setattr(data, "routes_for_run", lambda run: targets)
    requested = []

    def fit_rows(root, *, variant, routes):
        requested.append((root, variant, sorted(routes)))
        return [
            dict(**dict(zip(data._ROUTE_KEYS, route)), realization_id=mock, status="complete")
            for route in routes
            for mock in (None, 0, 1)
        ]

    monkeypatch.setattr(data, "_fit_rows", fit_rows)
    rows = data.transfer_mean_fits("cross", "self")
    assert [(root, variant) for root, variant, _ in requested] == [
        ("self", "pre"),
        ("self", "self"),
        ("cross", "cross"),
    ]
    assert {route[3] for route in requested[0][2]} == {"prereconstruction"}
    assert {route[2] for _, _, routes in requested for route in routes} == {
        "sigma_0.01",
        "sigma_0.03",
    }
    assert len(rows) == 3 * 2 and all(r["realization_id"] is None for r in rows)
    assert [r["source_kind"] for r in rows] == ["pre"] * 2 + ["self"] * 2 + ["cross"] * 2


def test_paired_gain_divides_valid_profile_half_widths_only():
    def fit(half_width, **changes):
        base = dict(
            valid=True,
            qiso_bf=1.0,
            qiso_err=0.5,  # parabolic error, deliberately unlike the half-width
            qap_err=0.5,
            qiso_minos=half_width,
            qap_minos=3 * half_width,
        )
        return {**base, **changes}

    pre = {mock: fit(0.04) for mock in range(6)}
    post = {mock: fit(0.02) for mock in range(6)}
    post[0] = fit(0.02, qiso_minos=np.nan)  # interval at a prior bound: no half-width
    post[1] = fit(0.02, valid=False)  # fit not converged
    post[2] = fit(0.02, qap_minos=np.nan)  # alpha_AP interval invalid: leaves the 2D gain only
    post[3] = fit(0.01)
    profiles = {
        ("LRG", 0.4, 0.6, "sigma_0.003", 15, "prerecon"): pre,
        ("LRG", 0.4, 0.6, "sigma_0.003", 15, "postrecon"): post,
    }
    one = data.recon_gain_distribution(profiles, "LRG", 0.4, 0.6, "sigma_0.003", 15)
    two = data.recon_gain_distribution(profiles, "LRG", 0.4, 0.6, "sigma_0.003", 15, kind="2d")
    assert one["n"] == 4 and two["n"] == 3
    assert one["median"] == pytest.approx(2.0) and one["p84"] > 2.0
    assert two["median"] == pytest.approx(4.0)
    # Fewer than two paired realizations give no summary.
    post.update({mock: fit(0.02, qiso_minos=np.nan) for mock in range(2, 6)})
    assert data.recon_gain_distribution(profiles, "LRG", 0.4, 0.6, "sigma_0.003", 15) is None


def test_realization_width_pairs_keep_every_realization_and_flag_invalid_intervals():
    def row(mock, state, bounds, category="valid", condition="sigma_0.003", parameter="qiso"):
        return dict(
            measurement_bin="LRG1",
            condition=condition,
            state=state,
            mock=mock,
            parameter=parameter,
            minos_bounds=bounds,
            category=category,
        )

    rows = [
        row(0, "prereconstruction", [0.96, 1.04]),
        row(0, "postreconstruction", [0.98, 1.02]),
        row(1, "prereconstruction", [0.95, 1.05]),
        row(1, "postreconstruction", [0.8, 1.0], category="flagged"),  # at a prior bound
        row(2, "prereconstruction", [0.97, 1.03]),  # no interval after reconstruction
        row(2, "postreconstruction", None, category="flagged"),
        row(3, "prereconstruction", [0.9, 1.1], parameter="qap"),  # another parameter
        row(4, "prereconstruction", [0.99, 1.01], condition="native"),  # the unsmeared control
        row(4, "postreconstruction", [0.99, 1.01], condition="native"),
    ]
    pairs = data.realization_width_pairs(rows)
    assert set(pairs) == {("LRG1", "sigma_0.003")}
    assert pairs[("LRG1", "sigma_0.003")] == [
        pytest.approx((4.0, 2.0, True)),
        pytest.approx((5.0, 10.0, False)),
    ]
    # In the saved rows a valid interval's half-width is half the separation of its bounds.
    saved = json.loads(
        (ROOT / "paper/figures/source/baseline/profile-diagnostics.json").read_text()
    )
    for r in saved:
        if r["category"] == "valid":
            low, high = r["minos_bounds"]
            assert r["width"] == pytest.approx((high - low) / 2, rel=0, abs=1e-15)


def test_saved_paired_gains_are_the_half_width_gains_of_the_saved_profiles():
    source = ROOT / "paper/figures/source/baseline"
    profiles = data.profiles_from_diagnostic_rows(
        json.loads((source / "profile-diagnostics.json").read_text())
    )
    rows = data.paired_gain_rows(
        profiles, json.loads((source / "joint-constraint.json").read_text())
    )
    saved = json.loads((source / "paired-gains.json").read_text())

    def same(left, right):
        """Equal structure, labels and counts; floats to the last digits, which depend on the
        platform because the combined rows pass through a linear solve."""
        if isinstance(left, dict) and isinstance(right, dict):
            return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
        if isinstance(left, list) and isinstance(right, list):
            return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
        if isinstance(left, float) and isinstance(right, float):
            return left == pytest.approx(right, rel=1e-12)
        return left == right

    assert same(json.loads(json.dumps(rows)), saved)
    counts = {
        (c["measurement_bin"], c["condition"]): c["usable_pairs"]
        for c in json.loads((source / "interval-counts.json").read_text())
        if c["parameter"] == "qiso"
    }
    # The realizations used are those the interval counts call usable in both states.
    for row in saved:
        key = row["measurement_bin"], row["condition"]
        if row["metric"] == "1d" and key in counts:
            used = 0 if row["summary"] is None else row["summary"]["n"]
            assert used == (counts[key] if counts[key] > 1 else 0)
    # A fit whose interval reaches a prior bound keeps its parabolic error but has no half-width.
    members = profiles[("BGS_BRIGHT-21.5", 0.1, 0.2, "native", 15, "prerecon")]
    assert np.isnan(members[0]["qiso_minos"]) and members[0]["qiso_err"] > 0


def test_consensus_width_is_the_combined_error_of_correlated_estimates():
    # Two independent equal estimates halve the variance; full correlation gains nothing.
    assert data.consensus_width([0.02, 0.02], np.eye(2)) == pytest.approx(0.02 / np.sqrt(2))
    assert data.consensus_width([0.02, 0.04], [[1.0, 0.5], [0.5, 1.0]]) == pytest.approx(0.02)


def test_joint_recon_gain_pairs_each_realization_across_the_four_conditions():
    tiers = ["sigma_0.001", "sigma_0.003", "sigma_0.01", "sigma_0.03"]
    profiles = {}
    for tier in tiers:
        for state, width in (("prerecon", 0.04), ("postrecon", 0.02)):
            profiles[("LRG", 0.4, 0.6, tier, 15, state)] = {
                mock: dict(
                    valid=mock != 3 or tier != "sigma_0.01",
                    # Parabolic errors differ from the half-widths and must not enter.
                    qiso_err=3 * width,
                    qap_err=width,
                    qiso_minos=width,
                    qap_minos=(
                        np.nan
                        if (mock, tier, state) == (5, "sigma_0.03", "postrecon")
                        else 2 * width
                    ),
                    qiso_bf=1.0,
                )
                for mock in range(25)
            }
    joint_rows = [
        dict(
            route=dict(measurement_bin="LRG1", reconstruction_state=state),
            status="available",
            tiers=tiers,
            estimate_correlation=np.eye(8).tolist(),
        )
        for state in data.STATES
    ]
    one = data.joint_recon_gain_distribution(profiles, joint_rows, "LRG1", "LRG", 0.4, 0.6, 15)
    two = data.joint_recon_gain_distribution(
        profiles, joint_rows, "LRG1", "LRG", 0.4, 0.6, 15, kind="2d"
    )
    # Equal conditions combine to half the width in both states: the gain is the tiers' ratio.
    assert one["median"] == pytest.approx(2.0) and two["median"] == pytest.approx(4.0)
    assert one["n"] == 24  # mock 3 is invalid in one condition and drops out
    assert two["n"] == 23  # mock 5 has no valid alpha_AP interval in one condition
    assert (
        data.joint_recon_gain_distribution(profiles, joint_rows[:1], "LRG1", "LRG", 0.4, 0.6, 15)
        is None
    )


def test_spherex_prediction_takes_the_matched_pipeline_only_at_the_target_volume():
    from pzbao.figures.render_spherex_forecast import PIPELINE_VEFF_FRACTION, prediction

    row = dict(status="available", target_area=dict(sigma=dict(qiso=0.01)))
    matched = prediction(row, [0.012, 0.010, 0.011], PIPELINE_VEFF_FRACTION, False)
    assert matched["kind"] == "matched_veff_pipeline" and matched["sigma_qiso"] == pytest.approx(
        0.011
    )
    short = prediction(row, [0.012], PIPELINE_VEFF_FRACTION - 0.01, True)
    assert short == dict(
        kind="conditional_forecast", sigma_qiso=0.01, veff_fraction=PIPELINE_VEFF_FRACTION - 0.01
    )
    assert prediction(dict(status="unavailable"), [], None, None) is None
