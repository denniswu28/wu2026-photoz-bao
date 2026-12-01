"""The alpha_iso profile producer: grid, scan order, crossings, rise check and record refusal."""

import copy

import numpy as np
import pytest

from pzbao.figures import render_alpha_profile as profile


def test_scan_grid_spans_the_prior_and_holds_the_fine_points_and_the_best_fit():
    best, half_width = 0.99668, 0.00376
    grid = profile.scan_grid(best, half_width, 0.8, 1.2)
    assert grid[0] == pytest.approx(0.8) and grid[-1] == pytest.approx(1.2)
    assert np.all(np.diff(grid) > 0)
    np.testing.assert_allclose(
        grid[np.isclose(grid, 0.8 + 0.005 * np.arange(81)[:, None]).any(0)],
        0.8 + 0.005 * np.arange(81),
        atol=1e-12,
    )
    fine = best + 6 * half_width * np.linspace(-1, 1, 25)
    assert all(np.isclose(grid, value, atol=1e-9).any() for value in fine)
    assert np.isclose(grid, best, atol=1e-9).any()


def test_scan_grid_keeps_only_fine_points_inside_the_prior():
    grid = profile.scan_grid(1.19, 0.01, 0.8, 1.2)
    assert grid.max() == pytest.approx(1.2) and grid.min() == pytest.approx(0.8)


def test_scan_order_moves_outward_from_the_best_fit_with_the_previous_point_as_neighbour():
    grid = np.array([0.8, 0.9, 0.95, 1.0, 1.1, 1.2])
    order = profile.scan_order(grid, 0.95)
    assert order == [(2, None), (3, 2), (4, 3), (5, 4), (1, 2), (0, 1)]
    assert sorted(index for index, _ in order) == list(range(len(grid)))
    with pytest.raises(ValueError, match="not a grid point"):
        profile.scan_order(grid, 0.96)


def test_inward_order_moves_from_each_end_to_the_best_fit_with_the_outer_point_as_neighbour():
    order = profile.inward_order(6, 2)
    assert order == [(4, 5), (3, 4), (1, 0)]
    # Every point except the ends and the best fit is refitted once.
    assert sorted(index for index, _ in order) == [1, 3, 4]


def test_crossing_interpolates_the_first_level_crossing_on_each_side():
    alpha = np.linspace(0.9, 1.1, 41)
    curve = ((alpha - 1.0) / 0.02) ** 2
    lower, upper = profile.crossing(alpha, curve, 20)
    assert lower == pytest.approx(0.98, abs=1e-9) and upper == pytest.approx(1.02, abs=1e-9)
    flat = np.minimum(curve, 0.5)
    assert profile.crossing(alpha, flat, 20) == [None, None]


def test_rise_violations_flag_a_point_below_the_running_maximum_away_from_the_best_fit():
    curve = np.array([9.0, 4.0, 1.0, 0.0, 1.0, 0.5, 4.0, 3.99])
    assert profile.rise_violations(curve, 3) == [5]
    assert profile.rise_violations(curve, 3, tolerance=1.0) == []


def _record():
    alpha = [0.8, 1.0, 1.2]
    rows = [
        dict(
            measurement_bin="LRG1",
            condition=condition,
            reconstruction_state="postreconstruction",
            points=dict(
                qiso=alpha, delta_chi2=[9.0, 0.0, 9.0], minus2_delta_logposterior=[9.1, 0.0, 9.1]
            ),
        )
        for condition in profile.CONDITIONS
    ]
    return dict(producer_commit="abc", producer_diff="", checks_passed=True, rows=rows)


def test_validate_record_returns_one_row_per_sample():
    assert set(profile.validate_record(_record())) == set(profile.CONDITIONS)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r.update(producer_diff=" M pzbao/fitting.py\n"), "clean committed"),
        (lambda r: r.update(checks_passed=False), "failed its checks"),
        (lambda r: r["rows"].pop(), "each sample once"),
        (lambda r: r["rows"].append(copy.deepcopy(r["rows"][0])), "each sample once"),
        (lambda r: r["rows"][0].update(measurement_bin="LRG2"), "LRG1 post-reconstruction"),
        (lambda r: r["rows"][0]["points"].update(delta_chi2=[9.0, np.nan, 9.0]), "not finite"),
        (lambda r: r["rows"][0]["points"].update(qiso=[0.8, 1.2, 1.0]), "not increasing"),
    ],
)
def test_validate_record_refuses_a_record_the_figure_must_not_draw(change, message):
    record = _record()
    change(record)
    with pytest.raises(ValueError, match=message):
        profile.validate_record(record)
