"""Profile in alpha_iso of the LRG1 post-reconstruction mean fits.

The lower-right panel of the correlation-function figure (fig_cf) compares, for each sample of
LRG1 after reconstruction, how sharply the fit to the mean data vector constrains alpha_iso with
the detection statistic chi2_smooth - chi2_BAO. At each fixed alpha_iso on a grid this script
refits every other parameter with the fit's own likelihood, objective (the log-posterior, the
broadband solved at its best fit) and validity-checked optimizer starts. It saves -2 Delta ln
posterior, relative to the saved best fit, which the figure draws, and beside it the data
chi-square of each refit minus that of the best fit, the construction of the detection statistic.
The data chi-square is not smooth where near-equal posterior optima split prior and data
differently, so the figure does not draw it (chosen 2026-11-30).

The likelihood is rebuilt by the current code from the fit run's snapshot and must reproduce the
saved best fit (chi-square and log-posterior) before any point is computed. ``--saved-selection``
takes the effective redshifts and the counts and volumes of the samples from the saved baseline
rows where the measurement run no longer holds its selection records (see
render_spherex_forecast.saved_selection). Run from a clean
checkout; it writes nothing but the output file, or ``<output>.failed.json`` when a check
fails.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

MEASUREMENT_BIN = "LRG1"
STATE = "postreconstruction"
CONDITIONS = ("native", "sigma_0.001", "sigma_0.003", "sigma_0.01", "sigma_0.03")
#: Coarse grid over the alpha_iso prior and the fine grid around the best fit, in Minos half-widths.
COARSE_STEP = 0.005
FINE_POINTS = 25
FINE_HALF_WIDTHS = 6.0
#: Optimizer starts at each point: reference draws, alpha_AP strata over its prior, and the
#: optimum of the neighbouring point; points that break the rise away from the best fit are
#: refitted once with RERUN_STARTS of each kind and both neighbours. Sweeps then refit every point
#: from the optimum of its outer neighbour (inward from each end) and of its inner neighbour
#: (outward from the best fit), keeping a refit that raises the log-posterior by more than
#: AGREEMENT, until a cycle keeps none; this carries a branch found far out back towards the best
#: fit, which the outward pass cannot.
STARTS = 8
RERUN_STARTS = 32
MAX_SWEEP_CYCLES = 6
#: Tolerances of the checks.
REPRODUCTION_RTOL = 1e-8
GLOBAL_TOLERANCE = 1e-4
MINOS_TOLERANCE = 0.05
RISE_TOLERANCE = 0.05
AGREEMENT = 0.01


def scan_grid(best, half_width, lower, upper):
    """The coarse grid over the prior, the fine grid around the best fit, and the best fit itself."""
    count = int(round((upper - lower) / COARSE_STEP))
    coarse = lower + COARSE_STEP * np.arange(count + 1)
    fine = best + FINE_HALF_WIDTHS * half_width * np.linspace(-1.0, 1.0, FINE_POINTS)
    points = np.concatenate([coarse, fine[(fine >= lower) & (fine <= upper)], [best]])
    points = np.unique(np.round(points, 10))
    if not (np.isclose(points[0], lower) and np.isclose(points[-1], upper)):
        raise ValueError("scan grid does not span the alpha_iso prior")
    return points


def scan_order(grid, best):
    """(index, neighbour index) pairs, outward from the best fit on each side."""
    centre = int(np.argmin(np.abs(grid - best)))
    if not np.isclose(grid[centre], best, rtol=0, atol=1e-9):
        raise ValueError("the best fit is not a grid point")
    order = [(centre, None)]
    order += [(index, index - 1) for index in range(centre + 1, len(grid))]
    order += [(index, index + 1) for index in range(centre - 1, -1, -1)]
    return order


def inward_order(length, centre):
    """(index, outer neighbour index) pairs, inward from each end of the grid to the best fit."""
    order = [(index, index + 1) for index in range(length - 2, centre, -1)]
    order += [(index, index - 1) for index in range(1, centre)]
    return order


def crossing(alpha, curve, centre, level=1.0):
    """Lower and upper alpha where the curve first reaches ``level`` away from ``centre``."""
    result = []
    for step in (-1, 1):
        index, found = centre, None
        while 0 <= index + step < len(alpha):
            nxt = index + step
            if curve[nxt] >= level > curve[index]:
                weight = (level - curve[index]) / (curve[nxt] - curve[index])
                found = float(alpha[index] + weight * (alpha[nxt] - alpha[index]))
                break
            index = nxt
        result.append(found)
    return result


def rise_violations(curve, centre, tolerance=RISE_TOLERANCE):
    """Indices where the curve falls below its running maximum, moving away from ``centre``."""
    bad = []
    for indices in (range(centre + 1, len(curve)), range(centre - 1, -1, -1)):
        highest = curve[centre]
        for index in indices:
            if curve[index] < highest - tolerance:
                bad.append(index)
            highest = max(highest, curve[index])
    return sorted(bad)


def validate_record(record):
    """Refuse a record that a figure must not draw. Returns the rows by condition."""
    if record.get("producer_diff") != "" or not record.get("producer_commit"):
        raise ValueError("alpha profile record is not from a clean committed producer")
    if not record.get("checks_passed"):
        raise ValueError("alpha profile record failed its checks")
    rows = {row["condition"]: row for row in record["rows"]}
    if set(rows) != set(CONDITIONS) or len(rows) != len(record["rows"]):
        raise ValueError("alpha profile record does not hold each sample once")
    for row in rows.values():
        if (row["measurement_bin"], row["reconstruction_state"]) != (MEASUREMENT_BIN, STATE):
            raise ValueError("alpha profile row is not an LRG1 post-reconstruction sample")
        points = row["points"]
        alpha = np.asarray(points["qiso"], dtype=float)
        for name in ("delta_chi2", "minus2_delta_logposterior"):
            values = np.asarray(points[name], dtype=float)
            if values.shape != alpha.shape or not np.isfinite(values).all():
                raise ValueError(f"alpha profile {name} is not finite on its grid")
        if alpha.ndim != 1 or alpha.size < 3 or np.any(np.diff(alpha) <= 0):
            raise ValueError("alpha profile grid is not increasing")
    return rows


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _unit(fit_run, saved_selection, condition):
    """Rebuild one mean fit's likelihood and check it reproduces the saved best fit."""
    from pzbao import catalog, likelihood as route_likelihood, selection
    from pzbao.figures import data as readers
    from pzbao.figures.render_spherex_forecast import saved_selection as stand_in
    from pzbao.fitting import read_profiles
    from pzbao.run import load_run, stage_units

    run = load_run(fit_run)
    if saved_selection is not None:
        reader = stand_in(
            saved_selection, run["config"], catalog.build_mock_cosmology(run["config"])
        )
        selection.read_preparation = route_likelihood.read_preparation = reader
    metadata = run["metadata"]
    unit_id = f"{MEASUREMENT_BIN}--{condition}--{STATE}--mean"
    (unit,) = [
        unit
        for unit in stage_units(
            "fit",
            run["config"],
            metadata["workload"],
            inference_definition=metadata.get("inference_definition"),
        )
        if unit["unit_id"] == unit_id
    ]
    _, _, likelihood, _, _, covariance = route_likelihood._route_likelihood(
        run, unit, method="profiling"
    )
    directory = Path(fit_run) / "fit" / "units" / unit_id
    fit = json.loads((directory / "fit.json").read_text())
    identity = {key: metadata[key] for key in readers.IDENTITY}
    route = {
        key: unit[key] for key in ("tracer", "measurement_bin", "condition", "reconstruction_state")
    }
    if any(fit["identity"].get(key) != value for key, value in {**identity, **route}.items()):
        raise ValueError(f"{unit_id}: saved fit identity differs from the fit run")
    profiles = read_profiles(directory / "profiles.npy", identity=fit["identity"])["profiles"]
    point = {
        name: float(np.asarray(value))
        for name, value in profiles.bestfit.choice(input=True).items()
    }
    logposterior = float(np.asarray(likelihood(**point)))
    saved_logposterior = float(np.asarray(profiles.bestfit.logposterior).max())
    chi2 = _chi2(likelihood, covariance)
    if not (
        np.isclose(chi2, fit["chi2"], rtol=REPRODUCTION_RTOL, atol=0)
        and np.isclose(logposterior, saved_logposterior, rtol=REPRODUCTION_RTOL, atol=1e-10)
    ):
        raise ValueError(f"{unit_id}: rebuilt likelihood does not reproduce the saved best fit")
    interval = np.asarray(profiles.interval["qiso"], dtype=float).reshape(-1)
    saved = dict(
        unit_id=unit_id,
        identity=fit["identity"],
        inputs_sha256={name: _sha256(directory / name) for name in ("fit.json", "profiles.npy")},
        chi2_bao=fit["chi2"],
        chi2_smooth=fit["detection"]["chi2_smooth"],
        delta_chi2_detection=fit["detection"]["delta_chi2"],
        logposterior=saved_logposterior,
        bestfit=point,
        minos_qiso=interval.tolist(),
        minos_qiso_flags=fit["optimizer"]["intervals"]["qiso"],
        reproduction=dict(chi2=chi2, logposterior=logposterior),
    )
    return run["config"], likelihood, covariance, saved


def _chi2(likelihood, covariance):
    residual = np.asarray(likelihood.flatdata) - np.asarray(likelihood.flattheory)
    return float(residual @ np.linalg.solve(covariance, residual))


def _refit(likelihood, covariance, config, alpha, neighbours, count):
    """Best converged refit at fixed alpha_iso from reference, stratified and neighbour starts.

    ``count`` reference draws and as many alpha_AP strata; with ``count`` 0 only the neighbours.
    """
    from desilike.profilers import MinuitProfiler
    from pzbao.diagnostics.fitting import maximize_recorded

    likelihood.all_params["qiso"].update(fixed=True, value=float(alpha))
    seed = int(config["fitting"]["optimization"]["random_seed"])
    profiler = MinuitProfiler(likelihood, seed=seed)
    parameters = list(profiler.varied_params)
    names = [parameter.name for parameter in parameters]
    if "qiso" in names or "qap" not in names:
        raise ValueError("refit must hold alpha_iso fixed and vary alpha_AP")
    starts = []
    if count:
        reference = profiler._get_start(niterations=count)
        stratified = reference.copy()
        lower, upper = profiler.varied_params["qap"].prior.limits
        stratified[:, names.index("qap")] = (
            lower + (upper - lower) * (np.random.RandomState(seed).permutation(count) + 0.5) / count
        )
        starts = [
            {"origin": f"{kind}_{index}", "point": dict(zip(names, values.tolist()))}
            for kind, block in (("reference", reference), ("qap_stratum", stratified))
            for index, values in enumerate(block)
        ]
    for label, neighbour in neighbours:
        starts.append({"origin": label, "point": {name: neighbour[name] for name in names}})
    best = maximize_recorded(profiler, config, starts)
    point = {
        name: float(np.asarray(value)) for name, value in best.bestfit.choice(input=True).items()
    }
    logposterior = float(np.asarray(best.bestfit.logposterior).max())
    likelihood(**point)
    records = best.attrs["optimizer_starts"]
    agreeing = sum(
        1
        for record in records
        if record.get("converged")
        and record.get("logposterior") is not None
        and logposterior - record["logposterior"] < AGREEMENT
    )
    at_edge = [
        parameter.name
        for parameter in parameters
        if np.isfinite(parameter.prior.limits).all()
        and min(abs(point[parameter.name] - limit) for limit in parameter.prior.limits)
        < 1e-3 * np.ptp(parameter.prior.limits)
    ]
    return dict(
        point=point,
        logposterior=logposterior,
        chi2=_chi2(likelihood, covariance),
        converged_starts=sum(1 for record in records if record.get("converged")),
        agreeing_starts=agreeing,
        selected_origin=records[best.attrs["selected_start_index"]]["origin"],
        at_prior_edge=at_edge,
        starts=len(starts),
    )


def scan_condition(fit_run, saved_selection, condition):
    """The profile of one sample, with its reproduction record."""
    started = time.time()
    config, likelihood, covariance, saved = _unit(fit_run, saved_selection, condition)
    lower, upper = likelihood.all_params["qiso"].prior.limits
    best = saved["bestfit"]["qiso"]
    half_width = 0.5 * (saved["minos_qiso"][1] - saved["minos_qiso"][0])
    grid = scan_grid(best, half_width, lower, upper)
    results = [None] * len(grid)
    for index, neighbour in scan_order(grid, best):
        anchor = saved["bestfit"] if neighbour is None else results[neighbour]["point"]
        results[index] = _refit(
            likelihood, covariance, config, grid[index], [("neighbour", anchor)], STARTS
        )
        print(
            condition,
            f"{grid[index]:.4f}",
            f"{results[index]['chi2'] - saved['chi2_bao']:.3f}",
            f"{time.time() - started:.0f}s",
            flush=True,
        )
    centre = int(np.argmin(np.abs(grid - best)))
    curve = lambda: np.array([-2 * (r["logposterior"] - saved["logposterior"]) for r in results])
    rerun = rise_violations(curve(), centre)
    for index in rerun:
        neighbours = [
            (f"neighbour_{side}", results[side]["point"])
            for side in (index - 1, index + 1)
            if 0 <= side < len(grid)
        ]
        again = _refit(likelihood, covariance, config, grid[index], neighbours, RERUN_STARTS)
        if again["logposterior"] > results[index]["logposterior"]:
            results[index] = again

    def sweep(order, direction):
        kept = []
        for index, neighbour in order:
            again = _refit(
                likelihood,
                covariance,
                config,
                grid[index],
                [(f"{direction}_sweep", results[neighbour]["point"])],
                0,
            )
            previous = results[index]
            if again["logposterior"] > previous["logposterior"] + AGREEMENT:
                # Every earlier start ended more than AGREEMENT below the kept optimum.
                again.update(
                    starts=previous["starts"] + again["starts"],
                    converged_starts=previous["converged_starts"] + again["converged_starts"],
                )
                results[index] = again
                kept.append(index)
                print(
                    condition,
                    f"{grid[index]:.4f}",
                    f"{again['chi2'] - saved['chi2_bao']:.3f}",
                    f"{direction} sweep",
                    flush=True,
                )
        return kept

    sweeps = []
    for _ in range(MAX_SWEEP_CYCLES):
        kept = sweep(inward_order(len(grid), centre), "inward")
        kept += sweep(scan_order(grid, best)[1:], "outward")
        sweeps.append(sorted(set(kept)))
        if not kept:
            break
    remaining = rise_violations(curve(), centre)
    names = [name for name in saved["bestfit"] if name != "qiso"]
    points = dict(
        qiso=grid.tolist(),
        delta_chi2=[r["chi2"] - saved["chi2_bao"] for r in results],
        minus2_delta_logposterior=curve().tolist(),
        **{name: [r["point"][name] for r in results] for name in names},
        **{
            key: [r[key] for r in results]
            for key in (
                "converged_starts",
                "agreeing_starts",
                "starts",
                "selected_origin",
                "at_prior_edge",
            )
        },
    )
    return dict(
        measurement_bin=MEASUREMENT_BIN,
        condition=condition,
        reconstruction_state=STATE,
        **saved,
        points=points,
        rerun_indices=rerun,
        sweep_cycles=sweeps,
        sweeps_converged=not sweeps[-1],
        remaining_rise_violations=remaining,
        rise_violations_delta_chi2=rise_violations(np.asarray(points["delta_chi2"]), centre),
        seconds=time.time() - started,
    )


def checks(row, detection):
    """The record's checks for one sample (the reproduction check runs before any point)."""
    alpha = np.asarray(row["points"]["qiso"])
    curve = np.asarray(row["points"]["minus2_delta_logposterior"])
    centre = int(np.argmin(np.abs(alpha - row["bestfit"]["qiso"])))
    lower, upper = crossing(alpha, curve, centre)
    flags = row["minos_qiso_flags"]
    minos_valid = bool(flags["is_valid"]) and not flags["railed"]
    half_width = 0.5 * (row["minos_qiso"][1] - row["minos_qiso"][0])
    best = row["bestfit"]["qiso"]
    minos = (
        None
        if not minos_valid
        else lower is not None
        and upper is not None
        and abs(lower - (best + row["minos_qiso"][0])) <= MINOS_TOLERANCE * half_width
        and abs(upper - (best + row["minos_qiso"][1])) <= MINOS_TOLERANCE * half_width
    )
    return dict(
        no_point_above_saved_optimum=bool(curve.min() >= -2 * GLOBAL_TOLERANCE),
        minos_crossings=[lower, upper],
        minos_agrees=minos,
        detection_matches_saved=bool(
            np.isclose(row["delta_chi2_detection"], detection, rtol=1e-12)
        ),
        largest_difference_delta_chi2_vs_logposterior=float(
            np.max(np.abs(np.asarray(row["points"]["delta_chi2"]) - curve))
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-run", type=Path, required=True)
    parser.add_argument("--saved-selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=len(CONDITIONS))
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    args = parser.parse_args()
    failed = args.output.with_suffix(".failed.json")
    if args.output.exists() or failed.exists():
        parser.error("Output exists; preserve it and choose a new path")
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    from pzbao.figures import data as readers

    def diff():
        return subprocess.check_output(
            ["git", "status", "--porcelain", "--", "pzbao"], cwd=repo, text=True
        )

    if diff():
        parser.error("The producer's pzbao/ is not clean; commit before running")
    started = datetime.now(timezone.utc).isoformat()
    fit_run = args.fit_run.resolve()
    selection = None if args.saved_selection is None else args.saved_selection.resolve()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        rows = list(
            pool.map(
                scan_condition,
                *zip(*[(fit_run, selection, condition) for condition in args.conditions]),
            )
        )
    detection = {
        row["condition"]: row["delta_chi2"]
        for row in json.loads((repo / "paper/figures/source/baseline/detection.json").read_text())
    }
    for row in rows:
        label = "desi_baseline" if row["condition"] == "native" else row["condition"]
        row["checks"] = checks(row, detection[label])
    passed = set(args.conditions) == set(CONDITIONS) and all(
        row["checks"]["no_point_above_saved_optimum"]
        and row["sweeps_converged"]
        and row["checks"]["minos_agrees"] is not False
        and row["checks"]["detection_matches_saved"]
        for row in rows
    )
    record = dict(
        started_utc=started,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        producer_checkout=str(repo),
        producer_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip(),
        producer_diff=diff(),
        fit_run=str(fit_run),
        selection_source=(
            "the measurement run's selection records"
            if selection is None
            else f"saved baseline rows under {selection} (render_spherex_forecast.saved_selection)"
        ),
        method=(
            "at each fixed alpha_iso every other parameter of the mean-data-vector fit is refitted "
            "(log-posterior objective, broadband solved at its best fit); delta_chi2 is the data "
            "chi-square of the refit minus that of the saved best fit"
        ),
        grid=dict(
            coarse_step=COARSE_STEP, fine_points=FINE_POINTS, fine_half_widths=FINE_HALF_WIDTHS
        ),
        starts=dict(
            reference=STARTS,
            qap_strata=STARTS,
            neighbour=1,
            rerun_each=RERUN_STARTS,
            sweep="one start from the neighbour's optimum, inward then outward, per cycle",
            max_sweep_cycles=MAX_SWEEP_CYCLES,
        ),
        tolerances=dict(
            reproduction_rtol=REPRODUCTION_RTOL,
            global_optimum=GLOBAL_TOLERANCE,
            minos=MINOS_TOLERANCE,
            rise=RISE_TOLERANCE,
            agreement=AGREEMENT,
        ),
        checks_passed=False,
        rows=rows,
        scientific_acceptance="Not established by this scan",
    )
    record["checks_passed"] = bool(passed and record["producer_diff"] == "")
    destination = args.output if record["checks_passed"] else failed
    destination.parent.mkdir(parents=True, exist_ok=True)
    readers.write_json(destination, record)
    print("Alpha profile record:", destination, flush=True)
    if not record["checks_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
