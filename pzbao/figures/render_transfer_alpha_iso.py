"""Fits of alpha_iso alone, with alpha_AP fixed at 1, for the cross-sigma_z sample figure.

The cross-sigma_z sample figure (fig_robustness_transfer) compares alpha_iso of the sigma_0 = 0.01
and 0.03 target classes from self-reconstruction, cross-sigma_z sample reconstruction and the
pre-reconstruction fit, each fitted to the mean data vector at 25 Mpc/h. In the published fits
alpha_AP reaches a prior bound for these targets and truncates the alpha_iso interval. This script
refits each of these mean data vectors with alpha_AP fixed at its true value of 1 and every other
choice of the published fit unchanged (monopole and quadrupole, covariance, priors, damping,
broadband and optimizer starts), and saves the Minos interval of alpha_iso from the fitter's own
profiling routine (chosen 2026-11-30).

The likelihood is rebuilt by the current code from each fit run's snapshot and must reproduce the
saved best fit (chi-square, log-posterior and damping prior) before the refit. The transfer
measurement runs no longer hold their selection records, so the preparation and the source-target
damping context are taken from the saved fit record of the same route, which the reproduction
check confirms. Run from a clean checkout; it
writes nothing but the output file, or ``<output>.failed.json`` when a check fails.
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
import tempfile
import time
from unittest import mock

import numpy as np

TARGETS = ("sigma_0.01", "sigma_0.03")
#: (row kind, fit run, reconstruction state): the pre-reconstruction fit and self-reconstruction
#: come from the self run, cross-sigma_z sample reconstruction from the source-class run.
ARMS = (
    ("pre", "self", "prereconstruction"),
    ("self", "self", "postreconstruction"),
    ("cross", "cross", "postreconstruction"),
)
FIXED = {"qap": 1.0}
#: The isotropic mode of the fitter, whose interval parameters are alpha_iso alone.
AP_MODE = "qiso"
REPRODUCTION_RTOL = 1e-8
#: Fixing alpha_AP cannot raise the optimum of the log-posterior above that of the free fit
#: beyond the optimizer's convergence. Migrad stops when its estimated distance to the minimum
#: of chi2 = -2 ln posterior is below 0.002 tol errordef (iminuit's default tol 0.1; desilike
#: sets errordef 1), and on flat directions the true distance can exceed that estimate (a
#: published BGS1 fit at sigma_0 = 0.03 lies 2.6e-4 in chi2 above the alpha_AP = 1 optimum).
#: The check allows ten times that distance, in ln posterior.
MIGRAD_EDM_MAX_CHI2 = 0.002 * 0.1 * 1.0
OPTIMUM_TOLERANCE = 10 * MIGRAD_EDM_MAX_CHI2 / 2


def routes(self_run, cross_run):
    """(kind, fit run, measurement bin, target class, state) of every mean fit the figure draws."""
    from pzbao.figures.data import BINS

    runs = {"self": str(self_run), "cross": str(cross_run)}
    return [
        (kind, runs[run], name, target, state)
        for kind, run, state in ARMS
        for target in TARGETS
        for name in BINS
    ]


def saved_preparation(saved, condition, measurement_bin, config):
    """The preparation fields the likelihood reads, from the saved fit record of the route.

    The fit reads its effective redshift, the reconstruction redshift of its source class and
    the number density, which is counts over volumes summed over both caps.
    """
    from pzbao.config import per_bin_reconstruction

    inputs = saved["reconstruction_inputs"]
    source = inputs.get("source_class", condition)
    key = measurement_bin if per_bin_reconstruction(config) else "parent"
    source_entry = {k: inputs[k] for k in ("z_eff", "growth_rate", "numerator", "denominator")}
    effective = {condition: {measurement_bin: {"z_eff": saved["z_eff"]}}}
    if source == condition and key == measurement_bin:
        if source_entry["z_eff"] != saved["z_eff"]:
            raise ValueError("self-route reconstruction and fitting redshifts differ")
        effective[condition][measurement_bin] = source_entry
    else:
        effective.setdefault(source, {})[key] = source_entry
    density = saved["attained_density_h3_mpc3"]
    caps = {
        cap: {"counts": {measurement_bin: density / 2}, "volumes_mpc_h3": {measurement_bin: 0.5}}
        for cap in ("NGC", "SGC")
    }
    return {"effective_redshifts": effective, "conditions": {condition: caps}}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _chi2(likelihood, covariance):
    residual = np.asarray(likelihood.flatdata) - np.asarray(likelihood.flattheory)
    return float(residual @ np.linalg.solve(covariance, residual))


def _point(profiles):
    return {
        name: float(np.asarray(value))
        for name, value in profiles.bestfit.choice(input=True).items()
    }


def fit_route(kind, fit_run, measurement_bin, condition, state):
    """Reproduce the published mean fit of one route, then refit it with alpha_AP fixed at 1."""
    from pzbao import likelihood as route_likelihood, selection, theory
    from pzbao.figures import data as readers
    from pzbao.fitting import read_profiles, run_profiling
    from pzbao.run import load_run, stage_units

    started = time.time()
    run = load_run(fit_run)
    config, metadata = run["config"], run["metadata"]
    (unit,) = [
        unit
        for unit in stage_units(
            "fit",
            config,
            metadata["workload"],
            inference_definition=metadata.get("inference_definition"),
        )
        if (
            unit["measurement_bin"],
            unit["condition"],
            unit["reconstruction_state"],
            unit["realization_id"],
        )
        == (measurement_bin, condition, state, None)
    ]
    directory = Path(fit_run) / "fit" / "units" / unit["unit_id"]
    saved = json.loads((directory / "fit.json").read_text())
    route = {key: unit[key] for key in readers._ROUTE_KEYS}
    identity = {**{key: metadata[key] for key in readers.IDENTITY}, **route}
    if any(saved["identity"].get(key) != value for key, value in identity.items()):
        raise ValueError(f"{unit['unit_id']}: saved fit identity differs from the fit run")
    context = saved["reconstruction_inputs"].get("source_target_context")
    with (
        mock.patch.object(
            selection,
            "read_preparation",
            lambda *args: saved_preparation(saved, condition, measurement_bin, config),
        ),
        mock.patch.object(theory, "transfer_damping_context", lambda *args, **kwargs: context),
    ):
        _, _, likelihood, details, _, covariance = route_likelihood._route_likelihood(
            run, unit, method="profiling"
        )
    if details["ap_mode"] != saved["ap_mode"]:
        raise ValueError(f"{unit['unit_id']}: rebuilt AP mode differs from the saved fit")

    free = read_profiles(directory / "profiles.npy", identity=saved["identity"])["profiles"]
    logposterior = float(np.asarray(likelihood(**_point(free))))
    free_logposterior = float(np.asarray(free.bestfit.logposterior).max())
    chi2 = _chi2(likelihood, covariance)
    prior = json.loads(json.dumps(details["damping_prior"])) == saved["damping_prior"]
    reproduction = dict(
        chi2=chi2,
        saved_chi2=saved["chi2"],
        logposterior=logposterior,
        saved_logposterior=free_logposterior,
        damping_prior_identical=prior,
        passed=bool(
            prior
            and np.isclose(chi2, saved["chi2"], rtol=REPRODUCTION_RTOL, atol=0)
            and np.isclose(logposterior, free_logposterior, rtol=REPRODUCTION_RTOL, atol=1e-10)
        ),
    )
    if not reproduction["passed"]:
        raise ValueError(f"{unit['unit_id']}: rebuilt likelihood does not reproduce the saved fit")

    route_likelihood._fix_parameters(likelihood, FIXED)
    fit_identity = {**identity, "realization_id": None}
    with tempfile.TemporaryDirectory() as scratch:
        paths = {
            "profiles": str(Path(scratch) / "profiles.npy"),
            "statistics": str(Path(scratch) / "statistics.txt"),
        }
        optimization = run_profiling(
            likelihood, paths, config, ap_mode=AP_MODE, identity=fit_identity
        )
        decoded = read_profiles(paths["profiles"], identity=fit_identity)
    parameters = {p["basename"]: p for p in decoded["parameters"]}
    fixed = parameters.get("qap", {})
    point = _point(decoded["profiles"])
    likelihood(**point)
    fixed_logposterior = float(np.asarray(decoded["profiles"].bestfit.logposterior).max())
    row = dict(
        **route,
        realization_id=None,
        parameter="qiso",
        variant=kind,
        source_kind=kind,
        status="complete",
        source=str(directory / "fit.json"),
        fixed_parameters=dict(FIXED),
        **readers.interval(parameters["qiso"], decoded["maximization"]),
    )
    return dict(
        row=row,
        unit_id=unit["unit_id"],
        fit_run=str(fit_run),
        inputs_sha256={name: _sha256(directory / name) for name in ("fit.json", "profiles.npy")},
        reproduction=reproduction,
        qap_fixed_at_one=bool(fixed.get("fixed") and fixed.get("value") == FIXED["qap"]),
        bestfit={name: point[name] for name in likelihood.varied_params.names()},
        chi2=_chi2(likelihood, covariance),
        free_chi2=saved["chi2"],
        logposterior=fixed_logposterior,
        free_logposterior=free_logposterior,
        optimum_not_above_free=bool(fixed_logposterior <= free_logposterior + OPTIMUM_TOLERANCE),
        free_qiso_bounds=next(
            p["minos_bounds"] for p in saved["parameters"] if p["basename"] == "qiso"
        ),
        optimizer={key: optimization[key] for key in ("maximization", "intervals")},
        seconds=time.time() - started,
    )


def validate_record(record, *, self_run=None, cross_run=None):
    """Refuse a record that the figure must not draw. Returns the figure rows.

    The record must come from a clean committed producer, pass its checks, hold every route of
    the figure once with alpha_AP fixed at 1, and, when given, come from these two fit runs.
    """
    from pzbao.figures.data import BINS

    if record.get("producer_diff") != "" or not record.get("producer_commit"):
        raise ValueError("alpha_iso-only record is not from a clean committed producer")
    if not record.get("checks_passed"):
        raise ValueError("alpha_iso-only record failed its checks")
    if record.get("fixed_parameters") != FIXED:
        raise ValueError("alpha_iso-only record does not fix alpha_AP at 1")
    for name, run in (("self_run", self_run), ("cross_run", cross_run)):
        if run is not None and record.get(name) != str(run):
            raise ValueError(f"alpha_iso-only record comes from another {name.replace('_', ' ')}")
    rows = [fit["row"] for fit in record["fits"]]
    states = {kind: state for kind, _, state in ARMS}
    keys = [(r["source_kind"], r["measurement_bin"], r["condition"]) for r in rows]
    expected = {(kind, name, target) for kind in states for target in TARGETS for name in BINS}
    if len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError("alpha_iso-only record does not hold each route of the figure once")
    for r in rows:
        if (
            r["parameter"] != "qiso"
            or r["status"] != "complete"
            or r["fixed_parameters"] != FIXED
            or r["reconstruction_state"] != states[r["source_kind"]]
        ):
            raise ValueError("alpha_iso-only row is not a complete alpha_iso fit at alpha_AP = 1")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-run", type=Path, required=True)
    parser.add_argument("--cross-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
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
    os.environ.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1"
    )
    started = datetime.now(timezone.utc).isoformat()
    self_run, cross_run = args.self_run.resolve(), args.cross_run.resolve()
    work = routes(self_run, cross_run)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        fits = list(pool.map(fit_route, *zip(*work)))
    keys = [
        (f["row"]["source_kind"], f["row"]["measurement_bin"], f["row"]["condition"]) for f in fits
    ]
    passed = len(set(keys)) == len(work) and all(
        f["reproduction"]["passed"] and f["qap_fixed_at_one"] and f["optimum_not_above_free"]
        for f in fits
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
        self_run=str(self_run),
        cross_run=str(cross_run),
        fixed_parameters=dict(FIXED),
        method=(
            "each published mean-data-vector fit is rebuilt, checked against its saved best fit, "
            "and refitted with alpha_AP fixed at 1 and every other choice unchanged; the "
            "alpha_iso interval is the Minos interval of the fitter's own profiling routine"
        ),
        selection_source=(
            "the saved fit record of each route (effective redshifts, density and source-target "
            "context), because the measurement runs no longer hold their selection records"
        ),
        tolerances=dict(reproduction_rtol=REPRODUCTION_RTOL, optimum=OPTIMUM_TOLERANCE),
        checks_passed=False,
        fits=fits,
        scientific_acceptance="Not established by these fits",
    )
    record["checks_passed"] = bool(passed and record["producer_diff"] == "")
    destination = args.output if record["checks_passed"] else failed
    destination.parent.mkdir(parents=True, exist_ok=True)
    readers.write_json(destination, record)
    print("alpha_iso-only record:", destination, flush=True)
    if not record["checks_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
