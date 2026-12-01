"""Redraw baseline paper figures from the rows an earlier baseline render saved.

render_baseline.py reads the per-bin runs and writes the rows each figure draws to
paper/figures/source/baseline/. For the figures whose rows are complete there (the survey
landscape, the correlation functions, the joint FoM bars, the distance ratios, the paired reconstruction gains, the
literature comparison, the photo-z response, the radial selection n(z) and the gain against
density), this script runs the baseline notebook with no run inputs and those rows injected, so a
change of figure design needs neither the runs nor their storage. It also converts the authored
analysis schematic, paper/figures/source/fig_pipeline.svg, as the export cell does. Figures drawn
from posterior draws (post1d, post2d) cannot be redrawn this way: the draws are not saved.

``--spherex-forecast`` first replaces the SPHEREx predictions of the saved literature rows by
those of a record of render_spherex_forecast.py, as the full render would form them.
``--reform-paired-gains`` first re-forms the paired-gain rows from the saved per-realization
profile rows and joint records, as the full render would form them. ``--reform-joint`` first
re-forms the joint records themselves (published exclusion rule) and every row formed from them.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

# Figure name -> saved tables it is drawn from.
REPLOT_FIGURES = {
    "fig_survey_landscape": ("survey-veff",),
    "fig_cf": ("correlation", "detection", "alpha-profile"),
    "fig_fom_2d": ("fom-values", "fom-joint"),
    "fig_distance_ratios": ("distance-ratios",),
    "fig_recon_quality": ("profile-diagnostics",),
    "fig_literature_comparison": ("literature-comparison",),
    "fig_los_damping": ("los-damping",),
    "fig_nz": ("density", "survey-window"),
    # The matched-density tables are saved beside the baseline rows by their own producers.
    "fig_gain_density": (
        "posterior-summary",
        "precision-values",
        "../robustness/density",
        "../appendix/matched-density-posterior",
    ),
}
SKIPPED_CELLS = ("native-run", "power")
#: The analysis schematic, authored as ``source/<PIPELINE>.svg`` and converted alongside.
PIPELINE = "fig_pipeline"


def apply_spherex_forecast(table, forecast):
    """The saved literature rows with their SPHEREx predictions taken from a forecast record.

    Class rows take the record's prediction; combined rows take the record's combined forecast
    of SPHEREx samples 1-3 as disjoint classes (its joint_rows), as the literature-comparison
    cell of the baseline notebook does on a full render; a record without combined forecasts
    leaves them empty. Nothing else in the rows changes.
    """
    predictions = {
        (row["measurement_bin"], row["condition"], row["reconstruction_state"]): row["prediction"]
        for row in forecast["rows"]
        if row.get("prediction") is not None
    }
    combined = {
        (row["route"]["measurement_bin"], row["route"]["reconstruction_state"]): row["prediction"]
        for row in forecast.get("joint_rows") or []
    }
    states = dict(prerecon="prereconstruction", postrecon="postreconstruction")

    def width(prediction):
        if prediction is None:
            return None
        return dict(sigma=float(prediction["sigma_qiso"]), kind=prediction["kind"])

    table = json.loads(json.dumps(table))
    for row in table["current"] + table["joint_by_bin"]:
        if row.get("status", "available") != "available":
            continue
        name = row["measurement_bin"]
        for short, state in states.items():
            if row["condition"] == "joint":
                row[short]["spherex_prediction"] = width(combined.get((name, state)))
            else:
                row[short]["spherex_prediction"] = width(
                    predictions.get((name, row["condition"], state))
                )
    return table


def reform_joint_rows(repo, paper, forecast_path):
    """Re-form the joint records and every table formed from them, from the saved rows.

    The joint records come from the saved posterior records and per-realization profiles
    (data.joint_rows_from_saved, with the published exclusion rule); the FoM pairs, distance
    ratios and literature rows are then formed by the baseline notebook's own functions, as a
    full render forms them, and the paired gains as --reform-paired-gains does. Returns the
    tables by saved name.
    """
    from pzbao.figures import data as readers

    source = paper / "figures" / "source" / "baseline"
    saved = {
        name: json.loads((source / f"{name}.json").read_text())
        for name in ("posterior-records", "profile-diagnostics", "effective-redshifts")
    }
    joint = readers.joint_rows_from_saved(
        saved["posterior-records"],
        saved["profile-diagnostics"],
        seed=readers.joint_bootstrap_seed(),
    )
    profiles = readers.profiles_from_diagnostic_rows(saved["profile-diagnostics"])
    namespace = draw_from_saved_rows(repo, paper)
    namespace["spherex_forecast_choice"] = forecast_path
    namespace["supporting_tables"] = {}
    namespace["distance_ratio_figure"](joint, saved["effective-redshifts"])
    return {
        "joint-constraint": joint,
        "fom-joint": namespace["joint_fom_pairs"](joint),
        "distance-ratios": namespace["supporting_tables"]["distance-ratios"],
        "literature-comparison": dict(
            namespace["literature_comparison_table"](profiles, joint),
            spherex_forecast=None if forecast_path is None else str(forecast_path),
        ),
        "paired-gains": readers.paired_gain_rows(profiles, joint),
    }


def draw_from_saved_rows(repo, paper):
    """Execute the baseline notebook with the saved rows injected; return its namespace."""
    source = paper / "figures" / "source" / "baseline"
    rows = {
        name: json.loads((source / f"{name}.json").read_text())
        for tables in REPLOT_FIGURES.values()
        for name in tables
    }
    notebook_path = repo / "pzbao/figures/baseline.ipynb"
    notebook = json.loads(notebook_path.read_text())
    # The same cell sequence as render_baseline.py, so every producer sees the plotting state of
    # a full render; without run inputs only the saved-rows branches draw.
    namespace = dict(
        baseline_report_choice=None,
        fit_run_choice=None,
        selection_run_choice=None,
        spherex_forecast_choice=None,
        figure_output_choice=None,
        paper_dir_choice=paper,
        saved_baseline_rows=rows,
    )
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code" or cell["id"] in SKIPPED_CELLS:
                continue
            exec(
                compile("".join(cell["source"]), f"{notebook_path}:{cell['id']}", "exec"), namespace
            )
    finally:
        os.chdir(cwd)
    missing = set(REPLOT_FIGURES) - set(namespace["figures"])
    if missing:
        raise ValueError("Baseline figures were not drawn: " + ", ".join(sorted(missing)))
    return namespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", type=Path)
    parser.add_argument("--build-name", required=True)
    parser.add_argument(
        "--spherex-forecast",
        type=Path,
        help="record of render_spherex_forecast.py whose predictions replace those of the saved "
        "literature rows before the redraw",
    )
    parser.add_argument(
        "--reform-joint",
        action="store_true",
        help="re-form the joint records (published exclusion rule) and the FoM, distance-ratio, "
        "literature and paired-gain rows formed from them, from the saved posterior records and "
        "profile-diagnostic rows, before the redraw; with --spherex-forecast the literature rows "
        "take that record's predictions",
    )
    parser.add_argument(
        "--reform-paired-gains",
        action="store_true",
        help="re-form the paired-gain rows from the saved profile-diagnostic rows and joint "
        "records before the redraw",
    )
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    paper = (args.paper_dir or repo / "paper").resolve()
    if not (paper / "figures").is_dir():
        parser.error("Paper destination must contain the figures directory")
    if Path(args.build_name).name != args.build_name or args.build_name in (".", ".."):
        parser.error("Build name must be a single directory name")
    destination = paper / "figures"
    source = destination / "source" / "baseline"
    build = paper / "build" / args.build_name
    if build.exists():
        parser.error("Build already exists; preserve it and choose a new build name")
    sys.path.insert(0, str(repo))
    from pzbao.figures import data as readers
    from pzbao.figures.style import render_pipeline_svg, save_paper_figure

    os.environ.update(MPLBACKEND="Agg")
    build.mkdir(parents=True)
    started = datetime.now(timezone.utc).isoformat()
    if args.reform_joint:
        forecast_path = None if args.spherex_forecast is None else args.spherex_forecast.resolve()
        if forecast_path is None:
            forecast_path = json.loads((source / "literature-comparison.json").read_text())[
                "spherex_forecast"
            ]
        for name, table in reform_joint_rows(repo, paper, forecast_path).items():
            readers.write_json(source / f"{name}.json", table)
    elif args.spherex_forecast is not None:
        forecast_path = args.spherex_forecast.resolve()
        table = apply_spherex_forecast(
            json.loads((source / "literature-comparison.json").read_text()),
            json.loads(forecast_path.read_text()),
        )
        table["spherex_forecast"] = str(forecast_path)
        readers.write_json(source / "literature-comparison.json", table)
    if args.reform_paired_gains:
        readers.write_json(
            source / "paired-gains.json",
            readers.paired_gain_rows(
                readers.profiles_from_diagnostic_rows(
                    json.loads((source / "profile-diagnostics.json").read_text())
                ),
                json.loads((source / "joint-constraint.json").read_text()),
            ),
        )
    namespace = draw_from_saved_rows(repo, paper)
    for name in REPLOT_FIGURES:
        # The export cell's writer, so a redraw of unchanged rows reproduces the render.
        save_paper_figure(namespace["figures"][name], destination, name)
    # The authored schematic, converted as the export cell converts it.
    render_pipeline_svg(destination / "source" / f"{PIPELINE}.svg", destination, PIPELINE)
    render = json.loads((source / "provenance.json").read_text())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    record = dict(
        started_utc=started,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        renderer_checkout=str(repo),
        renderer_commit=commit,
        renderer_diff=subprocess.check_output(
            ["git", "diff", "--", "pzbao/figures"], cwd=repo, text=True
        ),
        method="redrawn from the saved rows of the source render",
        spherex_forecast=(
            None if args.spherex_forecast is None else str(args.spherex_forecast.resolve())
        ),
        paired_gains_reformed=bool(args.reform_paired_gains or args.reform_joint),
        joint_reformed=bool(args.reform_joint),
        source_render={
            key: render.get(key)
            for key in (
                "observed_utc",
                "baseline_report",
                "selection_run",
                "measurement_identity",
                "renderer_commit",
            )
        },
        figures={
            **{
                name: [f"{table}.json" for table in tables]
                for name, tables in REPLOT_FIGURES.items()
            },
            PIPELINE: [f"../{PIPELINE}.svg"],
        },
        visual_review="Pending",
        scientific_acceptance="Not established by this rendering",
    )
    readers.write_json(source / "replot-provenance.json", record)
    (build / "complete.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Baseline figures redrawn for visual review:", destination, flush=True)


if __name__ == "__main__":
    main()
