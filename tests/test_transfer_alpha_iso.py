"""The alpha_iso-only refits of the cross-sigma_z sample figure: routes, stand-ins, refusal."""

import copy
import json

import pytest

from pzbao.figures import data
from pzbao.figures import render_transfer_alpha_iso as producer

SELF, CROSS = "/runs/unified-fit-v3--self--R25", "/runs/unified-fit-v3--sigma_0.003--R25"


def test_routes_are_every_mean_fit_the_figure_draws_once():
    work = producer.routes(SELF, CROSS)
    assert len(work) == 3 * len(data.BINS) * 2
    keys = {(kind, name, target) for kind, _, name, target, _ in work}
    assert len(keys) == len(work)
    # Pre-reconstruction and self-reconstruction come from the self run, cross from the source run.
    for kind, run, _, target, state in work:
        assert target in ("sigma_0.01", "sigma_0.03")
        assert run == (CROSS if kind == "cross" else SELF)
        assert state == ("prereconstruction" if kind == "pre" else "postreconstruction")


def _saved(source_class, target):
    inputs = dict(z_eff=0.70, growth_rate=0.82, numerator=3.0e7, denominator=4.3e7)
    return dict(
        z_eff=0.7003,
        attained_density_h3_mpc3=1.275e-4,
        reconstruction_inputs=dict(
            inputs,
            source_class=source_class,
            target_class=target,
            **({} if source_class != target else {"z_eff": 0.7003}),
        ),
    )


@pytest.mark.parametrize("source_class", ["sigma_0.003", "sigma_0.01"])
def test_saved_preparation_holds_the_redshifts_and_density_the_likelihood_reads(source_class):
    config = {"measurement": {"reconstruction": {"transfer_run": {}, "scope": "parent"}}}
    saved = _saved(source_class, "sigma_0.01")
    preparation = producer.saved_preparation(saved, "sigma_0.01", "LRG2", config)
    effective = preparation["effective_redshifts"]
    assert effective["sigma_0.01"]["LRG2"]["z_eff"] == saved["z_eff"]
    # The reconstruction redshift of the source class, per bin for a transfer run.
    assert effective[source_class]["LRG2"]["growth_rate"] == 0.82
    groups = preparation["conditions"]["sigma_0.01"]
    density = sum(groups[c]["counts"]["LRG2"] for c in ("NGC", "SGC")) / sum(
        groups[c]["volumes_mpc_h3"]["LRG2"] for c in ("NGC", "SGC")
    )
    assert density == pytest.approx(saved["attained_density_h3_mpc3"], rel=1e-15)


def test_saved_preparation_refuses_a_self_route_with_two_redshifts():
    config = {"measurement": {"reconstruction": {"transfer_run": {}, "scope": "parent"}}}
    saved = _saved("sigma_0.01", "sigma_0.01")
    saved["reconstruction_inputs"]["z_eff"] = 0.69
    with pytest.raises(ValueError, match="redshifts differ"):
        producer.saved_preparation(saved, "sigma_0.01", "LRG2", config)


def _record():
    states = {kind: state for kind, _, state in producer.ARMS}
    fits = [
        dict(
            row=dict(
                source_kind=kind,
                measurement_bin=name,
                condition=target,
                reconstruction_state=states[kind],
                parameter="qiso",
                status="complete",
                fixed_parameters={"qap": 1.0},
                value=1.0,
                minos_bounds=[0.99, 1.01],
                half_width=0.01,
                usable=True,
            )
        )
        for kind, _, name, target, _ in producer.routes(SELF, CROSS)
    ]
    return dict(
        producer_commit="abc",
        producer_diff="",
        checks_passed=True,
        fixed_parameters={"qap": 1.0},
        self_run=SELF,
        cross_run=CROSS,
        fits=fits,
    )


def test_validate_record_returns_the_rows_of_a_checked_record():
    rows = producer.validate_record(_record(), self_run=SELF, cross_run=CROSS)
    assert len(rows) == 30 and all(row["parameter"] == "qiso" for row in rows)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r.update(producer_diff=" M pzbao/x.py"), "clean committed producer"),
        (lambda r: r.update(producer_commit=None), "clean committed producer"),
        (lambda r: r.update(checks_passed=False), "failed its checks"),
        (lambda r: r.update(fixed_parameters={}), "does not fix alpha_AP"),
        (lambda r: r["fits"].pop(), "each route of the figure once"),
        (lambda r: r["fits"].append(copy.deepcopy(r["fits"][0])), "each route of the figure once"),
        (lambda r: r["fits"][0]["row"].update(fixed_parameters={}), "alpha_AP = 1"),
        (lambda r: r["fits"][0]["row"].update(parameter="qap"), "alpha_AP = 1"),
        (lambda r: r["fits"][0]["row"].update(status="missing"), "alpha_AP = 1"),
        (lambda r: r["fits"][0]["row"].update(reconstruction_state="x"), "alpha_AP = 1"),
    ],
)
def test_validate_record_refuses_a_record_the_figure_must_not_draw(change, message):
    record = _record()
    change(record)
    with pytest.raises(ValueError, match=message):
        producer.validate_record(record)


def test_saved_reader_refuses_a_record_from_other_fit_runs(tmp_path):
    path = tmp_path / "transfer-alpha-iso.json"
    path.write_text(json.dumps(_record()))
    assert len(data.saved_transfer_alpha_iso(path, self_run=SELF, cross_run=CROSS)) == 30
    with pytest.raises(ValueError, match="another self run"):
        data.saved_transfer_alpha_iso(path, self_run="/runs/other", cross_run=CROSS)
    with pytest.raises(ValueError, match="another cross run"):
        data.saved_transfer_alpha_iso(path, self_run=SELF, cross_run="/runs/other")
