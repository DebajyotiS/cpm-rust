"""Networks, fields, SBML import and stepping, through the Python API."""

from pathlib import Path

import cpm
import numpy as np
import pytest

DATA = Path(__file__).parent / "data"
STILL = {"divides": 0}


def test_a_boolean_network_switches_type():
    net = cpm.BooleanNetwork(
        "Node S { rate_up = 1; rate_down = 0; }",
        "S.istate = 0;",
        time_per_mcs=0.01,
        outputs=[("S", cpm.Output("become:b"))],
    )
    tissue = cpm.Tissue(types={"a": STILL, "b": STILL}, networks={"a": net, "b": net})
    run = cpm.grow((100, 100), seed=2, tissue=tissue, max_cells=1, tail_mcs=1500)
    assert run.final.type_index.tolist() == [1]
    assert run.final.node("S").tolist() == [True]


def test_contact_with_a_type_can_trigger_death():
    def dying(with_network: bool) -> bool:
        net = cpm.BooleanNetwork(
            "Node Touch { rate_up = 0; rate_down = 0; } Node Apoptosis { logic = Touch; }",
            "Touch.istate = 0; Apoptosis.istate = 0;",
            time_per_mcs=0.05,
            inputs={"Touch": cpm.Input("contact:b", above=0)},
            outputs=[("Apoptosis", cpm.Output("die"))],
        )
        tissue = cpm.Tissue(
            types={"a": STILL, "b": STILL},
            founders={"a": 1, "b": 1},
            adhesion={("a", "b"): 1.0},
            networks={"a": net} if with_network else {},
        )
        run = cpm.grow((100, 100), seed=3, tissue=tissue, max_cells=2, tail_mcs=300)
        final = run.final
        a = final.type_index == 0
        return bool(final.is_dying[a].any()) or final.count("a") == 0

    assert dying(True)
    assert not dying(False)


def test_an_ode_reads_a_field_and_times_a_death():
    def dying_at(mcs: int) -> tuple[bool, float]:
        net = cpm.OdeNetwork(
            species={"x": (0.0, "c")},
            params={"c": 0.0},
            time_per_mcs=0.01,
            inputs={"c": cpm.Input("field:f", scale=1.0)},
            outputs=[("x", cpm.Output("die", above=3.0))],
        )
        tissue = cpm.Tissue(
            types={"cell": STILL},
            networks={"cell": net},
            fields=[cpm.Field("f", diffusion=1.0, boundary=2.0, coarse=2, tolerance=1e-9)],
        )
        run = cpm.grow((100, 100), seed=4, tissue=tissue, max_cells=1, tail_mcs=mcs, max_mcs=mcs)
        return bool(run.final.is_dying[0]), float(run.final.amount("x")[0])

    before, x = dying_at(140)
    after, _ = dying_at(160)
    assert not before and after
    assert x == pytest.approx(2.8, abs=1e-6)


def test_sbml_import_matches_the_analytic_solution():
    pytest.importorskip("libsbml")
    net = cpm.OdeNetwork.from_sbml(str(DATA / "decay.xml"), time_per_mcs=0.01)
    # dA/dt = -2 k A with k = 0.5, A(0) = 2 / compartment size 2 = 1.
    assert net.species["A"][0] == pytest.approx(1.0)
    assert set(net.params) == {"cell", "k"}
    tissue = cpm.Tissue(types={"cell": STILL}, networks={"cell": net})
    run = cpm.grow((100, 100), seed=5, tissue=tissue, max_cells=1, tail_mcs=200, max_mcs=200)
    a, b, g = (run.final.amount(n)[0] for n in ("A", "B", "g"))
    # 200 MCS at 0.01 per MCS is t = 2.
    assert a == pytest.approx(np.exp(-2.0), rel=1e-6)
    assert a + b == pytest.approx(1.0, rel=1e-9)
    assert g == pytest.approx(2.0, rel=1e-9)


def test_sbml_refuses_what_it_cannot_represent():
    pytest.importorskip("libsbml")
    text = (DATA / "decay.xml").read_text()
    with_event = text.replace(
        "</listOfReactions>",
        "</listOfReactions><listOfEvents><event id='e' useValuesFromTriggerTime='true'>"
        "<trigger initialValue='false' persistent='true'><math xmlns='http://www.w3.org/1998/Math/MathML'>"
        "<apply><gt/><ci>A</ci><cn>2</cn></apply></math></trigger></event></listOfEvents>",
    )
    with pytest.raises(ValueError, match="events"):
        cpm.OdeNetwork.from_sbml(with_event)


def test_stepping_reproduces_grow():
    tissue = cpm.Tissue(types={"cell": {"cycle_mcs": 600}})
    whole = cpm.grow((120, 120), seed=6, tissue=tissue, max_cells=8, tail_mcs=300)
    run = cpm.start((120, 120), seed=6, tissue=tissue, max_cells=8, tail_mcs=300)
    while not run.advance(97):
        run.now()
    stepped = run.finish()
    assert stepped.mcs == whole.mcs
    assert stepped.attempts == whole.attempts
    np.testing.assert_array_equal(stepped.final.labels, whole.final.labels)


def test_setting_growth_to_zero_stops_division():
    run = cpm.start((120, 120), seed=7, tissue=cpm.Tissue(types={"cell": {"cycle_mcs": 400}}))
    first = run.now()
    run.set(first.ids, growth=0.0)
    run.advance(3000)
    assert run.now().n_cells == 1
    assert run.now().growth_scale.tolist() == [0.0]


def test_python_can_change_type_and_kill():
    tissue = cpm.Tissue(types={"a": STILL, "b": STILL})
    run = cpm.start((100, 100), seed=8, tissue=tissue, max_cells=1, tail_mcs=2000)
    run.advance(10)
    ids = run.now().ids
    run.become(ids, "b")
    assert run.now().type_index.tolist() == [1]
    run.kill(ids)
    run.advance(2000)
    assert run.now().n_cells == 0


def test_fields_are_reported_on_their_grid():
    tissue = cpm.Tissue(
        types={"cell": {"cycle_mcs": 600}},
        fields=[cpm.Field("wnt", diffusion=4.0, decay=0.01, secretion={"cell": 1.0})],
    )
    run = cpm.grow((120, 120), seed=9, tissue=tissue, max_cells=4, tail_mcs=100)
    values, spacing = run.final.field("wnt")
    assert spacing == 4
    assert values.shape == (31, 31)
    # Highest near the tissue, falling off away from it.
    assert values.max() > 10 * values[0, 0] and values[0, 0] >= 0


def test_unknown_names_are_refused():
    with pytest.raises(ValueError, match="unknown types"):
        cpm.Tissue(types={"a": {}}, fields=[cpm.Field("f", 1.0, secretion={"z": 1})]).compile()
    net = cpm.BooleanNetwork("Node A {}", outputs=[("A", cpm.Output("become:zz"))])
    with pytest.raises(ValueError, match="cell type"):
        cpm.Tissue(types={"a": {}}, networks={"a": net}).compile()
    net = cpm.BooleanNetwork("Node A {}", inputs={"A": cpm.Input("smell")})
    with pytest.raises(ValueError, match="input source"):
        cpm.Tissue(types={"a": {}}, networks={"a": net}).compile()


def test_theta_reaches_fields_and_networks():
    net = cpm.BooleanNetwork(
        "Node A { rate_up = $k; }",
        "$k = 2; A.istate = 0;",
        outputs=[("A", cpm.Output("growth", on=0.0))],
    )
    tissue = cpm.Tissue(
        types={"cell": {}},
        networks={"cell": net},
        fields=[cpm.Field("f", diffusion=2.0, secretion={"cell": 0.5})],
    )
    free = ["field[f].diffusion", "network[network].$k", "network[network].output[0].on"]
    space = cpm.ThetaSpace(tissue, free=free)
    assert space.extract().tolist() == [2.0, 2.0, 0.0]
    model = space.model([3.0, 1.5, 0.5])
    assert cpm.ThetaSpace(model, free=free).extract().tolist() == [3.0, 1.5, 0.5]


def test_models_without_biology_keep_their_layout():
    names = cpm.ThetaSpace(cpm.Tissue(types={"cell": {}})).names
    assert not any(n.startswith(("field[", "network[")) for n in names)
