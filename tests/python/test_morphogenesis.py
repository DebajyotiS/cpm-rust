import cpm
import numpy as np
import pytest
from cpm.morphogenesis import default_parameters

SMALL = {"max_mcs": 3000, "max_cells": 6, "tail_mcs": 100, "cycle_mcs": 800}


def test_snapshot_arrays_agree_with_the_label_image():
    last = cpm.grow((140, 140), seed=1, nucleus_fraction=0.2, **SMALL).final
    counts = np.bincount(last.labels.ravel(), minlength=last.ids.max() + 1)
    np.testing.assert_array_equal(counts[last.ids], last.volume)
    assert last.n_cells == 6
    assert last.nuclei[last.labels == 0].sum() == 0
    for i in last.ids[~last.is_lumen]:
        inside = np.argwhere(last.labels == i).mean(0) + last.origin
        np.testing.assert_allclose(inside, last.centroid[last.ids == i][0])


def test_parallel_runs_match_single_runs():
    many = cpm.grow_many(
        (140, 140), [(s, {"cycle_mcs": 800}) for s in (4, 5)], max_mcs=2000, max_cells=6
    )
    one = cpm.grow((140, 140), seed=5, cycle_mcs=800, max_mcs=2000, max_cells=6)
    np.testing.assert_array_equal(many[1].final.labels, one.final.labels)


def test_presets_use_known_parameters():
    known = set(default_parameters())
    for preset in [*cpm.PRESETS_2D.values(), *cpm.PRESETS_3D.values(), cpm.T_CELL_3D]:
        assert set(preset) <= known


def test_bad_input_raises():
    with pytest.raises(ValueError, match="unknown parameter"):
        cpm.grow((64, 64), seed=1, not_a_parameter=1.0)
    with pytest.raises(ValueError, match="length 2 or 3"):
        cpm.grow((64,), seed=1)


def two_types(**kwargs):
    still = {"divides": 0, "pump_pressure": 0}
    return cpm.Tissue(types={"a": still, "b": still}, founders={"a": 6, "b": 4}, **kwargs)


def test_several_types_are_placed_and_counted():
    run = cpm.grow((160, 160), seed=1, tissue=two_types(), max_mcs=300, max_cells=10, tail_mcs=300)
    assert (run.final.count("a"), run.final.count("b")) == (6, 4)
    stats = run.final.summary()
    assert list(stats) == cpm.summary_names(["a", "b"])
    assert stats["share[a]"] == pytest.approx(0.6)


def test_fate_turns_one_type_into_another():
    tissue = cpm.Tissue(
        types={"stem": {"cycle_mcs": 500}, "late": {"cycle_mcs": 500}}, fate={("stem", "late"): 1.0}
    )
    last = cpm.grow((140, 140), seed=1, tissue=tissue, max_mcs=3000, max_cells=4).final
    assert last.count("stem") == 0 and last.count("late") == 4


def test_theta_round_trips_and_changes_the_run():
    space = cpm.ThetaSpace(two_types(), free=["J[a,b]", "lambda_act[b]"])
    assert space.extract().tolist() == [1.6, 0.0]
    limits = {"max_mcs": 200, "max_cells": 10, "tail_mcs": 200}
    runs = cpm.grow_many(
        (160, 160),
        [(1, two_types()), (1, space.model([1.6, 0.0])), (1, space.model([6, 40]))],
        **limits,
    )
    labels = [r.final.labels for r in runs]
    np.testing.assert_array_equal(labels[0], labels[1])
    assert runs[0].model_hash == runs[1].model_hash != runs[2].model_hash
    with pytest.raises(ValueError, match="not in theta"):
        cpm.ThetaSpace({}, free=["target_volume[cell]"])
    with pytest.raises(ValueError, match="non-negative"):
        cpm.ThetaSpace({}, free=["lambda_volume[cell]"]).model([-1.0])


def test_summary_has_one_length_for_any_tissue_and_accepts_segmentations():
    run = cpm.grow((140, 140), seed=1, sample_every=500, **SMALL)
    vectors = [list(s.summary().values()) for s in run.snapshots]
    assert {len(v) for v in vectors} == {len(cpm.summary_names())}
    assert np.isfinite(vectors).all()
    image = np.zeros((30, 30), dtype=int)
    image[5:25, 5:25] = 7
    image[10:20, 10:20] = 3
    stats = dict(zip(cpm.summary_names(), cpm.summarise(image, lumen_ids=[3])))
    assert stats["lumen_fraction"] == pytest.approx(0.25)


def test_status_reports_an_unfinished_run():
    run = cpm.grow((100, 100), seed=1, max_mcs=100, max_cells=8)
    assert run.status == "Incomplete" and run.flags == [("Incomplete", 1.0)]
    assert (run.history.mcs - 1000 < 0).all()


def test_tissue_mistakes_are_explained():
    with pytest.raises(ValueError, match="unknown cell type 'c'"):
        two_types(adhesion={("a", "c"): 1.0}).compile()
    with pytest.raises(ValueError, match="shared by all"):
        cpm.Tissue(types={"a": {}, "b": {"lambda_lumen": 1.0}}).compile()
    with pytest.raises(ValueError, match="in the Tissue"):
        cpm.grow((100, 100), seed=1, tissue=two_types(), cycle_mcs=5)


def test_t_cells_stay_small_and_tire():
    tissue = cpm.Tissue(
        types={
            "epithelium": {**cpm.PRESETS_3D["cyst"], "cycle_mcs": 200, "alarm": 1.0},
            "t_cell": {**cpm.T_CELL_3D, "kill_rate": 1e-4, "kill_capacity": 0.5},
        },
        adhesion={("epithelium", "t_cell"): 0.8},
        recruits=[("t_cell", 4, 50)],
    )
    run = cpm.grow((70, 70, 70), seed=1, tissue=tissue, max_cells=6, tail_mcs=1500)
    t = run.final.type_index == 1
    assert t.any() and run.final.volume[t].mean() < 0.5 * run.final.volume[~t].mean()
    assert 0 < run.final.dealt[t].max() < 0.51
    assert run.history.living.shape == run.history.deaths.shape


def _cyst(*schedule, **overrides):
    tissue = cpm.Tissue(
        types={"epithelium": {**cpm.PRESETS_2D["cyst"], **overrides}}, schedule=schedule
    )
    return cpm.grow(
        (140, 140), seed=3, tissue=tissue, max_cells=14, tail_mcs=3000, sample_every=500
    )


def test_a_change_leaves_the_run_before_it_alone():
    plain = _cyst()
    cut = _cyst(
        cpm.Change("epithelium", "pump_pressure_mature", 0.0, at=1000, since="max_cells"),
        cpm.Change("epithelium", "pump_pressure", 0.0, at=1000, since="max_cells"),
    )
    switch = cut.applied_at[0]
    assert plain.applied_at == []
    full = plain.history.mcs[np.argmax(plain.history.cells >= 14)]
    assert full - 50 <= switch - 1000 <= full + 5
    for a, b in zip(plain.snapshots, cut.snapshots):
        if a.mcs <= switch:
            assert np.array_equal(a.labels, b.labels)
    assert cut.history.lumen_volume[-1] < 0.7 * plain.history.lumen_volume[-1]
    assert cut.model_hash != plain.model_hash


def test_switching_on_at_the_start_equals_never_having_been_off():
    on = cpm.Change("epithelium", "junction_strength", 0.5, at=0)
    late = _cyst(on, junction_strength=0.0)
    always = _cyst(junction_strength=0.5)
    assert np.array_equal(late.final.labels, always.final.labels)


def test_migration_can_be_scheduled_on():
    on = cpm.Change("cell", "lambda_act", 40.0, at=500)
    tissue = cpm.Tissue(types={"cell": {"divides": 0, "nucleation_rate": 0}}, schedule=[on])
    run = cpm.grow((90, 90), seed=1, tissue=tissue, max_cells=1, tail_mcs=2000, sample_every=100)
    still = cpm.grow(
        (90, 90), seed=1, max_cells=1, tail_mcs=2000, sample_every=100, divides=0, nucleation_rate=0
    )

    def path(r):
        c = np.array([s.centroid[0] + s.origin for s in r.snapshots if s.mcs >= 500])
        return np.linalg.norm(np.diff(c, axis=0), axis=1).sum()

    assert path(run) > 2 * path(still)


def test_missed_and_impossible_changes_are_reported():
    late = _cyst(cpm.Change("epithelium", "leak_rate", 1.0, at=1e6))
    assert late.applied_at == [None] and ("ChangeMissed", 0.0) in late.flags
    for change in (
        cpm.Change("epithelium", "wide_stencil", 0, at=1),
        cpm.Change("nobody", "leak_rate", 1, at=1),
        cpm.Change("epithelium", "leak_rate", 1, at=1, since="recruits"),
        cpm.Change("epithelium", "leak_rate", 1, at=1, since="lunch"),
    ):
        with pytest.raises(ValueError):
            _cyst(change)


def test_schedules_can_be_inferred():
    change = cpm.Change("epithelium", "pump_pressure", 0.2, at=400, ramp=100)
    tissue = cpm.Tissue(types={"epithelium": cpm.PRESETS_2D["cyst"]}, schedule=[change])
    prefix = "schedule[0].pump_pressure[epithelium]."
    space = cpm.ThetaSpace(tissue, free=[prefix + "value", prefix + "at"])
    assert space.extract().tolist() == [0.2, 400.0]
    moved = space.model([0.5, 600.0])
    assert cpm.ThetaSpace(moved, free=space.names).extract().tolist() == [0.5, 600.0]


def test_the_3d_cyst_preset_gives_one_whole_cyst():
    for run in cpm.grow_many((110,) * 3, [(s, cpm.PRESETS_3D["cyst"]) for s in (1, 6)]):
        assert run.status == "Ok"
        assert (run.final.lumen_volumes > 250).sum() == 1
