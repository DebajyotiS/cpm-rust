"""Contact inhibition, the area pump's own rate and young lumens from Python."""

import cpm
import numpy as np
import pytest


def grow(seed: int, **extra: float) -> cpm.Growth:
    p = {"cycle_mcs": 600, "nucleation_rate": 0.0, **extra}
    return cpm.grow((160, 160), seed=seed, max_cells=300, max_mcs=5000, tail_mcs=0, **p)


def test_contact_inhibition_slows_growth_and_reports_the_signal() -> None:
    free, braked = grow(1), grow(1, crit_alpha=0.6)
    assert braked.final.n_cells < 0.5 * free.final.n_cells
    s = free.final.contact_fraction[~free.final.is_lumen]
    assert s.shape == (free.final.n_cells,)
    assert np.all((s >= 0) & (s <= 1)) and s.mean() > 0.5


def test_new_parameters_join_theta_only_when_used() -> None:
    plain = cpm.ThetaSpace(cpm.PRESETS_2D["cyst"]).names
    new = ("crit_alpha", "hill_coef", "contact_memory_mcs", "pump_area_rate", "lumen_young")
    assert not any(n.startswith(new) for n in plain)
    used = {
        **cpm.PRESETS_2D["cyst"],
        "crit_alpha": 0.6,
        "pump_area": 30,
        "pump_area_rate": 0.5,
        "lumen_young_stiffness": 1.5,
    }
    space = cpm.ThetaSpace(used)
    extra = [n for n in space.names if n not in plain]
    assert [n.split("[")[0] for n in extra] == [
        "pump_area",
        "pump_area_rate",
        "crit_alpha",
        "hill_coef",
        "contact_memory_mcs",
        "lumen_young_stiffness",
        "lumen_young_mcs",
    ]
    assert space.model(space.extract()).theta_names() == space.names


def test_snapshots_report_lumen_pressure() -> None:
    p = {**cpm.PRESETS_2D["cyst"], "lumen_young_stiffness": 2.0, "lumen_young_mcs": 1e6}
    final = cpm.grow((160, 160), seed=1, max_cells=20, max_mcs=12000, tail_mcs=500, **p).final
    lum = final.is_lumen
    assert lum.any()
    expected = 2 * p.get("lambda_lumen", cpm.morphogenesis.default_parameters()["lambda_lumen"])
    expected = expected * final.stiffness[lum] * (final.volume_target[lum] - final.volume[lum])
    np.testing.assert_allclose(final.pressure[lum], expected, atol=1e-12)
    assert np.all(final.pressure[~lum] == 0)


def test_merge_log_records_every_fusion() -> None:
    p = {
        "nucleation_reach": 3,
        "nucleation_rate": 0.01,
        "cycle_mcs": 300,
        "pump_area": 25,
        "pump_area_rate": 1.0,
    }
    g = cpm.grow((200, 200), seed=1, max_cells=60, max_mcs=20000, tail_mcs=1500, **p)
    m = g.merges
    assert len(m) > 0
    assert np.all(np.diff(m.mcs) >= 0) and np.all(m.kept != m.absorbed)
    assert not np.isin(m.absorbed, g.final.ids[g.final.is_lumen]).any()


def test_snapshots_report_lumen_pump_terms() -> None:
    p = {**cpm.PRESETS_2D["cyst"], "pump_area": 25, "pump_area_rate": 0.5}
    final = cpm.grow((160, 160), seed=1, max_cells=20, max_mcs=12000, tail_mcs=500, **p).final
    lum = final.is_lumen
    assert lum.any()
    assert np.all(final.leak[lum] > 0) and np.any(final.area_flow[lum] != 0)
    assert np.all(final.breach[~lum] == 0)


def test_lumen_seed_radius_is_a_parameter() -> None:
    p = {**cpm.PRESETS_2D["cyst"], "lumen_seed_radius": 0.5, "lumen_seed_volume": 1}
    g = cpm.grow((160, 160), seed=1, max_cells=20, max_mcs=12000, tail_mcs=0, **p)
    assert g.final.n_cells > 0


def test_pump_apical_only_is_a_parameter() -> None:
    p = {**cpm.PRESETS_2D["cyst"], "pump_area": 25, "pump_area_rate": 0.5}
    leak = p.get("leak_rate", cpm.morphogenesis.default_parameters()["leak_rate"])
    final = cpm.grow(
        (160, 160), seed=1, max_cells=20, max_mcs=12000, tail_mcs=500, pump_apical_only=1, **p
    ).final
    lum = final.is_lumen
    assert lum.any()
    lining = final.leak[lum] / leak
    np.testing.assert_allclose(lining, np.round(lining), atol=1e-9)
    with pytest.raises(ValueError, match="non-negative"):
        cpm.grow((160, 160), seed=1, max_cells=4, max_mcs=10, pump_apical_only=-1, **p)
