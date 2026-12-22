"""Apical, lateral and basal cell domains."""

import cpm
import numpy as np

DOMAINS = {
    **cpm.PRESETS_2D["cyst"],
    "apical_cos": 0.6,
    "basal_cos": 0.5,
    "j_apical_apical": 0.4,
    "j_apical_lateral": 0.8,
}


def test_the_domain_map_covers_cells_only():
    s = cpm.grow((160, 160), seed=3, max_cells=12, tail_mcs=0, **DOMAINS).final
    assert s.domains.shape == s.labels.shape
    cells = np.isin(s.labels, s.ids[~s.is_lumen])
    assert (s.domains[~cells] == 0).all()
    assert set(np.unique(s.domains[cells])) <= {1, 2, 3}
    # A polarised tissue has sites of all three domains.
    assert set(np.unique(s.domains[cells])) == {1, 2, 3}
    assert cpm.DOMAIN_NAMES == ("none", "apical", "lateral", "basal")


def test_defaults_have_no_lateral_domain():
    s = cpm.grow((160, 160), seed=3, max_cells=6, tail_mcs=0, **cpm.PRESETS_2D["cyst"]).final
    assert 2 not in set(np.unique(s.domains))


def test_domain_energies_join_theta_only_when_used():
    plain = cpm.ThetaSpace(cpm.PRESETS_2D["cyst"]).names
    assert "j_apical_apical" not in plain
    space = cpm.ThetaSpace(DOMAINS)
    extra = [n for n in space.names if n not in plain]
    assert extra[:5] == [
        "j_apical_apical",
        "j_apical_lateral",
        "j_apical_basal",
        "j_lateral_basal",
        "j_basal_basal",
    ]
    theta = space.extract()
    assert theta[space.names.index("j_apical_lateral")] == 0.8
    model = space.model(theta)
    assert model.theta_names() == space.names
