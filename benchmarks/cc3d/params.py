"""Shared model parameters. One place, read by every runner.

Energy, as in CC3D and cpm.CPM:
  H = sum_cells lambda_V (V - V*)^2 + sum_{<i,j>, sigma_i != sigma_j} J(tau_i, tau_j)
over unordered neighbour pairs of the contact stencil, T = 1.
Contact stencil: 18 neighbours (CC3D NeighborOrder 2, cpm.CPM "eighteen").
Copy neighbourhood: 6 face neighbours (CC3D Potts NeighborOrder 1, cpm.CPM "von_neumann").
"""

V = 500
LAMBDA_V = 0.2
T = 1.0

# Contact energies, keyed by unordered type pair. "M" is medium.
SCENARIOS = {
    # One cohesive type in medium.
    "blob": {"types": ["A"], "J": {("M", "A"): 2.0, ("A", "A"): 1.5}},
    # Two types, A more cohesive, B wets the medium better: B should engulf A.
    "sort": {
        "types": ["A", "B"],
        "J": {("M", "A"): 3.0, ("M", "B"): 2.0, ("A", "A"): 1.0, ("B", "B"): 2.0, ("A", "B"): 2.5},
    },
}


def J(scn: str, a: str, b: str) -> float:
    table = SCENARIOS[scn]["J"]
    return table.get((a, b), table.get((b, a), 0.0))


def adhesion_matrix(scn: str) -> list[list[float]]:
    """(n_types+1)^2, index 0 medium, for cpm.CPM.set_adhesion."""
    names = ["M"] + SCENARIOS[scn]["types"]
    return [[0.0 if a == b == "M" else J(scn, a, b) for b in names] for a in names]
