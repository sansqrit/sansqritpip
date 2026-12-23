"""Tensor networks on grids: against full matrices, a solved chain, complete contraction and each other."""
import math

import numpy as np
import pytest

from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.lattice_a33 import Grid, Peps, exact_ground_energy, tree_ground_state
from sansqrit.quantum.observables import PauliSum

SHORT = ((0.1, 25), (0.03, 30), (0.01, 30))


def matrix(grid):
    n = grid.sites
    return PauliSum(n, {"".join(s.get(q, "I") for q in reversed(range(n))): w for w, s in grid.terms()}).to_matrix()


def test_reference_energy_against_full_matrices_and_the_solved_chain():
    for g in (Grid(2, 3, zz=0.7, xx=-0.4, yy=1.1, hx=0.3, hz=-0.2), Grid(1, 2, yy=1.0), Grid(2, 2, zz=-1, hx=0.5)):
        assert exact_ground_energy(g) == pytest.approx(np.linalg.eigvalsh(matrix(g))[0])
    n, h = 12, 0.9  # an open chain in a transverse field consists of free particles
    a = np.diag(np.full(n, 2 * h)) + np.diag(np.full(n - 1, 2.0), 1)
    assert exact_ground_energy(Grid(1, n, zz=-1, hx=-h)) == pytest.approx(-np.linalg.svd(a, compute_uv=False).sum() / 2, abs=1e-8)
    with pytest.raises(ResourceLimitExceeded):
        exact_ground_energy(Grid(4, 5, zz=1))


def test_the_tree_is_an_upper_bound_that_becomes_exact():
    for g in (Grid(2, 3, zz=1, xx=1, yy=1), Grid(3, 3, zz=-1, hx=-2.5), Grid(1, 8, zz=-1, hx=-1)):
        exact = exact_ground_energy(g)
        off = [tree_ground_state(g, bond=b, sweeps=10)["energy"] - exact for b in (2, 4, 16)]
        assert off[0] > off[1] > -1e-9 and abs(off[2]) < 1e-8 and off[0] > 1e-5
    r = tree_ground_state(g, bond=4)
    assert all(b <= a + 1e-9 for a, b in zip(r["history"], r["history"][1:])) and "upper bound" in r["approximation"]


def test_tree_on_sixteen_sites():
    g = Grid(4, 4, zz=-1, hx=-3.0)
    exact = exact_ground_energy(g)
    off = [(tree_ground_state(g, bond=b, sweeps=5)["energy"] - exact) / 16 for b in (4, 12)]
    assert off[0] > 3 * off[1] > 0 and off[1] < 5e-3


def full_state(p):
    """The state of a 2 by 3 grid of tensors, by one complete contraction."""
    names, k, terms = {}, 0, []
    for r in range(2):
        for c in range(3):
            legs = []
            for key in (("v", r - 1, c), ("h", r, c - 1), ("v", r, c), ("h", r, c)):
                names.setdefault(key if key in p.w else (key, r, c), len(names))
                legs.append(names[key if key in p.w else (key, r, c)])
            terms += [p._site(r, c), [*legs, 40 + r * 3 + c]]
            k += 1
    v = np.einsum(*terms, [40 + q for q in reversed(range(6))], optimize="greedy").reshape(-1)
    return v / np.linalg.norm(v)


def test_row_by_row_contraction_equals_the_complete_one():
    g = Grid(2, 3, zz=0.8, xx=-0.5, yy=0.6, hx=0.7, hz=0.2)
    p = Peps(g, start=(1.0, 0.6 + 0.2j))
    p.cool(bond=3, steps=((0.1, 6),))
    v = full_state(p)
    r = p.energy(boundary=81)
    assert r["energy"] == pytest.approx((v.conj() @ matrix(g) @ v).real, abs=1e-9) and r["largest_cut"] < 1e-12
    for q, letter in ((4, "Y"), (0, "Z")):
        word = "".join(letter if k == q else "I" for k in reversed(range(6)))
        assert p.means([(2.0, {q: letter})], boundary=81)[0] == pytest.approx(2 * (v.conj() @ PauliSum(6, {word: 1.0}).to_matrix() @ v).real, abs=1e-9)


def test_grid_of_tensors_converges_in_both_limits():
    g = Grid(3, 3, zz=-1, hx=-2.5)
    exact, off = exact_ground_energy(g), []
    for bond in (1, 2, 3):
        p = Peps(g, start=(1.0, 0.9))
        p.cool(bond=bond, steps=SHORT)
        off.append(p.energy(boundary=16)["energy"] - exact)
    assert off[0] > 0.5 and off[1] < 0.02 and 0 < off[2] < 0.6 * off[1]
    good, rough = p.energy(boundary=16), p.energy(boundary=2)
    assert abs(rough["energy"] - good["energy"]) > 0.01 and rough["largest_cut"] > 1e-3 > good["largest_cut"] and "at most 2 links" in rough["approximation"]


def test_antiferromagnet_with_bond_two():
    g = Grid(3, 4, zz=1, xx=1, yy=1)
    p = Peps(g, alternate=True)
    assert p.energy(boundary=4)["energy"] == pytest.approx(-17)  # neighbours point in opposite directions: -1 for each of the 17 links
    p.cool(bond=2, steps=SHORT)
    e, exact = p.energy(boundary=16)["energy"], exact_ground_energy(g)
    assert exact < e < 0.9 * exact and e < -22  # rough: a larger bond is needed here


def test_two_methods_agree_beyond_the_full_state():
    g = Grid(5, 5, zz=-1, hx=-4.0)
    tree = tree_ground_state(g, bond=8, sweeps=4)
    p = Peps(g, start=(1.0, 0.9))
    p.cool(bond=2, steps=SHORT)
    net = p.energy(boundary=8)
    assert net["energy"] == pytest.approx(tree["energy"], rel=2e-3) and net["numbers"] < tree["numbers"]
    second_order = -25 * 4.0 - 40 / 16  # strong field: every link lowers the energy by zz^2 / (4 hx)
    assert tree["energy"] == pytest.approx(second_order, rel=3e-3)


def test_wrong_input_is_refused():
    g = Grid(2, 2, zz=1)
    p = Peps(g)
    for f in (lambda: Grid(1, 1), lambda: Grid(30, 30), lambda: Grid(2, 2, zz=math.nan), lambda: tree_ground_state(g, bond=0), lambda: tree_ground_state(g, sweeps=0), lambda: Peps(g, start=(0, 0)), lambda: p.cool(bond=9), lambda: p.energy(boundary=0),
              lambda: p.means([(1.0, {0: "Z", 1: "Z", 2: "Z"})], boundary=2)):
        with pytest.raises(ValidationError):
            f()
