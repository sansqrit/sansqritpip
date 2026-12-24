"""Integrals, mean fields, correlation, shapes and reactions against published numbers and independent calculations."""
import math

import numpy as np
import pytest

from sansqrit import chemistry_a38 as chem
from sansqrit.chemistry_a38 import Molecule
from sansqrit.correlation_a38 import Determinants, ccsd, core_orbitals, eom_ccsd, fci, mp2, orbital_integrals
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.gaussian_a38 import basis_sets, boys, functions, integrals, unpack, values_at
from sansqrit.scf_a38 import BOHR, atom_slopes, basis_slopes, solve_scf

# Crawford group programming projects, https://github.com/CrawfordGroup/ProgrammingProjects
WATER = np.array([[0, -0.143225816552, 0], [1.638036840407, 1.136548822547, 0], [-1.638036840407, 1.136548822547, 0]])
H2 = Molecule("HH", ((0, 0, 0), (0, 0, 0.7414)), name="H2")
LINE = lambda a, b, d: Molecule((a, b), ((0, 0, 0), (0, 0, d)))


@pytest.fixture(scope="module")
def water():
    return solve_scf("OHH", WATER, "STO-3G", units="bohr", tolerance=1e-10)


def test_published_energies_of_water(water):
    assert water.converged and water.restricted
    assert water.energy == pytest.approx(-74.942079928192, abs=1e-7)
    assert mp2(water)["correlation"] == pytest.approx(-0.049149636120, abs=1e-8)
    run = ccsd(water)
    assert run["correlation"] == pytest.approx(-0.070680088376, abs=1e-8)
    assert run["triples"] == pytest.approx(-0.000099877272, abs=1e-9)


@pytest.mark.parametrize("basis", ["STO-3G", "6-31G"])
def test_both_forms_of_coupled_cluster_agree(basis):
    r = solve_scf("OHH", WATER, basis, units="bohr")
    a, b = ccsd(r), ccsd(r, spin_orbitals=True)
    assert a["spatial"] and not b["spatial"]
    for key in ("correlation", "triples", "mp2_correlation"):
        assert a[key] == pytest.approx(b[key], abs=2e-9)
    assert mp2(r)["correlation"] == pytest.approx(b["mp2_correlation"], abs=1e-10)


def test_coupled_cluster_is_exact_for_two_electrons():
    r = chem.mean_field(H2, "cc-pVDZ")
    exact = fci(r)
    assert exact["converged"] and ccsd(r, triples=False)["energy"] == pytest.approx(exact["energy"], abs=1e-8)
    excited = eom_ccsd(chem.mean_field(H2, "6-31G"), states=3)
    levels = fci(chem.mean_field(H2, "6-31G"), states=4)["energies"]
    assert np.allclose(excited["excitation"], levels[1:] - levels[0], atol=1e-7)


def test_integrals_against_a_grid_and_known_values():
    x = np.array([0.0, 1e-9, 0.3, 4.0, 60.0])
    points, weights = np.polynomial.legendre.leggauss(80)
    t = (points + 1) / 2
    want = np.array([[np.sum(weights / 2 * t ** (2 * n) * np.exp(-v * t * t)) for v in x] for n in range(5)])
    assert np.allclose(boys(4, x), want, atol=1e-13)
    fs = functions(["O"], np.zeros((1, 3)), "cc-pVDZ")
    one = integrals(fs, [8], np.zeros((1, 3)))
    assert np.allclose(np.diag(one["overlap"]), 1, atol=1e-10)
    line = np.linspace(-9, 9, 46)
    grid = np.stack([a.ravel() for a in np.meshgrid(line, line, line, indexing="ij")], 1)
    smooth = [k for k, f in enumerate(fs) if max(f.exponents) < 1.5]
    v = values_at([fs[k] for k in smooth], grid)
    assert len(smooth) > 5
    assert np.allclose(v @ v.T * (line[1] - line[0]) ** 3, one["overlap"][np.ix_(smooth, smooth)], atol=1e-6)


def test_sizes_of_the_basis_sets_and_limits():
    sizes = basis_sets()
    assert [sizes[k]["functions"]["C"] for k in ("STO-3G", "6-31G", "6-31G*", "cc-pVDZ", "cc-pVTZ")] == [5, 9, 15, 14, 30]
    assert all(set(v["functions"]) == {"H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne"} for v in sizes.values())
    with pytest.raises(ValidationError):
        chem.mean_field(H2, "6-311G")
    with pytest.raises(ValidationError):
        Molecule(("Na",), ((0, 0, 0),), 0, 1)
    with pytest.raises(ValidationError):
        solve_scf("HH", [[0, 0, 0], [0, 0, 0.05]])
    with pytest.raises(ResourceLimitExceeded):
        chem.mean_field(Molecule("N" * 4, ((0, 0, 0), (0, 0, 1.1), (0, 3, 0), (0, 3, 1.1))), "cc-pVTZ")


def test_open_shells_and_the_shift_of_electrons_between_atoms():
    h = chem.energy(Molecule("H", ((0, 0, 0),), 0, 1), "HF", "cc-pVTZ")["energy"]
    assert h == pytest.approx(-0.4998098, abs=1e-6)
    far = LINE("H", "H", 6.0)
    same = chem.mean_field(far, "6-31G").energy
    split = chem.mean_field(far, "6-31G", broken_symmetry=True)
    one = chem.energy(Molecule("H", ((0, 0, 0),), 0, 1), "HF", "6-31G")["energy"]
    assert split.energy == pytest.approx(2 * one, abs=1e-5) and same > split.energy + 0.1
    assert chem.energy(far, "FCI", "6-31G")["energy"] == pytest.approx(2 * one, abs=1e-5)


def test_density_functionals_on_atoms_and_h2():
    helium = Molecule(("He",), ((0, 0, 0),))
    # Exchange energy of hydrogen-like helium scales as known; the published PBE energy of helium is -2.8929 hartree.
    assert chem.energy(helium, "PBE", "cc-pVTZ")["energy"] == pytest.approx(-2.8929, abs=2e-3)
    assert chem.energy(helium, "LDA", "cc-pVTZ")["energy"] == pytest.approx(-2.8348, abs=2e-3)
    r = chem.mean_field(H2, "6-31G", method="PBE0")
    assert r.converged and abs(r.report["grid_electron_error"]) < 1e-5
    turned = Molecule("HH", ((0, 0, 0), tuple(0.7414 * np.array([0.6, 0.48, 0.64]))))
    assert chem.energy(turned, "PBE0", "6-31G")["energy"] == pytest.approx(r.energy, abs=1e-6)


def test_functional_derivatives_against_differences():
    from sansqrit.scf_a38 import _exchange_correlation
    rng = np.random.default_rng(3)
    a, b = np.exp(rng.uniform(-6, 1, (2, 40)))
    x, z = a ** (8 / 3) * rng.uniform(0.1, 9, 40), b ** (8 / 3) * rng.uniform(0.1, 9, 40)
    values = [a, b, x, 0.4 * np.sqrt(x * z), z]
    for method in ("LDA", "PBE", "PBE0"):
        slopes = _exchange_correlation(method, *values)[1]
        for k, v in enumerate(values):
            h = 1e-5 * v
            ends = [_exchange_correlation(method, *[u + s * h if j == k else u for j, u in enumerate(values)])[0] for s in (1, -1)]
            assert np.allclose((ends[0] - ends[1]) / (2 * h), slopes[k], rtol=1e-5, atol=1e-7)
        same = [a, a, x, x, x]
        for p, q in zip(_exchange_correlation(method, *same)[1], _exchange_correlation(method, *same, same=True)[1]):
            assert np.allclose(p, q, rtol=1e-10)


def test_slopes_for_atoms_and_basis_functions_against_differences():
    r = WATER + np.array([[0, 0.05, 0.02], [0.03, 0, 0], [0, 0, -0.04]])
    run = lambda x, **o: solve_scf("OHH", x, "6-31G", units="bohr", tolerance=1e-10, **o)
    exact = atom_slopes(run(r))
    assert np.allclose(exact.sum(0), 0, atol=1e-8)
    for k in ((0, 1), (1, 0), (2, 2)):
        ends = []
        for sign in (1, -1):
            x = r.copy()
            x[k] += sign * 1e-3
            ends.append(run(x).energy)
        assert exact[k] == pytest.approx((ends[0] - ends[1]) / 2e-3, abs=2e-6)
    first = solve_scf("HH", H2.places, "STO-3G", tolerance=1e-10)
    slopes = basis_slopes(first)["H", 0]
    from sansqrit.scf_a38 import shell_parameters
    e, c = shell_parameters(first, "H", 0)
    for kind, values in (("exponent", 0), ("coefficient", 1)):
        for k in range(3):
            ends = []
            for sign in (1, -1):
                new = [list(e), list(c)]
                step = 1e-4 * abs(new[values][k])
                new[values][k] += sign * step
                ends.append(solve_scf("HH", H2.places, "STO-3G", tolerance=1e-10, changes={("H", 0): tuple(new)}).energy)
            assert slopes[kind][k] == pytest.approx((ends[0] - ends[1]) / (2 * step), abs=1e-6)


def test_a_tuned_basis_lowers_the_energy():
    r = chem.tune_basis(H2, "H", 0)
    assert r["energy"] < r["start_energy"] - 0.005 and r["largest_slope"] < 1e-4
    assert chem.mean_field(H2, "STO-3G", changes={("H", 0): (list(r["exponents"]), list(r["coefficients"]))}).energy == pytest.approx(r["energy"], abs=1e-9)
    assert r["energy"] > chem.energy(H2, "HF", "cc-pVTZ")["energy"]


def test_shapes_vibrations_and_a_saddle_point():
    start = Molecule("OHH", ((0, 0, 0), (0, 0.8, 0.5), (0, -0.7, 0.6)))
    r = chem.optimise(start, "HF", "6-31G*")
    m = r["molecule"]
    assert r["converged"] and r["energy"] == pytest.approx(-76.010747, abs=2e-6)
    assert m.distance(0, 1) == pytest.approx(0.9473, abs=5e-4) and m.angle(1, 0, 2) == pytest.approx(105.5, abs=0.1)
    waves = chem.vibrations(m, "HF", "6-31G*")
    assert waves["imaginary"] == 0 and np.allclose(waves["frequencies"], [1827, 4070, 4189], atol=3)
    assert chem.thermal_correction(m, waves["frequencies"]) > waves["zero_point_energy"]
    guess = Molecule("HHH", ((0, 0, -1.0), (0, 0, 0), (0, 0, 0.9)), 0, 1)
    top = chem.transition_state(guess, "HF", "6-31G")
    assert top["converged"] and top["imaginary"] == 1
    assert top["molecule"].distance(0, 1) == pytest.approx(top["molecule"].distance(1, 2), abs=1e-3)
    with pytest.raises(ValidationError):
        chem.thermal_correction(top["molecule"], top["frequencies"])


def test_choice_of_a_basis_set():
    r = chem.choose_basis(lambda b: chem.energy(H2, "HF", b)["energy"], tolerance=0.01, molecules=[H2])
    assert r["reference"] == "cc-pVTZ" and abs(next(x for x in r["rows"] if x["basis"] == r["basis"])["difference"]) <= 0.01
    tight = chem.choose_basis(lambda b: chem.energy(H2, "HF", b)["energy"], tolerance=1e-7)
    assert tight["basis"] == "cc-pVTZ" and tight["warning"]
    small = chem.choose_basis(lambda b: chem.energy(H2, "HF", b)["energy"], tolerance=0.01, max_functions=6, molecules=[H2])
    assert small["rows"][-1]["note"] == "too large"
    with pytest.raises(ValidationError):
        chem.choose_basis(lambda b: 0, tolerance=0)
    assert chem.extrapolate(-1 - 8 ** -1, -1 - 27 ** -1) == pytest.approx(-1)


def test_reactions_are_balanced_and_errors_add_up():
    mols = {"H2": H2, "H": Molecule("H", ((0, 0, 0),), 0, 1), "H+": None, "Li+": Molecule(("Li",), ((0, 0, 0),), 1), "Li": Molecule(("Li",), ((0, 0, 0),), 0, 1)}
    mols.pop("H+")
    r = chem.reaction_energy("H2 -> 2 H", mols, "FCI", "cc-pVTZ")
    assert r["kcal_per_mol"] == pytest.approx(108.3, abs=0.5)  # exact limit 109.5
    warm = chem.reaction_energy("H2 -> 2 H", mols, "FCI", "cc-pVTZ", temperature=298.15)
    assert warm["enthalpy_kj_per_mol"] == pytest.approx(436.0, abs=8)  # measured: 2 x 218.0 kJ/mol
    with pytest.raises(ValidationError, match="not balanced"):
        chem.balance("H2 -> H", mols)
    with pytest.raises(ValidationError, match="not balanced"):
        chem.balance("Li+ -> Li", mols)
    with pytest.raises(ValidationError):
        chem.balance("H2 -> He", mols)
    values = {"a": (1.0, 0.3), "b": (2.0, 0.4)}
    assert chem.combine_errors(values, {"a": 1, "b": -1}) == pytest.approx({"value": -1.0, "error": 0.5})
    assert chem.combine_errors(values, {"a": 1, "b": -1}, correlation={("a", "b"): 1.0})["error"] == pytest.approx(0.1)
    with pytest.raises(ValidationError):
        chem.combine_errors(values, {"a": 1, "c": 1})
    k = chem.rate(20 / chem.KCAL, 1 / chem.KCAL)
    draws = np.random.default_rng(0).normal(20, 1, 200_000) / chem.KCAL
    sample = 6.2124e12 * np.exp(-draws / (3.166811563e-6 * 298.15))
    assert k["mean"] == pytest.approx(sample.mean(), rel=0.1)
    assert (k["low"], k["high"]) == pytest.approx(tuple(np.quantile(sample, [0.025, 0.975])), rel=0.05)


def test_files_go_out_and_come_back(water):
    m = Molecule("HHH", ((0, 0, -0.93), (0, 0, 0), (0, 0, 0.93)), 0, 1, name="H3")
    back = chem.read_molecule(m.to_xyz())
    assert back.symbols == m.symbols and back.unpaired == 1 and np.allclose(back.places, m.places)
    with pytest.raises(ValidationError):
        chem.read_molecule("1\nhydrogen\nH 0 0 0\n")
    assert chem.read_molecule("1\nhydrogen\nH 0 0 0\n", unpaired=1).unpaired == 1
    with pytest.raises(ValidationError):
        chem.read_molecule(m.to_xyz(), unpaired=3)
    sdf = "hydrogen\n\n\n  2  1  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n    0.0000    0.0000    0.7414 H   0  0  0  0  0  0  0  0  0  0  0  0\n  1  2  1  0  0  0  0\nM  END\n$$$$\n"
    assert chem.energy(chem.read_molecule(sdf), "FCI")["energy"] == pytest.approx(chem.energy(H2, "FCI")["energy"], abs=1e-9)
    i = orbital_integrals(water, frozen=1)
    text = chem.write_fcidump(i["one"], i["two"], 8, constant=i["constant"])
    d = chem.read_fcidump(text)
    assert np.allclose(d["one"], i["one"], atol=1e-14) and np.allclose(d["two"], i["two"], atol=1e-14)
    assert Determinants(d["one"], d["two"], 4, 4, constant=d["constant"]).lowest(1)[0][0] == pytest.approx(fci(water, frozen=1)["energy"], abs=1e-9)
    for broken in ("", text.replace("&FCI", "&ABC"), text + " 1.0 9 1 1 1\n", text + " nan 1 1 0 0\n", text + " 1.0 0 1 0 1\n"):
        with pytest.raises(ValidationError):
            chem.read_fcidump(broken)


def test_the_requested_spin_is_kept_when_another_state_is_lower():
    y = 2.54 - 0.46 * 2.5
    m = Molecule(("Be", "H", "H"), ((0, 0, 0), (2.5 * BOHR, y * BOHR, 0), (2.5 * BOHR, -y * BOHR, 0)))
    r = chem.mean_field(m)
    levels = fci(r, frozen=1, states=2)
    assert levels["spin_square"][0] == pytest.approx(2, abs=1e-6)  # the triplet lies below the singlet here
    singlet = chem.energy(m, "FCI")["energy"]
    assert singlet == pytest.approx(levels["energies"][1], abs=1e-7) and singlet > levels["energies"][0] + 0.02
    assert chem.energy(m, "CCSD(T)")["energy"] == pytest.approx(singlet, abs=1e-3)


def test_active_orbitals_by_atomic_character():
    n2 = LINE("N", "N", 1.1)
    first = chem.mean_field(n2, "cc-pVDZ")
    space = chem.atomic_space(first, [(0, "2s"), (0, "2p"), (1, "2s"), (1, "2p")])
    assert (space["frozen"], space["active"]) == (2, 8)
    c = space["orbitals"]
    assert np.allclose(c.T @ first.ints["overlap"] @ c, np.eye(c.shape[1]), atol=1e-10)
    assert np.allclose(c[:, :7] @ c[:, :7].T * 2, first.density.sum(0), atol=1e-6)  # the electrons have not moved
    pi = chem.atomic_space(first, [(k, "2p" + x) for k in (0, 1) for x in "xy"])
    assert (pi["frozen"], pi["active"]) == (5, 4)
    small = chem.atomic_space(chem.mean_field(n2), [(0, "2s"), (0, "2p"), (1, "2s"), (1, "2p")])
    assert (small["frozen"], small["active"]) == (2, 8)
    for bad in ([], [(0, "3d")], [(5, "2s")], [(0, "2p"), (0, "2px")]):
        with pytest.raises(ValidationError):
            chem.atomic_space(first, bad)


def test_atoms_in_motion_keep_their_energy():
    r = chem.dynamics(Molecule("HH", ((0, 0, 0), (0, 0, 0.80))), time_step=0.1, steps=120)
    assert r["energy_drift"] < 2e-5
    d = np.array([np.linalg.norm(x["places"][1] - x["places"][0]) for x in r["rows"]])
    assert d[0] == pytest.approx(d.max(), abs=1e-6) and d.min() < 0.68
    double = chem.dynamics(Molecule("HH", ((0, 0, 0), (0, 0, 0.80))), time_step=0.2, steps=60)
    assert 2.5 < double["energy_drift"] / r["energy_drift"] < 6  # second-order method
    with pytest.raises(ValidationError):
        chem.dynamics(H2, time_step=0)


def test_results_that_did_not_converge_are_refused():
    r = solve_scf("OHH", WATER, "6-31G", units="bohr", max_iterations=2)
    assert not r.converged
    for f in (mp2, ccsd, orbital_integrals):
        with pytest.raises(ValidationError):
            f(r)
    with pytest.raises(ValidationError):
        chem.energy(H2, "B3LYP")
    assert core_orbitals(solve_scf("OHH", WATER, units="bohr")) == 1
    assert unpack(np.array([1.0, 2.0, 3.0]), 2).tolist() == [[1.0, 2.0], [2.0, 3.0]]
    assert math.isfinite(chem.energy(H2, "MP2")["energy"])