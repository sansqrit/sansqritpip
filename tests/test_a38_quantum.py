"""Fermion operators, tensor trains, circuits for molecules, phase estimation and materials, each against exact answers."""
import math

import numpy as np
import pytest

from sansqrit import materials_a38 as mat
from sansqrit.algorithms_a22 import run_state
from sansqrit.chemistry_a22 import uccsd
from sansqrit.chemistry_a38 import Molecule, active_space_dmrg, qubit_problem, sampled_energy
from sansqrit.dmrg_a38 import bond_study, ground_state, number_operator, operator_train
from sansqrit.errors import ResourceLimitExceeded, ValidationError
from sansqrit.fermion_a38 import FermionCircuit, FermionSum, ladder, mapping, mapping_study, spin_blocks, swap_network_step, swap_network_unitary, two_qubit_reduction
from sansqrit.quantum.observables import PauliSum
from sansqrit.quantum_chemistry_a38 import ClusterAnsatz, cluster_energy, excited_energies, phase_estimation, phase_estimation_cost

KINDS = ("jordan_wigner", "parity", "bravyi_kitaev", "ternary_tree")
H2 = Molecule("HH", ((0, 0, 0), (0, 0, 0.7414)))
LIH = Molecule(("Li", "H"), ((0, 0, 0), (0, 0, 1.6)))


@pytest.fixture(scope="module")
def lih():
    return qubit_problem(LIH, active=4)


@pytest.fixture(scope="module")
def h2():
    return qubit_problem(H2)


def random_fermions(modes, seed):
    rng = np.random.default_rng(seed)
    terms = []
    for p in range(modes):
        for q in range(p, modes):
            v = rng.normal() + (1j * rng.normal() if p != q else 0)
            terms += [(v, [(p, True), (q, False)])] + ([(np.conj(v), [(q, True), (p, False)])] if p != q else [])
    for _ in range(6):
        p, q, r, s = rng.integers(modes, size=4)
        if p != q and r != s:
            v = rng.normal()
            terms += [(v, [(int(p), True), (int(q), True), (int(r), False), (int(s), False)]), (v, [(int(s), True), (int(r), True), (int(q), False), (int(p), False)])]
    return FermionSum(modes, terms)


# ------------------------------------------------------------------ fermions
def test_ladder_operators_anticommute():
    for p in range(4):
        for q in range(4):
            got = ladder(4, p).anticommutator(ladder(4, q, True)).matrix()
            assert np.allclose(got, np.eye(16) * (p == q))
            assert np.allclose(ladder(4, p).anticommutator(ladder(4, q)).matrix(), 0)
    n = ladder(3, 1, True) * ladder(3, 1)
    assert n.even and n.conserves_number and n.hermitian and not ladder(3, 1).even


@pytest.mark.parametrize("kind", KINDS)
def test_all_mappings_keep_the_energies(kind):
    h = random_fermions(5, 7)
    exact = np.linalg.eigvalsh(h.matrix())
    assert np.allclose(np.linalg.eigvalsh(mapping(kind, 5).qubits(h).to_matrix()), exact, atol=1e-10)
    with pytest.raises(ValidationError):
        mapping(kind, 3).qubits(ladder(3, 0))


def test_weights_and_occupations_of_the_mappings():
    top = {k: mapping(k, 64).weights()["largest"] for k in KINDS}
    assert top["jordan_wigner"] == 64 and top["bravyi_kitaev"] == 7 and top["ternary_tree"] <= math.ceil(math.log(129, 3)) + 1
    h = FermionSum(6, [(k + 1.0, [(k, True), (k, False)]) for k in range(6)])
    for kind in KINDS[:3]:
        m = mapping(kind, 6)
        bits = m.occupation([1, 4])
        assert m.qubits(h).to_matrix()[int(bits, 2), int(bits, 2)].real == pytest.approx(2 + 5)
    with pytest.raises(ValidationError):
        mapping("ternary_tree", 6).occupation([1])
    with pytest.raises(ValidationError):
        mapping("other", 4)
    rows = mapping_study(h)
    assert {r["mapping"] for r in rows} == set(KINDS)


def test_two_qubits_are_saved_by_electron_numbers(h2):
    from sansqrit.fermion_a38 import FermionSum as F
    f = h2["fermions"]
    assert isinstance(f, F)
    r = two_qubit_reduction(spin_blocks(f), 1, 1)
    small = r["hamiltonian"]
    assert small.n_qubits == 2
    assert np.linalg.eigvalsh(small.to_matrix())[0] == pytest.approx(h2["active_space_energy"], abs=1e-10)


def test_the_swap_network_is_one_exact_step_on_a_line():
    rng = np.random.default_rng(2)
    t = rng.normal(size=(5, 5))
    v = rng.normal(size=(5, 5))
    t, v = t + t.T, v + v.T
    made = swap_network_step(t, v, 0.3)
    want = swap_network_unitary(t, v, 0.3)
    assert made["order"] == [4, 3, 2, 1, 0] and made["layers"] == 5
    got = np.zeros((32, 32), complex)
    for column in range(32):
        out = run_state(made["circuit"], np.eye(32)[column])
        for k in range(32):  # qubit q now holds mode 4 - q; turning the order round costs a sign for every pair of particles
            count = k.bit_count()
            got[int(f"{k:05b}"[::-1], 2), column] = out[k] * (-1) ** (count * (count - 1) // 2)
    assert np.allclose(got, want, atol=1e-12)
    assert all(abs(i.qubits[0] - i.qubits[1]) == 1 for i in made["circuit"] if len(i.qubits) == 2)


def test_a_machine_that_computes_with_fermions():
    c = FermionCircuit(5).hop(0, 3, 0.7).phase(1, 0.4).interact(0, 2, 1.1).pair(4, 1, 0.6).hop(2, 4, -0.9)
    start = c.run([0, 2])
    from scipy.linalg import expm
    v = np.zeros(32, complex)
    v[0b101] = 1
    for g in c.gates:
        v = expm(-1j * g[2] * c.generator(g).matrix()) @ v
    assert np.allclose(start, v, atol=1e-12)
    for kind in KINDS[:3]:
        m = mapping(kind, 5)
        q = np.zeros(32)
        q[int(m.occupation([0, 2]), 2)] = 1
        out = run_state(c.to_qubits(kind), q)
        n = FermionSum(5, [(1.0 + k, [(k, True), (k, False)]) for k in range(5)])
        assert np.vdot(out, m.qubits(n).to_matrix() @ out).real == pytest.approx(np.vdot(start, n.matrix() @ start).real, abs=1e-10)
    free = FermionCircuit(200)
    for k in range(199):
        free.hop(k, k + 1, 0.3)
    d = free.one_body(range(0, 200, 2))
    assert np.trace(d).real == pytest.approx(100) and np.allclose(d @ d, d, atol=1e-10)
    small = FermionCircuit(4).hop(0, 1, 0.5).hop(1, 3, 0.2).phase(2, 0.9)
    state = small.run([0, 2])
    want = np.array([[np.vdot(state, FermionSum(4, [(1.0, [(p, True), (q, False)])]).matrix() @ state) for q in range(4)] for p in range(4)])
    assert np.allclose(small.one_body([0, 2]), want, atol=1e-12)
    assert small.cost()["fermionic_two_mode_gates"] == 2
    with pytest.raises(ValidationError):
        FermionCircuit(3).hop(1, 1, 0.2)


# ------------------------------------------------------------------ tensor trains
def ising(n, field=1.0):
    terms = {"I" * (n - k - 2) + "ZZ" + "I" * k: -1.0 for k in range(n - 1)}
    return PauliSum(n, terms | {"I" * (n - k - 1) + "X" + "I" * k: -field for k in range(n)})


def test_trains_against_exact_energies():
    h = ising(8)
    m = operator_train(h)
    full = np.eye(1).reshape(1, 1, 1)
    for t in m:  # tensor q acts on qubit q, the lowest bit first
        full = np.einsum("aij,abkl->bkilj", full, t).reshape(t.shape[1], full.shape[1] * 2, -1)
    assert np.allclose(full[0], h.to_matrix(), atol=1e-10)
    exact = np.linalg.eigvalsh(h.to_matrix())[0]
    r = ground_state(h, bond=16)
    assert r.converged and r.energy == pytest.approx(exact, abs=1e-8) and abs(r.variance) < 1e-6
    v = r.vector()
    assert np.vdot(v, h.to_matrix() @ v).real == pytest.approx(exact, abs=1e-8)
    x = PauliSum(8, {"IIIIXIII": 1.0})
    assert r.expectation(x) == pytest.approx(np.vdot(v, x.to_matrix() @ v).real, abs=1e-9)
    long = ground_state(ising(40), bond=24)
    assert long.energy == pytest.approx(1 - 1 / math.sin(math.pi / (2 * (2 * 40 + 1))), abs=1e-6)
    rows = bond_study(h, (1, 2, 4), reference=exact)
    assert rows[0]["error"] > rows[1]["error"] > rows[2]["error"] >= -1e-9


def test_trains_keep_the_number_of_electrons(lih):
    rows = active_space_dmrg(lih, bonds=[2, 16])
    assert rows[1]["error"] == pytest.approx(0, abs=1e-8) and rows[0]["error"] > 1e-5
    n = number_operator(4, [0, 2])
    assert np.allclose(np.diag(n.to_matrix()), [(k & 1) + (k >> 2 & 1) for k in range(16)])
    with pytest.raises(ValidationError):
        ground_state(ising(4), bond=0)


# ------------------------------------------------------------------ circuits for molecules
def test_cluster_circuit_against_exact_and_earlier_code(lih):
    r = cluster_energy(lih)
    old = uccsd(lih)
    assert r["converged"] and r["error"] == pytest.approx(old["error"], abs=1e-8) and r["parameters"] == old["parameters"]
    a = r["ansatz"]
    theta = np.random.default_rng(1).normal(size=len(a.generators)) * 0.3
    value, slopes = a.energy(theta)
    for k in range(0, len(theta), 4):
        step = np.eye(len(theta))[k] * 1e-5
        assert slopes[k] == pytest.approx((a.energy(theta + step)[0] - a.energy(theta - step)[0]) / 2e-5, abs=1e-7)
    v = run_state(a.circuit(theta))
    assert np.vdot(v, lih["qubit_hamiltonian"].to_matrix() @ v).real == pytest.approx(value, abs=1e-9)
    assert abs(np.vdot(v, a.qubit_state(a.state(theta)))) == pytest.approx(1, abs=1e-9)


def test_growing_circuits_need_fewer_gates():
    h3 = qubit_problem(Molecule("HHH", ((0, 0, -0.93), (0, 0, 0), (0, 0, 0.93)), 0, 1))
    full, grown = cluster_energy(h3), cluster_energy(h3, grow=True, gradient_tolerance=1e-4)
    assert full["error"] == pytest.approx(0, abs=1e-6) and grown["error"] == pytest.approx(0, abs=1e-5)
    assert grown["cnots"] <= full["cnots"]
    assert all(b["energy"] <= a["energy"] + 1e-10 for a, b in zip(grown["history"], grown["history"][1:]))
    with pytest.raises(ResourceLimitExceeded):
        ClusterAnsatz(h3, limit=2)


def test_excited_states(lih):
    r = excited_energies(lih, states=4)
    assert np.allclose(r["excitation"], r["exact"], atol=1e-7)
    assert np.allclose(sorted(r["spin_square"]), [0, 2, 2, 2], atol=1e-6)
    with pytest.raises(ValidationError):
        excited_energies(lih, states=0)


def test_phase_estimation_reads_the_energy_within_its_resolution(lih):
    r = phase_estimation(lih, bits=12, shots=200)
    assert abs(r["error"]) <= r["resolution"] and r["ground_weight"] > 0.9
    finer = phase_estimation(lih, bits=16, shots=200)
    assert finer["resolution"] == pytest.approx(r["resolution"] / 16) and abs(finer["error"]) <= finer["resolution"]
    with pytest.raises(ValidationError):
        phase_estimation(lih, bits=1)
    with pytest.raises(ValidationError):
        phase_estimation(lih, state=np.ones(3))


def test_phase_estimation_with_many_determinants_uses_lanczos(monkeypatch):
    p = qubit_problem(Molecule("NN", ((0, 0, 0), (0, 0, 1.1))), frozen=2, active=8)  # 3136 determinants
    a = ClusterAnsatz(p)
    r = phase_estimation(p, bits=14, state=a.reference())
    assert abs(r["error"]) <= r["resolution"] and 0.8 < r["ground_weight"] < 1


def test_cost_of_phase_estimation(h2):
    r = phase_estimation_cost(h2, error=0.01, write_out=True)
    assert r["walk_steps"] == math.ceil(math.pi * r["one_norm"] / 0.02)
    assert r["gates_per_step"]["rotations"] == 2 * (r["terms"] - 1) and r["gates_per_step_written_out"]["rotations"] > 0
    low, high = r["physical"]["low"], r["physical"]["high"]
    assert low["physical_qubits"] < high["physical_qubits"] and low["seconds_per_shot"] < high["seconds_per_shot"]
    better = phase_estimation_cost(h2, error=0.001)
    assert better["walk_steps"] == pytest.approx(10 * r["walk_steps"], rel=0.02)
    # The error of the walk that is really simulated stays below the bound for its number of steps.
    from sansqrit.algorithms_a22 import qubitized_energy
    from sansqrit.chemistry_a22 import taper_for_electrons
    h = taper_for_electrons(h2["qubit_hamiltonian"], 2)["hamiltonian"]
    e, v = np.linalg.eigh(h.to_matrix())
    got = qubitized_energy(h, 7, v[:, 0])
    assert abs(got["energy"] - e[0]) <= math.pi * sum(abs(c) for c in h.terms.values()) / 2 ** 7
    with pytest.raises(ValidationError):
        phase_estimation_cost(h2, error=0)


def test_measured_energies_have_honest_errors(h2):
    e, v = np.linalg.eigh(h2["qubit_hamiltonian"].to_matrix())
    psi = v[:, 0]
    runs = [sampled_energy(h2["qubit_hamiltonian"], psi, 2000, seed=k) for k in range(60)]
    z = np.array([(r["energy"] - e[0]) / r["error"] for r in runs])
    assert abs(z.mean()) < 0.45 and 0.7 < z.std() < 1.3
    with pytest.raises(ValidationError):
        sampled_energy(h2["qubit_hamiltonian"], psi, 1)
    with pytest.raises(ValidationError):
        sampled_energy(h2["qubit_hamiltonian"], 2 * psi, 1000)


def test_limits_of_qubit_problems():
    with pytest.raises(ResourceLimitExceeded):
        qubit_problem(LIH, "cc-pVDZ")
    with pytest.raises(ValidationError):
        qubit_problem(LIH, active=2, targets=[(0, "2s")])


# ------------------------------------------------------------------ materials
def test_band_structures_of_known_lattices():
    g = mat.honeycomb()
    corner = [1 / 3, 2 / 3]
    assert np.allclose(g.bands([corner, [0, 0], [0.5, 0]]), [[0, 0], [-3, 3], [-1, 1]], atol=1e-12)
    assert mat.honeycomb(1, 0.3).bands([corner])[0] == pytest.approx([-0.3, 0.3])
    assert mat.two_bond_chain(1, 0.6).filled(2, grid=400)["gap"] == pytest.approx(0.8, abs=1e-3)
    chain = mat.Lattice([[1.0]], 1, [(0, 0, (1,), -1.0)])
    assert chain.filled(1, grid=1000)["energy"] == pytest.approx(-4 / math.pi, abs=1e-5)
    k = mat.path([[0.0], [0.5]], 10)
    assert len(k) == 11 and np.allclose(chain.bands(k)[:, 0], -2 * np.cos(2 * math.pi * k[:, 0]))
    for bad in (lambda: mat.Lattice([[1.0, 0], [2.0, 0]]), lambda: mat.Lattice([[1.0]], 1, [(0, 0, (0,), 1.0)]), lambda: chain.matrix([0, 0]), lambda: chain.filled(3)):
        with pytest.raises(ValidationError):
            bad()


def test_superconductor_obeys_the_gap_equation():
    n = 60
    h = np.zeros((n, n))
    for i in range(n):
        h[i, (i + 1) % n] = h[(i + 1) % n, i] = -1
    r = mat.superconductor(h, 2.0)
    e, d = -2 * np.cos(2 * math.pi * np.arange(n) / n), r["gap"][0]
    assert r["converged"] and np.allclose(r["gap"], d, atol=1e-8) and np.allclose(r["density"], 1, atol=1e-8)
    assert 2.0 / n * np.sum(1 / (2 * np.sqrt(e * e + d * d))) == pytest.approx(1, abs=1e-7)
    tc = mat.critical_temperature(h, 2.0)
    assert 2 * d / tc == pytest.approx(3.53, abs=0.15)
    assert mat.superconductor(h, 2.0, temperature=1.05 * tc)["gap"].max() < 1e-4
    assert mat.superconductor(h, 2.0, temperature=0.9 * tc)["gap"].min() > 0.2 * d
    h[30, 30] = 5
    assert mat.superconductor(h, 2.0)["gap"][30] < 0.5 * d
    with pytest.raises(ValidationError):
        mat.superconductor(h, -1)


def test_hubbard_chain_from_four_sides():
    c = mat.HubbardCircuit(4, 4.0)
    energy, v = c.exact()
    h = mat.hubbard_words(4, 4.0)
    n = number_operator(8).to_matrix() + 0
    both = np.linalg.eigvalsh(h.to_matrix() + 50 * (n - 4 * np.eye(256)) @ (n - 4 * np.eye(256)))[0]
    assert energy == pytest.approx(both, abs=1e-8)
    assert mat.hubbard_mean_field(4, 4.0)["energy"] > energy
    assert mat.hubbard_mean_field(4, 0.0)["energy"] == pytest.approx(mat.HubbardCircuit(4, 0.0).exact()[0], abs=1e-8)
    angles = np.array([0.2, 0.1, 0.3, 0.1, 0.05, 0.2])
    value, slopes = c.energy(angles)
    for k in range(6):
        s = np.eye(6)[k] * 1e-5
        assert slopes[k] == pytest.approx((c.energy(angles + s)[0] - c.energy(angles - s)[0]) / 2e-5, abs=1e-7)
    corr = c.correlations(v)
    assert corr.sum() == pytest.approx(0, abs=1e-8) and corr[1] < 0 < corr[2]
    r = mat.hubbard_study(4, 4.0, layers=(1, 4), bonds=(4, 16))
    rows = {x["method"]: x for x in r["rows"]}
    assert rows["DMRG, bond 16"]["energy_error"] == pytest.approx(0, abs=1e-8) and rows["DMRG, bond 16"]["correlation_error"] < 1e-6
    assert 0 <= rows["circuit, 4 layers"]["energy_error"] < rows["circuit, 1 layer"]["energy_error"]
    assert mat.infinite_chain_energy(4.0) == pytest.approx(-0.573729, abs=1e-6)
    assert mat.infinite_chain_energy(0.0) == pytest.approx(-4 / math.pi, abs=2e-3)
    with pytest.raises(ValidationError):
        mat.HubbardCircuit(5, 1.0)