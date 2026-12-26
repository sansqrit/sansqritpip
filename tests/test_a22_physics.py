"""Alpha 22 imaginary time, Krylov, chemistry, matchgates and lattices, against exact or published references."""
import math

import numpy as np
import pytest

from sansqrit.chemistry_a22 import (adapt_uccsd, determinant_ci, dissociation_curve, molecular_integrals, molecule, taper, taper_for_electrons,
                                    uccsd, z2_symmetries)
from sansqrit.errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from sansqrit.evolution_a22 import (PauliAnsatz, hadamard_test, imaginary_time_circuit, quantum_krylov, quantum_lanczos, subspace_expansion,
                                    variational_imaginary_time, variational_linear_solver)
from sansqrit.fermion_a22 import (GaussianState, chain, grid, hubbard_model, ising_ground_energy, lattice_spectrum, matchgate_benchmark,
                                  random_matchgates, spin_model)
from sansqrit.quantum import CircuitIR, PauliSum

ISING = PauliSum(2, {"ZZ": -1.0, "XI": -0.6, "IX": -0.6, "ZI": -0.1})


# ------------------------------------------------------------------ imaginary time
def test_imaginary_time_circuit_converges_and_reports_conditioning():
    r = imaginary_time_circuit(ISING, np.array([1, 0.2, 0.3, 0.1]), step=0.1, steps=60)
    assert r["energy"] == pytest.approx(r["ground_energy"], abs=2e-3) and r["ground_fidelity"] > 0.998
    assert all(b <= a + 1e-9 for a, b in zip(r["energies"], r["energies"][1:]))
    assert min(r["path_fidelity"]) > 0.999
    assert np.allclose(np.abs(np.vdot(r["circuit"].statevector(), r["state"])), 1)
    assert all(c["rank"] < c["size"] and c["condition_regularized"] > 1e6 for c in r["conditioning"])
    errors = [1 - min(imaginary_time_circuit(ISING, [1, 0, 0, 0], step=s, steps=round(1 / s))["path_fidelity"]) for s in (0.2, 0.05)]
    assert errors[1] < errors[0] / 4
    with pytest.raises(ResourceLimitExceeded):
        imaginary_time_circuit(PauliSum(5, {"ZZZZZ": 1.0}), np.eye(32)[0])


def test_variational_imaginary_time():
    ansatz = PauliAnsatz(2, ["IY", "YI", "YX", "XY"])
    r = variational_imaginary_time(ISING, ansatz, [0.3, 0.2, 0.1, 0.1], steps=200)
    assert r["energy"] == pytest.approx(r["ground_energy"], abs=1e-4) and r["ground_fidelity"] > 0.9999
    energies = [t["energy"] for t in r["trace"]]
    assert all(b <= a + 1e-8 for a, b in zip(energies, energies[1:]))
    # A repeated generator makes the metric singular; that must be visible rather than hidden.
    bad = variational_imaginary_time(ISING, PauliAnsatz(2, ["IY", "IY", "YI"]), [0.1, 0.1, 0.1], steps=5)
    assert bad["trace"][0]["condition"] > 1e12
    v, d = ansatz.derivatives([0.3, 0.2, 0.1, 0.4])
    for k in range(4):
        x = np.array([0.3, 0.2, 0.1, 0.4]); y = x.copy(); x[k] += 1e-6; y[k] -= 1e-6
        assert np.allclose((ansatz.state(x) - ansatz.state(y)) / 2e-6, d[:, k], atol=1e-8)


# ------------------------------------------------------------------ subspace methods
def test_hadamard_test_value():
    prep = CircuitIR(2).h(0).cx(0, 1).ry(0.4, 1)
    op = CircuitIR(2).rz(0.7, 0).cx(0, 1)
    v = prep.statevector()
    assert hadamard_test(prep, op) == pytest.approx(np.vdot(v, op.unitary_matrix() @ v), abs=1e-9)


def test_quantum_krylov():
    start = np.array([1, 0.4, 0.3, 0.2])
    errors = [abs(quantum_krylov(ISING, start, dimension=d, trotter_steps=8)["error"]) for d in (1, 2, 3)]
    assert errors[0] > errors[1] > errors[2] and errors[2] < 0.01
    exact = quantum_krylov(ISING, start, dimension=3, trotter_steps=8)
    noisy = quantum_krylov(ISING, start, dimension=3, trotter_steps=8, shots=20000, seed=3, threshold=0.02)
    assert noisy["shots"] == noisy["circuits"] * 20000 and abs(noisy["energy"] - exact["ground_energy"]) < 0.1
    assert noisy["kept_dimension"] <= 3 and exact["trotter_error"] < 0.05 and exact["largest_circuit"]["cnots"] > 0


def test_subspace_expansion_finds_excited_states():
    ground = np.linalg.eigh(ISING.to_matrix())[1][:, 0]
    r = subspace_expansion(ISING, ground, ["II", "XI", "IX", "ZI", "YI"])
    assert np.allclose(r["energies"], r["reference"], atol=1e-8)
    s = subspace_expansion(ISING, ground, ["II", "XI", "IX", "ZI"], shots=100000, seed=1, threshold=1e-2)
    assert abs(s["energies"][0] - r["reference"][0]) < 0.05 and s["shots"] == 100000 * s["pauli_settings"]


def test_quantum_lanczos_beats_plain_imaginary_time():
    r = quantum_lanczos(ISING, np.array([1, 0.4, 0.3, 0.2]), step=0.1, steps=6)
    assert abs(r["error"]) < 0.3 * r["imaginary_time_error"] and r["kept_dimension"] >= 2


def test_variational_linear_solver():
    a = PauliSum(3, {"III": 1.0, "XII": 0.2, "IZZ": 0.3})
    b = np.ones(8)
    r = variational_linear_solver(a, b, layers=2, seed=1)
    assert r["converged"] and r["relative_residual"] < 1e-3 and r["fidelity"] > 0.999999
    assert np.allclose(a.to_matrix() @ r["solution"], b, atol=1e-2)
    assert r["resources"]["hadamard_tests_per_cost"] == 6 and r["resources"]["parameters"] == 9
    weak = variational_linear_solver(a, np.arange(8) - 2.5, layers=0, starts=2)
    assert not weak["converged"] and weak["fidelity"] < 0.9999
    with pytest.raises(ValidationError, match="singular"):
        variational_linear_solver(PauliSum(1, {"I": 1.0, "Z": 1.0}), [1, 1])


# ------------------------------------------------------------------ chemistry
WATER = [[0, -0.143225816552, 0], [1.638036840407, 1.136548822547, 0], [-1.638036840407, 1.136548822547, 0]]


def test_water_scf_matches_the_published_value():
    # Crawford programming project 3: H2O, STO-3G, this geometry in bohr, total energy -74.942079928192 hartree.
    from sansqrit.quantum.chemistry import rhf
    i = molecular_integrals(["O", "H", "H"], WATER, units="bohr")
    assert np.allclose(np.diag(i["overlap"]), 1, atol=1e-9) and i["nuclear_energy"] == pytest.approx(8.002367061810, abs=1e-8)
    r = rhf(i["core"], i["overlap"], i["eri"], 10, nuclear_energy=i["nuclear_energy"], max_iter=500)
    assert r["converged"] and r["energy"] == pytest.approx(-74.942079928192, abs=1e-6)


def test_hydrogen_integrals_agree_with_the_older_generator():
    from sansqrit.chemistry_a17 import h2_integrals
    a, b = molecular_integrals(["H", "H"], [[0, 0, 0], [0, 0, 0.74]]), h2_integrals(0.74)
    for k in ("overlap", "core", "eri"):
        assert np.allclose(a[k], b[k], atol=1e-10)
    with pytest.raises(ValidationError):
        molecular_integrals(["Fe"], [[0, 0, 0]])


@pytest.fixture(scope="module")
def hydrogen():
    return molecule(["H", "H"], [[0, 0, 0], [0, 0, 0.7414]])


@pytest.fixture(scope="module")
def lithium_hydride():
    return molecule(["Li", "H"], [[0, 0, 0], [0, 0, 1.5949]], core_orbitals=1, active_orbitals=4)


def test_two_routes_to_the_active_space_energy(hydrogen, lithium_hydride):
    # Published STO-3G references: H2 FCI -1.1373 hartree; LiH FCI -7.8824 hartree near equilibrium.
    assert hydrogen["full_ci_energy"] == pytest.approx(-1.1373, abs=2e-4)
    assert lithium_hydride["full_ci_energy"] == pytest.approx(-7.8824, abs=3e-4)
    for m in (hydrogen, lithium_hydride):
        h = m["qubit_hamiltonian"].to_matrix()
        occupied = np.array([bin(k).count("1") for k in range(len(h))]) == m["electrons"]
        assert np.linalg.eigvalsh(h[np.ix_(occupied, occupied)])[0] == pytest.approx(m["active_space_energy"], abs=1e-8)
        assert m["rhf_energy"] > m["active_space_energy"] >= m["full_ci_energy"] - 1e-10
    assert 0 < lithium_hydride["active_space_error"] < 0.02


def test_tapering_preserves_the_sector_energy(hydrogen, lithium_hydride):
    for m, left in ((hydrogen, 1), (lithium_hydride, None)):
        r = taper_for_electrons(m["qubit_hamiltonian"], m["electrons"])
        low = np.linalg.eigvalsh(r["hamiltonian"].to_matrix())[0]
        assert low <= m["active_space_energy"] + 1e-8 and low == pytest.approx(m["active_space_energy"], abs=1e-7)
        assert r["qubits_after"] <= r["qubits_before"] - 2 and (left is None or r["qubits_after"] == left)
    # Every sector together gives back the full spectrum.
    h = hydrogen["qubit_hamiltonian"]
    k = len(z2_symmetries(h))
    parts = [np.linalg.eigvalsh(taper(h, [1 - 2 * (s >> i & 1) for i in range(k)])[0].to_matrix()) for s in range(1 << k)]
    assert np.allclose(np.sort(np.concatenate(parts)), np.linalg.eigvalsh(h.to_matrix()), atol=1e-8)
    with pytest.raises(ValidationError):
        taper(h, [1])


def test_uccsd_energies_and_circuit(hydrogen, lithium_hydride):
    r = uccsd(hydrogen)
    assert abs(r["error"]) < 1e-6 and r["parameters"] == 3 and r["qubits"] == {"full_basis": 4, "active_space": 4, "after_tapering": 1}
    v = r["circuit"].statevector()
    assert hydrogen["qubit_hamiltonian"].expectation(v) == pytest.approx(r["energy"], abs=1e-8)
    r = uccsd(lithium_hydride)
    assert -1e-9 < r["error"] < 1.6e-3 and r["converged"]
    q = r["qubits"]
    assert q["full_basis"] == 12 > q["active_space"] == 8 > q["after_tapering"]
    assert lithium_hydride["qubit_hamiltonian"].expectation(r["circuit"].statevector()) == pytest.approx(r["energy"], abs=1e-7)


def test_adapt_uses_a_smaller_circuit(hydrogen, lithium_hydride):
    r = adapt_uccsd(hydrogen)
    assert r["parameters"] == 1 and abs(r["error"]) < 1e-6
    r = adapt_uccsd(lithium_hydride)
    f = r["fixed_ansatz"]
    assert r["stopped"] == "gradient below tolerance" and -1e-9 < r["error"] < 1.6e-3
    assert r["parameters"] < f["parameters"] and r["cost"]["cnots"] < f["cost"]["cnots"]


def test_dissociation_curve_keeps_failed_points():
    rows = dissociation_curve([0.5, 0.7414, 1.2, 2.5])
    assert all(r["converged"] and abs(r["deviation"]) < 1e-5 for r in rows)
    assert min(rows, key=lambda r: r["energy"])["distance"] == 0.7414
    assert rows[-1]["rhf"] - rows[-1]["reference"] > 0.1 > rows[0]["rhf"] - rows[0]["reference"]  # mean field fails when stretched
    failed = dissociation_curve([1.8], max_iterations=1)[0]
    assert not failed["converged"] and failed["deviation"] > 1e-6
    failed = dissociation_curve([0.9], symbols=("Li", "H"), scf_iterations=2, core_orbitals=1, active_orbitals=2)[0]
    assert not failed["scf_converged"] and not failed["converged"]


def test_determinant_ci_on_a_hubbard_dimer():
    u, t = 4.0, 1.0
    g = np.zeros((2,) * 4); g[0, 0, 0, 0] = g[1, 1, 1, 1] = u
    e = determinant_ci([[0, -t], [-t, 0]], g, 1, 1)
    assert e[0] == pytest.approx((u - math.sqrt(u * u + 16 * t * t)) / 2)


# ------------------------------------------------------------------ matchgates
def test_gaussian_simulator_matches_dense_results():
    rng = np.random.default_rng(1)
    for n in (2, 3, 5):
        c = random_matchgates(n, 5, rng)
        c.x(1).append("iSWAP", [0, 1]).append("fSWAP", [1, 0]).s(0).rxx(0.3, 1, 0)
        if n > 2:
            c.x(0).ryy(0.8, 1, 2).append("fSWAP", [1, 2])
        g, p = GaussianState.run(c), np.abs(c.statevector()) ** 2
        sign = lambda q: 1 - 2 * (np.arange(1 << n) >> q & 1)
        for a in range(n):
            assert g.z(a) == pytest.approx(p @ sign(a), abs=1e-9)
            for b in range(n):
                assert g.zz(a, b) == pytest.approx(p @ (sign(a) * sign(b)), abs=1e-9)
        assert np.allclose([g.probability(format(k, f"0{n}b")) for k in range(1 << n)], p, atol=1e-9)
    counts = np.bincount([int(b, 2) for b in g.sample(4000, seed=2)], minlength=32) / 4000
    assert np.abs(counts - p).sum() / 2 < 0.06


def test_pairing_breaks_particle_number():
    g = GaussianState.run(CircuitIR(2).rxx(0.9, 0, 1))
    assert g.probability("11") == pytest.approx(math.sin(0.45) ** 2) and g.probability("01") == 0


def test_matchgate_scaling_and_refusals():
    rows = matchgate_benchmark(sizes=(4, 10, 150), layers=3)
    assert max(r["largest_error"] for r in rows[:2]) < 1e-9 and rows[2]["largest_error"] is None
    assert rows[2]["representation_bytes"] == 8 * 300 ** 2 and all(r["peak_bytes"] > 0 and r["seconds"] > 0 for r in rows)
    with pytest.raises(FeatureNotAvailableError):
        GaussianState.run(CircuitIR(2).h(0))
    with pytest.raises(FeatureNotAvailableError):
        GaussianState.run(CircuitIR(3).rxx(0.1, 0, 2))


# ------------------------------------------------------------------ lattices
def test_ising_chain_against_free_fermions():
    for n, g in ((4, 0.5), (7, 1.0), (8, 1.7)):
        r = lattice_spectrum(spin_model(n, chain(n), jz=-1.0, field=-g, axis="X"), levels=2)
        assert r["energies"][0] == pytest.approx(ising_ground_energy(n, 1.0, g), abs=1e-9)
    weak = lattice_spectrum(spin_model(6, chain(6), jz=-1.0, field=-0.1, axis="X"))["correlations"]["ZZ"]
    strong = lattice_spectrum(spin_model(6, chain(6), jz=-1.0, field=-5.0, axis="X"))["correlations"]["ZZ"]
    assert weak[0, 5] > 0.95 and strong[0, 5] < 0.01


def test_heisenberg_rings_and_grids():
    dimer = lattice_spectrum(spin_model(2, [(0, 1)], jx=1, jy=1, jz=1), levels=4, correlations=("XX", "ZZ"))
    assert np.allclose(dimer["energies"], [-3, 1, 1, 1]) and dimer["correlations"]["XX"][0, 1] == pytest.approx(-1)
    ring = lattice_spectrum(spin_model(4, chain(4, periodic=True), jx=1, jy=1, jz=1))
    assert ring["energies"][0] == pytest.approx(-8)  # E = -2 J in spin units, times 4 for Pauli matrices
    assert ring["correlations"]["ZZ"][0, 1] == pytest.approx(-2 / 3) and ring["correlations"]["ZZ"][0, 2] == pytest.approx(1 / 3)
    assert len(grid(2, 3)) == 7 and len(grid(3, 3, periodic=True)) == 18
    square = lattice_spectrum(spin_model(4, grid(2, 2), jx=1, jy=1, jz=1))
    assert square["energies"][0] == pytest.approx(-8)


def test_hubbard_spectrum():
    h = hubbard_model(2, [(0, 1)], interaction=4.0, chemical_potential=2.0)
    # At half filling with mu = U/2 the lowest state is the two-electron singlet: E = (U - sqrt(U^2 + 16)) / 2 - 2 mu.
    r = lattice_spectrum(h, correlations=("ZZ",))
    assert r["energies"][0] == pytest.approx((4 - math.sqrt(32)) / 2 - 4) and r["degeneracy"] == 1
    assert r["correlations"]["ZZ"][0, 2] < -0.5  # equal spins avoid neighbouring sites
