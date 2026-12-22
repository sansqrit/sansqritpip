"""A22: verified closures only. Tests are in tests/test_a22_*.py; limits are part of each note."""
CHANGES = {}


def add(ids, module, apis, note):
    for key in ids.split():
        CHANGES[key] = ("available", [f"sansqrit.{module}_a22.{a}" for a in apis.split()], note)


# ---- compiler
S = "synthesis"
add("CMP-036", S, "kak_decompose two_qubit_circuit", "Cartan decomposition of any two-qubit unitary into 0 to 3 CNOTs; 40 random unitaries and all named two-qubit gates rebuilt within 1e-8, with the known minimal counts.")
add("AR-209 CMP-075", S, "two_qubit_circuit phase_distance", "Fewest CNOTs that meet a stated operator-norm error, with the achieved error, exact count, depth and time; falls back to the exact circuit. Two qubits only.")
add("CG-009", S, "synthesize_unitary", "Recursive quantum Shannon decomposition for 1 to 6 qubits, checked against dense matrices; CNOT count, bound, depth and time reported.")
add("CMP-040", S, "prepare_state synthesize_isometry", "Random normalised states up to 7 qubits and an 8x2 isometry reproduced within 1e-7; oversized or unnormalised input is refused.")
add("CMP-041", S, "synthesize_clifford", "Circuits rebuilt from their tableau; tableaux and dense matrices agree on 1 to 4 qubits.")
add("CMP-137", S, "CliffordTableau clifford_equivalent", "A 120-qubit, 3000-gate circuit is compared without a state vector; verdicts agree with dense matrices on small pairs.")
add("AR-208 CMP-061", S, "lower_clifford_t approximate_one_qubit t_depth", "Clifford+T lowering with a proven error bound below epsilon, T-count, T-depth, depth and time. Rotation words come from a bounded search, so very small epsilon is refused.")
add("CMP-057", S, "translate_basis NATIVE_SETS", "Every circuit is rewritten in the chosen gate set and matches its source unitary, including global phase and conditioned gates.")
add("CMP-058", S, "translate_basis", "CX, CZ and ECR sets with directed links; a gate on a missing link is refused. Synthetic targets, not certification of a device.")
add("CMP-059", S, "translate_basis", "RXX(pi/2) ion set checked against the Molmer-Sorensen matrix written out in the test. Synthetic target, not certification of a device.")
R = "routing"
add("CMP-045", R, "interaction_layout layout_cost", "Placement lowers the distance cost against the trivial layout on a 3x3 grid benchmark.")
add("CMP-046", R, "sabre_route baseline_route compare_routing", "Bidirectional SABRE search. SWAPs and depth are compared with a shortest-path baseline on the same target and seeds, and every run that is worse is listed.")
add("CMP-047 V2-012", R, "sabre_route", "Routes avoid links with high supplied error rates; missing calibration is reported. Mapped circuits obey the coupling graph and match their source exactly on small circuits.")
add("CMP-053", R, "swap_network", "Permutations on lines, grids and trees as layers of disjoint SWAPs, with depth and estimated time.")
add("CMP-054", R, "sabre_route undo_routing", "Circuits with mid-circuit measurement and conditions keep their measurement map, checked branch by branch.")
add("CMP-088", R, "timeline idle_noise_fidelity", "Gates and idle segments fill every wire from start to end; the noise emulator reads the same segments.")
add("CMP-092", R, "timeline idle_noise_fidelity", "XX and XY4 sequences keep the noiseless result and raise fidelity over the undecoupled baseline under quasi-static detuning.")
add("V2-129", R, "timeline pauli_twirl", "Decoupling and Pauli twirling keep the noiseless circuit; under coherent CNOT error twirling removes the off-diagonal Pauli transfer terms.")
for key, api, note in (
        ("CMP-113", ["sansqrit.compiler_exports.sdk_source"], "The generated script runs by itself in an environment with Qiskit 2.6.3 and matches the source state."),
        ("CMP-114", ["sansqrit.compiler_exports.qpy_bytes", "sansqrit.compiler_exports.load_qpy"], "Round trips at the oldest, newest and default QPY versions Qiskit 2.6.3 writes; newer files, unsupported versions and damaged files give typed errors that name the version."),
        ("CMP-116", ["sansqrit.compiler_exports.sdk_source"], "The generated script runs by itself in an environment with Cirq 1.8.0 and matches the source state.")):
    CHANGES[key] = ("available", api, note)

CHANGES["NEW-010"] = CHANGES["V2-171"] = ("available", ["sansqrit.isolation_a22.run_isolated"], "Untrusted .sq programs run in a separate process with an empty environment, no file, network or process access, and time, memory and output limits. Escape tests attack the language guard and the process rules separately. No memory cap on macOS; hosted services should add a container.")

# ---- algorithms
A = "algorithms"
add("AR-021", A, "qsp_phases chebyshev_coefficients", "Phase factors for real polynomials of definite parity, residual below 1e-9 up to degree 61; infeasible polynomials are refused.")
add("AR-022 V2-109", A, "transform_singular_values qsvt_circuit solve_linear_qsvt", "Circuits transform the singular values of 4x4 blocks and solve a 2x2 system; compared with a numerical SVD. Queries and gates reported.")
add("AR-023", A, "generalized_phases transform_eigenvalues", "Complex polynomials of either parity, checked against direct matrix products.")
add("AR-024", A, "pauli_block dense_block BlockEncoding", "Pauli-sum and dense encodings match their matrices; normalisation, ancillas and gate cost reported.")
add("AR-025", A, "qubitization_walk qubitized_energy", "Walk phases equal plus and minus arccos(E/alpha); phase estimation returns the energy within the stated resolution.")
add("AR-026", A, "pauli_block", "PREPARE-SELECT-PREPARE for up to 8 system qubits with decomposed CNOT counts.")
add("AR-027", A, "transform_eigenvalues simulate_hamiltonian", "Eigenvalue functions of mixed parity and exp(-iHt); the error falls with degree and matches dense references.")
add("AR-028", A, "eigenvalue_filter", "Chebyshev ground-state filter; infidelity stays below its analytic bound at degrees 10, 30 and 70.")
add("AR-036 V2-111", A, "monte_carlo_study", "Error against oracle queries on a synthetic distribution, with a sampling comparison. Query counts only; not a speed or advantage claim.")
add("AR-037", A, "likelihood_amplitude", "Maximum likelihood over Grover powers; error bars checked over 60 seeds.")
add("AR-038", A, "iterative_amplitude", "Interval width reaches the requested precision; at least 36 of 40 nominal 95 percent intervals contain the answer.")
add("AR-048", A, "count_marked counting_problem", "Counts of 0 to 16 marked items among 16, with intervals, oracle queries and gate cost.")
add("AR-049", A, "expectation_problem iterative_amplitude", "Mean of a bounded function over a discrete distribution, compared with the exact weighted sum.")
add("AR-034 V2-110", A, "continuous_walk coined_walk", "Circuits for walks on an 8-site line and cycle and coined walks up to 64 sites match exact distributions; Trotter error reported.")
E = "evolution"
add("AR-029", E, "imaginary_time_circuit", "Unitary steps fitted to measured expectations, giving a real circuit; path fidelity against exact imaginary time. At most four qubits.")
add("V2-107 AR-030", E, "variational_imaginary_time PauliAnsatz", "Two-spin energy converges to the exact ground state; the condition number of the metric is reported at every step.")
add("AR-031", E, "quantum_krylov hadamard_test", "Overlap and Hamiltonian matrices from Hadamard-test circuits, with optional shot noise; the error falls with the subspace size.")
add("AR-032", E, "subspace_expansion", "Excited states from Pauli expectations on a prepared state; measurement settings and shots reported. State preparation cost is the caller's.")
add("AR-033", E, "quantum_lanczos", "Lanczos energy built from imaginary-time circuit data; the error is under a third of plain imaginary time.")
add("V2-108", E, "variational_linear_solver", "An 8x8 system solved with relative residual below 1e-3; a weak ansatz is reported as not converged. Test and parameter counts reported.")
C = "chemistry"
add("V2-133", C, "uccsd molecule", "H2 and LiH (four active orbitals) within chemical accuracy of exact diagonalisation in the same space; qubit reductions reported. STO-3G, elements H, He, Li and O.")
add("V2-134", C, "molecule taper taper_for_electrons", "Frozen core, active orbitals and Z2 tapering keep the sector energy to 1e-7; the active-space error against full CI is reported.")
add("V2-135", C, "dissociation_curve", "H2 curve with deviation from full CI at each point; points that fail to converge stay in the table and are marked.")
add("V2-106", C, "adapt_uccsd", "Reaches chemical accuracy on H2 and LiH with fewer parameters and CNOTs than the fixed UCCSD circuit.")
F = "fermion"
add("AR-017 AR-018", F, "GaussianState matchgate_benchmark", "Covariance-matrix simulation agrees with state vectors to 1e-9, including pairing terms; time, peak memory and representation size recorded against the dense simulator, and up to 150 qubits without it.")
add("V2-136", F, "spin_model hubbard_model lattice_spectrum ising_ground_energy", "Ising chains match the free-fermion solution; Heisenberg rings and the Hubbard dimer match known spectra and correlations.")

# ---- error correction
Q = "qec"
add("CG-028 AR-113", Q, "DetectorModel", "Reads and writes Stim detector-error-model text (repeat blocks, shifts, coordinates, observables, decompositions); checked against Stim 1.16.0's parser. Decoded results compared with PyMatching.")
add("AR-106", Q, "UnionFindDecoder", "Weighted growth and peeling. Corrects every error up to half the distance on surface codes; Its toric-code threshold fits at 9.95 percent (9.7 to 10.1), published 9.9. Under circuit noise it failed 171 times against 133 for matching in 20000 d=3 samples, and 48 against 37 in 8000 d=5 samples. A Python reference, not a real-time decoder.")
add("AR-108", Q, "OSDDecoder", "Belief propagation with ordered statistics and a combination sweep. Always matches the syndrome; misses about 0.5 percent of weight-3 errors on the d=7 colour code.")
add("AR-087", Q, "color_code", "Triangular 6.6.6 codes, distance 3 to 15; distances 3 to 7 tested with known faults, logical error intervals and decoder latency.")
add("AR-088 V2-121", Q, "CSSCode logical_error_rate", "Commutation and logical dimension verified for each LDPC family. The 72-qubit code is compared with twelve d=3 surface patches under the same noise and decoder; no wider claim.")
add("AR-089", Q, "bivariate_bicycle gross_family certify_distance", "Published [[72,12,6]], [[90,8,10]], [[108,8,10]] and [[144,12,12]] codes rebuilt; distance 6 proved by enumeration, the others matched by an explicit operator.")
add("AR-090", Q, "hypergraph_code certify_distance", "Toric [[18,2,3]] and Hamming [[58,16,3]] products with exhaustively verified distance and logical error trials.")
add("AR-091", Q, "lifted_product conjugate_protograph", "Published [[126,28,8]] and [[48,6,8]] codes and a 175-qubit 3x4 protograph product; distance values are upper bounds with explicit operators.")
add("AR-092", Q, "bacon_shor gauge_syndrome", "Stabilizer values come from two-body gauge outcomes, tested with random gauge frames and every correctable error at d=3 and 5.")
add("AR-101 V2-124", Q, "distill_15_to_1 distill_enumeration distill_simulation", "15-to-1 output error and acceptance agree between the closed form, all 32768 error patterns and sampling. Independent Z errors and perfect Clifford gates.")
add("AR-104", Q, "magic_state_plan", "Rounds, distances, factory footprint, count and time for a T budget, with every modelling assumption returned. A planning estimate, not a layout.")
add("AR-118", Q, "FlagProtocol", "Flagged Steane-code round survives every single circuit fault; the unflagged one does not. Error rate scales quadratically. Idle locations are noiseless.")
add("AR-120", Q, "hook_analysis", "Finds how many faults a given CNOT order leaves before a logical error; a good and a bad order on the d=3 surface code give 3 and 2.")
add("AR-111", Q, "correlated_comparison depolarizing_model", "Joint decoding of X and Z uses the correlation from Y errors and fails less often than separate decoding on the same samples.")
add("AR-124 V2-119", Q, "threshold_experiment phenomenological_model", "Logical error table with Wilson intervals, finite-size fit and bootstrap interval; model, decoder, distances and shots returned. The toric-code fit matches the published union-find value; small surface patches give a lower one. Not a universal threshold.")
