"""A36: verified closures. Tests are in tests/test_a36_*.py."""
CHANGES = {}


def add(ids, apis, note, status="available"):
    for key in ids.split():
        CHANGES[key] = (status, ["sansqrit." + a for a in apis.split()], note)


# ---- error correction: rates with 95% intervals and decoder times come from faults_a36.failure_rate
add("AR-085", "patches_a36.surface_memory patches_a36.patch faults_a36.failure_rate", "Circuits with helper qubits; fault models equal Stim's, rates agree with Stim's own circuits. Known single faults repaired; larger patches help below p = 0.006.")
add("AR-093", "codes_a36.GaugeCode codes_a36.reed_muller_15 codes_a36.gauge_switch", "15-qubit code whose two gauges allow T and H; full states survive the change in both directions. Known faults during the switch are told apart and decoded.")
add("AR-094", "patches_a36.honeycomb patches_a36.honeycomb_memory", "Honeycomb code with two logical qubits followed through changing pair measurements. Three faults needed with 18 qubits, six with 72; compared with PyMatching.")
add("AR-098", "patches_a36.joint_measurement patches_a36.surgery_cnot", "Joint Z Z and X X of two patches and a CNOT through a third; all needed words checked, single faults repaired, distance kept. Checks measured in one step.")
add("AR-099", "patches_a36.resize patches_a36.change_code", "Patches grow, shrink and move with both logical values kept and the full distance; a change that measures the logical value is refused.")
add("AR-102", "patches_a36.inject patches_a36.injected_error", "One qubit becomes the state of a patch. Error from counted single faults agrees with samples and does not depend on the distance; share of kept runs reported.")
add("AR-103", "codes_a36.Cultivation", "T state in the seven-qubit colour code that is checked by its own gate. Every single fault is found with seven helpers; the last code check is assumed perfect.")
add("AR-109", "codes_a36.CosetDecoder codes_a36.compare_with_coset", "Adds up all errors with the same effect exactly, equal to the sum over all products of checks. Perfect syndromes; times next to belief propagation.")
add("AR-110", "codes_a36.NeuralDecoder codes_a36.BestTable", "Network trained on simulated runs, tested on others, next to union-find and the best possible answer. Better for one round, not for three. NumPy only.")
add("AR-122", "logical_a36.Factory logical_a36.run_factories logical_a36.plan_factories", "T state factories with thrown-away runs and a buffer followed step by step next to a lower limit; the number with the smallest time and space is chosen.")
add("AR-123", "logical_a36.place_qubits logical_a36.route", "Places for patches with ways through free lanes that never cross; search next to all arrangements on small cases and a lower limit for the steps.")
add("AR-128", "logical_a36.compile_logical logical_a36.LogicalProgram logical_a36.measured_rates logical_a36.error_budget logical_a36.sample_program", "Clifford+T circuits as joint measurements, prepared states and readings, equal to full states. Known faults, decoded patch rates and sampled programs under the budget.")
add("AR-297", "codes_a36.code_library codes_a36.library_example qec_a22.CSSCode", "Code families with distances and one example with decoder, next to qubits without a code. One round with perfect checks, which is stated.")
# ---- anyons
add("AR-185 AR-183", "anyons_a36.AnyonModel anyons_a36.fibonacci anyons_a36.ising anyons_a36.toric anyons_a36.su2_level", "Fusion, dimensions, F and R tables of four families; pentagon and hexagon hold to 1e-12, wrong tables are found. SU(2) is cut off at levels up to 10.")
add("AR-184", "anyons_a36.Braids anyons_a36.jones_value anyons_a36.bracket", "Exchanges as unitary gates with checked braid relations; closed braids give the Jones polynomial of five knots at several levels, equal to the direct sum.")
add("AR-161", "anyons_a36.find_braid anyons_a36.braid_group_size anyons_a36.surface_code_statistics", "Best braid for a gate by trying all up to a length; Ising braids give the 24 Clifford gates only. Ideal algebra, no material; sizes are limited.")
# ---- algorithms: every result carries its reference, error, uses and gates
add("AR-035", "algorithms_a36.fast_forward", "Random walk steps from few Chebyshev terms, equal to the matrix power within the asked error: 160 steps with 44 uses. Success chance and gates reported.")
add("AR-039", "algorithms_a36.rejection_sampling", "A state with other weights by rotation and amplification; the circuit reaches the target distribution. Uses next to the draws of classical rejection.")
add("AR-040", "algorithms_a36.gibbs_state", "Thermal state and partition function from a polynomial on half of a pair state, equal to the matrix exponential within 0.001. Success chance is reported.")
add("AR-041", "algorithms_a36.quantum_metropolis", "Energies read with a few bits, refused moves undone by measuring back and forth; mean energy agrees with the exact one within the statistical error.")
add("AR-042", "algorithms_a36.solve_ode", "All times as one linear system for up to 32 unknowns; error of the time steps and of the solver apart, second order checked. Stiff cases are refused.")
add("AR-043", "algorithms_a36.solve_sdp", "Thermal states with learned weights give a feasible value and a proven limit; exact answer in between for a case with known solution. Sampled products too.")
add("AR-044", "algorithms_a36.principal_components algorithms_a36.exponentiate_density", "Evolution by a density matrix from copies, with error falling as 1/copies, and phase estimation of the largest eigenvalue. The number of copies is stated.")
add("AR-045", "algorithms_a36.recommend", "Projection on large singular values and drawing products, next to the exact low-rank row and to classical sampling, which has the same kind of guarantee.")
add("AR-046", "algorithms_a36.SingularValues", "Phase estimation on a walk whose phases are checked against the singular values; at least 78% of the readings within the limit; uses of the memory counted.")
add("AR-047", "algorithms_a36.kernel_estimation algorithms_a36.overlap_circuit", "Overlaps by undoing or by swap test with shots, repaired to a valid kernel, next to exact values; error, shots, gates and qubits reported.")
add("AR-050", "algorithms_a36.multilevel_poisson", "Poisson equation over all grids at once: condition 3.5 in place of 103 and 57 uses in place of 2,625. A classical cycle is the baseline and is cheaper here.")
