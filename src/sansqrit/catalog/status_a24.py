"""A24: verified closures only. Tests are in tests/test_a24_*.py; limits are part of each note."""
CHANGES = {}


def add(ids, apis, note):
    for key in ids.split():
        CHANGES[key] = ("available", ["sansqrit." + a for a in apis.split()], note)


# ---- jobs, devices and compiler stack
add("G-12", "jobs.queue_a24.JobQueue", "Local queue with one process per attempt: time limits, leases, retries with growing pauses, idempotency keys, cancel of waiting and running jobs, dead letters and stable codes. Killed workers and late outcomes are tested. One computer; no network queue.")
add("G-07", "isolation_a22.run_isolated", "Untrusted programs run in a restricted interpreter in a separate process (added in 2.0.0a22). The package has no hosted, Excel, REST or MCP surface; a test fails if a new module runs programs without it. A hosted service should add a container.")
add("G-31", "device_a24.DeviceRecord device_a24.emulate_device", "Device description with provider, version, couplings, gate set, durations, errors, readout, T1/T2 and time stamp; made-up values must be labelled synthetic; old calibration warns or is refused. Channels are complete and agree with Qiskit Aer. No real device was measured.")
add("G-23", "device_a24.BackendOffer device_a24.choose_backend device_a24.local_offers", "Offers state qubits, gates, limits, queue and price; choose_backend filters them and gives the reason for each refusal. Only local offers are built in; provider data must be supplied.")
add("G-32 CMP-002", "stack_a24.compile_stack stack_a24.StackManager stack_a24.TargetArtifact", "Circuit, dependency graph, mapped, scheduled and target stages. The manager checks what each pass requires, provides and breaks, and refuses gates that a stage does not support. The source map is checked gate by gate, and exports list what the format cannot carry.")
add("CMP-062", "profiles_a24.lower_to_profile profiles_a24.profile_problems", "A base target refuses measurements and resets in mid-program and gates that wait for a bit; an adaptive target allows what it declares. Postponing the measurements makes a base circuit with the same outcomes, at the cost of additional qubits.")
add("CMP-063", "explore_a24.compile_protected", "Protected regions come out unchanged, on the same qubits; an operation in them that the target does not support is an error. Device gates outside the standard set need their matrix.")
add("CMP-077", "explore_a24.pareto_search explore_a24.CompilerRegistry", "Every candidate is compared exactly with the source, up to 8 qubits; wrong and failing compilers are reported and never kept.")
add("CMP-072", "frames_a24.simplify_for_measurement", "Removes what no recorded bit depends on; outcome probabilities are compared exactly on random programs with mid-circuit measurement. With outputs='state' nothing is removed.")

# ---- rewriting and synthesis
add("AR-212", "frames_a24.track_pauli_frame", "Pauli gates, also conditional ones, become a rule for reading the results. Compared exactly on teleportation and random programs. A gate whose condition would become a sum of several bits is refused.")
add("AR-204 AR-205 AR-206", "reversible_a24.compile_logic reversible_a24.Logic", "Uncomputation and ancilla reuse are planned automatically for XOR, AND and NOT networks, with a trade between ancillas and steps. Up to 18 values the pebbling is minimal by exhaustive search; the known limit of 2^s - 1 is reproduced.")
add("AR-194 AR-195", "egraph_a24.saturate egraph_a24.EGraph", "Equality saturation for Clifford+T circuits with identities derived by multiplying matrices. Exact on random circuits; at the optimum for at least 80 percent of the tested one-qubit words. Limits on nodes and windows are reported.")
add("AR-196", "sat_a24.sat_synthesis", "Fewest gates or layers with OR-Tools CP-SAT, and proof that fewer do not suffice; agrees with exhaustive search. Reversible functions on up to 4 qubits, linear ones up to 6.")
add("AR-198", "sat_a24.amplitude sat_a24.weighted_count", "Exact weighted model counting; amplitudes agree with the state-vector simulator, and with the closed form for a 40-qubit chain. Clifford+T and phase gates only; the worst case is exponential.")

# ---- programs
add("AR-201 AR-202", "typed_a24.compile_typed typed_a24.check_types", "Small typed language: qubits are linear, scratch qubits affine. Copies, forgotten qubits and wrong types are refused with the line number. Compiled programs equal the hand-written circuits.")
add("AR-213", "typed_a24.to_ssa typed_a24.reuse_qubits", "Single-assignment form with a checker, lossless in both directions, used to run circuits on fewer qubits with the same outcomes.")
add("AR-217", "typed_a24.decompile", "Finds nested loops over qubits and angles and writes Python that builds the same circuit; the result is rebuilt and compared each time.")

# ---- learning
L = "On generated data, noise-free simulation: exact gradients checked by finite differences, shots, seeds, training cost, and classical methods on the same split. No quantum advantage is claimed. "
add("AR-235", "learn_a24.reuploading learn_a24.experiment", L + "Up to 10 qubits.")
add("AR-226", "learn_a24.convolutional learn_a24.experiment", L + "2, 4 or 8 qubits.")
add("AR-225", "learn_a24.recurrent learn_a24.experiment", L + "The memory is kept in qubits without reset.")
add("AR-227", "learn_a24.graph_network learn_a24.experiment", L + "The output does not depend on the order of the nodes.")
add("AR-234", "learn_a24.search_architecture", L + "The test rows are used once, for the chosen model only.")
add("AR-231", "generative_a24.autoencoder", L + "Reported with the best value any unitary can reach.")
add("AR-232", "generative_a24.boltzmann generative_a24.BoltzmannMachine", L + "Exact thermal states of up to 7 units; the classical machine is the baseline.")
add("AR-224", "generative_a24.reservoir_benchmark generative_a24.reservoir_features", L + "Compared with an echo-state network and with linear regression on past inputs, which is better on the tested memory task.")
add("AR-229", "generative_a24.adversarial_generator", L + "The baseline draws each bit independently.")
add("AR-233", "generative_a24.learn_policy generative_a24.Task", L + "Compared with a table policy, the random policy and the optimum by value iteration.")
add("AR-220", "generative_a24.tangent_kernel_prediction generative_a24.jacobian", L + "Error on held-out points.")
add("AR-221 AR-223", "generative_a24.metric_from_shots generative_a24.exact_metric", "Quantum metric and Fisher information from simulated overlap measurements with standard errors, compared with exact values; shots, circuits and seed are reported. For circuits in which every weight turns one gate.")
add("AR-222", "generative_a24.descend", "Natural gradient, with the metric exact or from shots, against plain gradient descent and the optimum by enumeration; shots, seed and time are reported.")

# ---- estimates and business
add("COM-012", "estimate_a24.estimate_resources estimate_a24.shot_budget", "Logical counts, and a low, nominal and high estimate of physical qubits and time for a surface code, with all assumptions listed. Shot numbers follow from Hoeffding's or Bernstein's inequality. Planning values; no device was measured.")
add("COM-029", "estimate_a24.business_case", "Every cost item must be entered, also as 0, for the candidate and the solution in use. Net present value, payback time, range and the items that decide. The amounts are the user's.")

# ---- functions
add("API-012", "registry.FunctionRegistry.run contracts.EvidencePassport", "Options are checked for type and range before planning, and the passport lists those that differ from their defaults.")
add("API-015", "recipes_a24.compose recipes_a24.Recipe", "Joins two registered functions by naming the result that feeds each input.")
add("API-037", "recipes_a24.Recipe", "Each step is pinned to a version and a digest of its description; a run is refused if either differs, and records where every value came from.")
add("API-006", "recipes_a24.open_catalogue recipes_a24.fetch_catalogue recipes_a24.sign_catalogue", "Catalogues hold data only and open with a shared key or a known digest. Changed, expired, older or oversized ones are refused. The key is symmetric: whoever can check a catalogue can also sign one.")
add("API-042", "registry.FunctionRegistry.deprecate registry.FunctionRegistry.run", "A call pinned with name@version never runs another version; deprecated versions keep working and warn. Seven pinned calls give the results recorded with 2.0.0a22.")
