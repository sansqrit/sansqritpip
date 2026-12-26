"""A21: verified closures only. Every changed ID was partial; tests are in tests/test_a21_*.py."""
CHANGES={}
def add(ids,apis,note):
    for key in ids.split():CHANGES[key]=("available",["sansqrit."+a for a in apis.split()],note)
add("V2-003","capability_a21.check_legacy capability_a21.check_backend capability_a21.support_matrix",
    "Circuit.run checks gates, wires, dependencies and options for all nine 0.3 backends before an engine is created; typed backends use checked_preflight. The declared gate sets are tested against what each locally runnable engine accepts. GPU and distributed contracts were checked without that hardware.")
add("V2-170","supply_chain_a21.transitive_sbom supply_chain_a21.scan_tree",
    "CI writes a transitive CycloneDX SBOM with a licence and missing-package exception list and artifact SHA-256 sums, and fails on credentials, caches or build artifacts among committed files. Pattern scan and inventory only; not a vulnerability scan or legal review.")
add("V2-148","sdk_a21.run_aer sdk_a21.aer_density",
    "Run against Qiskit 2.6.3 and Aer 0.18.4: density equality on mixed circuits, seeded feed-forward sampling, native and decomposed instruction report, typed refusal of circuits a method cannot run.")
add("V2-050","noise_a11.NoiseModel sdk_a21.aer_density sdk_a21.cirq_density",
    "Asymmetric one- and two-wire Kraus channels plus readout confusion agree with Aer and Cirq density matrices and sampled counts on three qubits; trace and positivity checks retained.")
add("CMP-111","quantum.qasm_io.circuit_to_qasm3 quantum.qasm_io.parse_qasm",
    "Every exportable gate is accepted by Qiskit's OpenQASM 3 importer and has the same unitary up to global phase; conditional and symbolic programs round-trip (function calls such as sin() only through Sansqrit's own reader, because that importer does not implement them). Only stdgates.inc names and gate modifiers are written. iSWAP, SqrtSWAP, fSWAP, ECR and CU are refused.")
add("CMP-112","interop.to_qiskit interop.from_qiskit",
    "Exact unitary for every IR gate in both directions, plus symbolic parameters, global phase, measurement, reset and single-bit feed-forward. Loops, delays, else branches and unbound expressions are refused on import.")
add("V2-034","qiskit_primitives_a21.SansqritEstimator qiskit_primitives_a21.SansqritSampler",
    "Qiskit V2 primitives on the Sansqrit simulator: a two-qubit variational energy reaches the exact ground energy, broadcasting matches StatevectorEstimator, and sampled registers stay correlated.")
add("CMP-115","interop.to_cirq sdk_a21.run_cirq",
    "Exact unitary for every IR gate, symbolic parameters, measurement keys and classical control; checked with Cirq 1.8.0. The older Cirq verifier compared reversed bitstrings and is fixed.")
add("V2-149","sdk_a21.cirq_sweep sdk_a21.run_cirq",
    "Symbolic parameter sweeps and noisy trajectories pass on both Cirq 1.8.0 and qsim 0.22.1 (CPU).")
add("CMP-117","interop.apply_to_pennylane interop.to_pennylane_qnode",
    "Exact unitary for every IR gate; expectation and parameter-shift gradient match independent Sansqrit finite differences. Gate-only export; measured or conditioned circuits are refused.")
add("V2-033","pennylane_a21.SansqritDevice",
    "Registered as sansqrit.statevector for PennyLane 0.45: expval, var, probs, state, counts and shot vectors, deferred mid-circuit measurement, and parameter-shift gradients. Backprop and adjoint are reported as unsupported.")
add("CMP-118","interop.to_braket sdk_a21.run_braket_local",
    "Exact unitary for every IR gate and matching exact and sampled LocalSimulator distributions, including partial measurement into arbitrary classical bits. Static bound circuits only. Cloud submission stays under V2-150.")
add("CMP-128","sdk_a21.to_stim sdk_a21.run_stim qec_a21.memory_circuit",
    "Random Clifford circuits match Stim's tableau states; Pauli feed-forward and detector circuits are accepted by Stim 1.16; non-Clifford gates are refused.")
add("V2-116","qec_a21.memory_circuit qec_a21.decode_memory qec.surface_code",
    "Repetition and rotated-surface d=3 memories built from Sansqrit code definitions match native Stim circuits in detector count, graphlike distance 3 and logical error rate within five sigma. This required adding the missing boundary checks to surface_code.")
add("V2-117","qec.PyMatchingSurfaceDecoder qec_a21.matching_from_dem qec_a21.decode_memory",
    "MWPM corrects every X and Z error of weight up to (d-1)/2 for d=3 and d=5; correlated errors on more than two detectors and non-matchable codes are refused explicitly.")
add("COM-014","sql_a21.write_sql sql_a21.read_sql data_io.load_table",
    "Typed SQLite adapter with stored schema, source, row count and content digest; exact round trip for booleans, dates, bytes and nulls, CSV, Parquet and Arrow inputs, tamper detection. SQLite only; server databases need their own driver.")
