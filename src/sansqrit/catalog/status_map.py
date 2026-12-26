"""Package delivery status for unified register rows (edit this file as features ship).

status values
-------------
available       implemented and tested in this release; ``apis`` lists where.
partial         part of the acceptance criterion is met; ``note`` says what is missing.
available_0_3   provided by a 0.3.x module that is kept unchanged.
partial_0_3     a 0.3.x module covers part of it.
out_of_package  not a Python package deliverable (visual builder, website, business task).
not_available   (default for every row not listed) planned or research; never faked.
"""
from __future__ import annotations

A, P, L, LP, O = "available", "partial", "available_0_3", "partial_0_3", "out_of_package"

STATUS: dict[str, tuple[str, list[str], str]] = {
    # ------------------------------------------------------------ 2.0-A trust and hygiene
    "NEW-001": (O, [], "Visual builder server (sansqrit/sansqritPy), not this package."),
    "NEW-002": (O, [], "Website claims; use sansqrit.catalog.capability_counts() to generate numbers from code."),
    "NEW-003": (A, ["tests/test_industry_v036.py"], "Planner test fixed; extended-stabilizer plans no longer run on the Clifford-only engine."),
    "NEW-004": (P, ["source tree"], "Clean source tree and sdist; tagging releases is done in the repository."),
    "NEW-005": (A, ["pyproject.toml"], "Project URLs point at the GitHub repository."),
    "NEW-006": (A, ["sansqrit.catalog.capability_counts", "sansqrit counts"], "Counts are computed from the code and catalog."),
    "NEW-016": (O, [], "Builder repository hygiene."), "NEW-017": (O, [], "Builder UI labels."),
    "NEW-007": (A, ["sansqrit.solvers.solve_highs", "optimization.linear_program"], ""),
    "NEW-008": (A, ["logistics.vehicle_routing", "health.staff_rostering", "manufacturing.job_shop_scheduling"], "Optional extra sansqrit[ortools]."),
    "NEW-009": (A, ["sansqrit.preflight.quote", "sansqrit/data/tariffs.json"], "Dated tariff table (IBM, Braket, Azure)."),
    "NEW-010": (P, ["sansqrit.security", "SANSQRIT_SANDBOX"], "File I/O can be disabled and paths are confined; no full process sandbox for .sq yet."),
    "NEW-011": (O, [], "Builder/package single engine (FP-26)."),
    "NEW-012": (O, [], "Go-to-market item."), "NEW-013": (O, [], "Go-to-market item."),
    "NEW-014": (O, [], "Pricing decision."), "NEW-015": (O, [], "Adoption tracking."),
    # ------------------------------------------------------------ function platform (API)
    "API-001": (A, ["sansqrit.contracts.FunctionManifest", "sq.describe"], ""),
    "API-002": (A, ["sq.search", "sansqrit search"], ""),
    "API-003": (A, ["sansqrit.__getattr__ (lazy exports)"], "Heavy solvers import only when used."),
    "API-004": (A, ["sq.get"], ""),
    "API-007": (A, ["sansqrit.catalog", "sq.search"], "Catalog and registry work offline."),
    "API-009": (A, ["sansqrit.functions"], "Typed wrappers such as sansqrit.functions.vehicle_routing(...)."),
    "API-010": (A, ["sansqrit.data_io.load_table"], "CSV, TSV, JSON, NDJSON, Excel, Parquet, DataFrame, dicts."),
    "API-011": (A, ["sq.run"], "Defaults: classical mode, zero spend cap, exact solvers where they fit."),
    "API-013": (A, ["sansqrit.contracts.Result"], ""),
    "API-014": (A, ["sansqrit.errors"], "Stable error codes with remediation."),
    "API-017": (A, ["sq.plan", "Plan.explain"], ""),
    "API-018": (A, ["Plan.explain", "Result.summary", "sq.describe"], ""),
    "API-019": (A, ["sansqrit.registry.generate_code"], "Reproducible Python for a run."),
    "API-020": (A, ["sansqrit.problem.ProblemIR", "sansqrit.solvers"], "Direct access to the IR and solver adapters."),
    "API-023": (A, ["ExecutionMode", "allow_fallback"], "No silent fallback; fallback_used is recorded."),
    "API-024": (A, ["sansqrit.preflight.enforce_budget", "max_cost"], ""),
    "API-030": (A, ["sansqrit.evidence", "Result.passport.checks"], ""),
    "API-031": (A, ["sansqrit.evidence.replay", "sansqrit.jobs.replay"], ""),
    "API-032": (A, ["sansqrit.preflight.estimate_circuit_resources", "Plan.resources"], ""),
    "API-033": (A, ["sq.describe", "Function Reference document"], ""),
    "API-034": (A, ["sansqrit search", "sansqrit describe", "sansqrit catalog"], ""),
    "API-038": (P, ["sansqrit.security"], "No third-party plugin loading exists, so no plugin can reach secrets; signing is planned."),
    "API-040": (A, ["tests/"], "Contract, property and invalid-input tests."),
    "API-041": (A, ["Maturity", "sansqrit.algorithms.ALGORITHM_MATURITY"], ""),
    # ------------------------------------------------------------ compiler and IR
    "CMP-001": (A, ["sansqrit.quantum.CircuitIR"], ""), "CMP-003": (A, ["CircuitIR.layers", "CircuitIR.depth"], ""),
    "CMP-004": (P, ["CircuitIR condition=(clbit, value)"], "Single-bit conditions; no loops or general CFG."),
    "CMP-005": (A, ["CircuitIR.to_json", "CircuitIR.from_json"], "Major-version check on load."),
    "CMP-006": (P, ["sansqrit.quantum.circuit_ir.INSTRUCTION_SET"], "Custom gates via explicit unitary only."),
    "CMP-007": (A, ["CircuitIR.append"], "Typed errors SQ-210..SQ-219."),
    "CMP-009": (A, ["CircuitIR.global_phase", "tests/test_v2_quantum.py"], ""),
    "CMP-010": (P, ["CircuitIR.unitary"], "Composite instructions via compose() and explicit unitaries."),
    "CMP-013": (LP, ["sansqrit.dsl"], "0.3 line translator kept; no typed AST yet."),
    "CMP-014": (A, ["CircuitIR builder", "CircuitIR.from_legacy"], ""),
    "CMP-016": (A, ["sansqrit.quantum.qasm_io.parse_qasm"], ""),
    "CMP-017": (P, ["parse_qasm"], "OpenQASM 3 subset: inputs, gates, measure, reset, if on a bit, ctrl @ x/z."),
    "CMP-021": (P, ["parse_qasm", "sansqrit.errors"], "Statement numbers and stable codes; .sq diagnostics unchanged."),
    "CMP-022": (A, ["parse_qasm include allow-list", "sansqrit.security.safe_path"], ""),
    "CMP-064": (L, ["sansqrit.optimizer"], ""), "CMP-065": (L, ["sansqrit.optimizer"], ""), "CMP-069": (LP, ["sansqrit.optimizer"], ""),
    "CMP-078": (A, ["sansqrit.quantum.parameters"], ""), "CMP-079": (P, ["CircuitIR.to_qasm3"], "Parameters survive QASM 3 export and import."),
    "CMP-080": (A, ["CircuitIR.sweep"], ""), "CMP-095": (L, ["sansqrit.planner"], "Fixed extended-stabilizer path."),
    "CMP-101": (A, ["sansqrit.preflight.estimate_circuit_resources"], ""),
    "CMP-102": (P, ["sansqrit.solvers.list_solvers"], "Solver capability manifests; SDK exporters are 0.3 interop."),
    "CMP-103": (A, ["circuit_to_qasm2/3 strict mode"], "Unsupported constructs raise instead of being dropped."),
    "CMP-104": (P, ["CircuitIR.from_qasm", "to_qasm2/3", "from_legacy/to_legacy"], ""),
    "CMP-105": (P, ["tests/test_v2_quantum.py"], "Round-trip tests on generated circuits."),
    "CMP-108": (A, ["CircuitIR.save/load (.sqir)"], ""), "CMP-109": (LP, ["sansqrit.dsl"], ""),
    "CMP-110": (A, ["circuit_to_qasm2", "parse_qasm"], ""), "CMP-111": (P, ["circuit_to_qasm3", "parse_qasm"], "Subset."),
    "CMP-112": (LP, ["sansqrit.interop.to_qiskit"], "Needs sansqrit[qiskit]; not run in CI here."),
    "CMP-115": (LP, ["sansqrit.interop.to_cirq"], ""), "CMP-117": (LP, ["sansqrit.interop.apply_to_pennylane"], ""),
    "CMP-118": (LP, ["sansqrit.interop.to_braket"], ""), "CMP-128": (LP, ["sansqrit.qec"], ""),
    "CMP-130": (P, ["CircuitIR.draw"], "Text listing only."), "CMP-131": (A, ["sansqrit.data_io.write_table", "evidence_pack(fmt='json')"], ""),
    "CMP-134": (L, ["sansqrit CLI"], ""), "CMP-135": (A, ["sansqrit.quantum.simulator.circuit_unitary", "equivalent"], ""),
    "CMP-140": (A, ["tests/test_v2_quantum.py"], ""), "CMP-141": (P, ["tests/"], ""),
    "CMP-145": (P, ["sansqrit.quantum"], ""), "CMP-146": (A, ["sansqrit convert"], ""), "CMP-150": (P, ["Function Reference"], ""),
    # ------------------------------------------------------------ commercial / data
    "COM-001": (A, ["sansqrit.data_io.Schema", "convert_units"], ""), "COM-002": (A, ["sansqrit.problem.Constraint(hard=...)"], ""),
    "COM-003": (A, ["ProblemIR.to_qubo"], ""), "COM-004": (A, ["ProblemIR", "solve_highs", "solve_qp"], ""),
    "COM-006": (A, ["sansqrit.solvers"], ""), "COM-012": (P, ["sansqrit.preflight"], "Shot budgets via quote(shots=...)."),
    "COM-014": (P, ["sansqrit.data_io"], "No SQL adapter."), "COM-016": (P, ["edge lists, distance matrices"], ""),
    "COM-022": (A, ["sansqrit.jobs (audit log, artifacts)"], ""), "COM-027": (A, ["sansqrit.evidence.verdict"], ""),
    "COM-029": (P, ["Result.report"], "KPIs reported; no ROI model."), "COM-031": (A, ["sansqrit.evidence", "ProblemIR.check"], ""),
    "COM-032": (A, ["sansqrit.evidence.verdict"], "'The quantum path did not help on this instance' is reported."),
    "COM-033": (P, ["examples/v2"], ""), "COM-035": (O, [], "Pilot playbook."),
    "DATA-001": (A, ["load_table"], ""), "DATA-002": (A, ["load_table", "load_workbook_sheets"], "Needs sansqrit[data]."),
    "DATA-003": (A, ["load_table"], ""), "DATA-004": (A, ["load_table"], "Needs sansqrit[data]."), "DATA-005": (A, ["load_table"], ""),
    "DATA-018": (A, ["infer_schema"], ""), "DATA-019": (A, ["Schema", "apply_schema"], ""), "DATA-020": (A, ["apply_schema(mapping=...)"], ""),
    "DATA-021": (A, ["apply_schema"], ""), "DATA-022": (A, ["QualityReport", "profile"], ""), "DATA-023": (A, ["convert_units"], ""),
    "DATA-025": (A, ["snapshot_id"], ""), "DATA-028": (A, ["ProblemIR"], ""), "DATA-029": (A, ["ProblemIR.to_qubo", "QUBO.to_ising"], ""),
    "DATA-030": (L, ["sansqrit.sparse"], ""), "DATA-034": (A, ["allow_fallback", "passport.fallback_used"], ""),
    "DATA-035": (A, ["QUBO.decode", "ProblemIR.check"], ""), "DATA-036": (P, ["passport.data_egress"], "Local only; no provider egress yet."),
    "DATA-057": (A, ["write_table"], ""),
    "GL-001": (P, ["apply_schema(mapping=...)"], "No interactive wizard."), "GL-002": (P, ["InfeasibleProblemError"], ""),
    "GL-003": (A, ["convert_units"], ""), "GL-004": (P, ["decision functions"], ""), "GL-005": (A, ["sansqrit.registry.compare_scenarios"], ""),
    "GL-010": (A, ["sansqrit.evidence.evidence_pack"], ""), "GL-011": (A, ["solve_highs", "ortools-cpsat"], ""),
    "GL-012": (A, ["problem_to_qubo"], ""), "GL-013": (A, ["problem_to_qubo(penalty=None)"], "Automatic penalty calibration."),
    "GL-014": (A, ["SolveOutcome.mip_gap", "optimality bound check"], ""), "GL-015": (P, ["InfeasibleProblemError"], ""),
    "GL-021": (A, ["health.staff_rostering score_breakdown"], ""), "GL-025": (A, ["preflight.quote"], ""),
    "GL-026": (A, ["max_cost"], ""), "GL-027": (A, ["sq.jobs.submit(idempotency_key=...)"], ""),
    "GL-043": (A, ["QuantumKernelClassifier", "VariationalClassifier"], "fit/predict/score."), "GL-066": (P, ["Plan.resources.qubits"], ""),
    "GL-067": (P, ["passport.data_egress"], ""), "GL-086": (A, ["EvidencePassport"], ""), "GL-091": (P, ["examples/v2"], ""),
    "GL-100": (O, [], "Commercial playbook for customer pilots; a business process, not package code."), "GL-109": (LP, ["sansqrit.qec.logical_resource_estimate"], ""),
    "GL-032": (P, ["passport.versions"], ""),
    "IND-001": (A, ["finance.portfolio_allocation"], ""), "IND-021": (A, ["health.staff_rostering"], ""),
    "IND-059": (A, ["manufacturing.job_shop_scheduling"], ""), "IND-065": (A, ["logistics.vehicle_routing"], ""),
    "IND-038": (P, ["energy.optimal_power_flow"], "Classical DC-OPF LP with LMPs; AC OPF baseline and hybrid path not built."),
    "IND-051": (P, ["mobility.vehicle_routing"], "Same CVRP model; mobility-specific data adapters not built."),
    # ------------------------------------------------------------ matrix engine
    "ME-031": (A, ["CircuitIR.append", "StatevectorSimulator.initial_state"], "Non-finite inputs rejected."),
    "ME-032": (P, ["StatevectorSimulator (NumPy tensordot)"], ""), "ME-038": (A, ["circuit_unitary(max_qubits=12)"], ""),
    "ME-039": (L, ["sansqrit.sparse"], ""), "ME-042": (L, ["sansqrit.mps"], ""), "ME-043": (L, ["sansqrit.stabilizer"], ""),
    "ME-044": (LP, ["sansqrit.density"], ""), "ME-060": (L, ["sansqrit.sparse", "tests/test_v2_differential.py"], ""),
    "ME-062": (A, ["ResourceLimitExceeded"], ""), "ME-065": (A, ["tests/test_v2_differential.py"], ""),
    "ME-068": (P, ["tests/"], ""), "ME-070": (P, ["Function Reference"], ""),
    "MR-005": (P, ["preflight"], ""), "MR-006": (P, ["ResourceLimitExceeded"], ""), "MR-026": (A, ["ResourceLimitExceeded"], ""),
    "QML-012": (A, ["hardware_efficient_ansatz", "qaoa_ansatz"], ""), "QML-018": (A, ["parameter_shift_gradient"], "Chain rule for compound and shared parameters."),
    "QML-020": (A, ["finite_difference_gradient", "spsa_gradient", "minimize(method='spsa')"], ""),
    "REV-008": (P, ["InfeasibleProblemError"], ""), "REV-009": (A, ["compare_scenarios"], ""), "REV-023": (A, ["passport.executed_mode"], ""),
    "REV-033": (O, [], "Commercial gate for moving a pilot to production; a business process, not package code."),
    # ------------------------------------------------------------ V2 backlog
    "V2-001": (A, ["CircuitIR"], ""), "V2-002": (A, ["CircuitIR.to_json/from_json"], ""),
    "V2-003": (P, ["solver registry", "ExecutionModeError"], ""), "V2-004": (A, ["Result", "SamplerResult", "EstimatorResult"], ""),
    "V2-005": (A, ["tests/test_v2_quantum.py"], ""), "V2-006": (A, ["CircuitIR.from_legacy/to_legacy"], ""),
    "V2-007": (P, ["CircuitIR.unitary", "CircuitIR.inverse"], ""), "V2-008": (A, ["measure, reset, condition=(clbit, value)"], ""),
    "V2-009": (P, ["circuit_to_qasm3", "parse_qasm"], "Subset with parameters and single-bit conditions."),
    "V2-014": (P, ["CircuitIR.layers"], "DAG layering; no compile cache."), "V2-015": (A, ["PauliSum"], ""),
    "V2-016": (A, ["Parameter"], ""), "V2-017": (A, ["ParameterExpression", "parse_expression"], ""),
    "V2-018": (A, ["ParameterVector"], ""), "V2-019": (A, ["CircuitIR.bind"], ""), "V2-020": (A, ["CircuitIR.sweep"], ""),
    "V2-021": (A, ["Sampler", "Estimator"], ""), "V2-022": (A, ["parameter_shift_gradient"], ""),
    "V2-023": (A, ["finite_difference_gradient"], ""), "V2-027": (A, ["ANSATZ_REGISTRY", "get_ansatz"], ""),
    "V2-029": (A, ["sansqrit.quantum.optimizers.minimize"], ""), "V2-030": (A, ["OptimizerState checkpoint/resume"], ""),
    "V2-033": (LP, ["sansqrit.interop"], ""), "V2-034": (LP, ["sansqrit.interop"], ""),
    "V2-037": (A, ["PauliSum.qubitwise_commuting_groups", "Estimator(shots=...)"], ""),
    "V2-038": (A, ["sansqrit.quantum.vqe", "h2_hamiltonian_sto3g"], ""), "V2-039": (A, ["sansqrit.quantum.qaoa"], ""),
    "V2-040": (A, ["VariationalClassifier"], ""), "V2-041": (A, ["quantum_kernel_matrix", "QuantumKernelClassifier"], ""),
    "V2-046": (A, ["StatevectorSimulator"], ""), "V2-047": (LP, ["sansqrit.density"], ""), "V2-048": (LP, ["sansqrit.density"], ""),
    "V2-050": (LP, ["sansqrit.density"], ""), "V2-065": (A, ["sansqrit.planner", "Circuit.run(backend='auto')"], ""),
    "V2-066": (A, ["max_memory_bytes", "ResourceLimitExceeded"], ""), "V2-067": (L, ["sansqrit.sparse"], ""),
    "V2-068": (L, ["sansqrit.sparse (eps pruning)"], ""), "V2-072": (A, ["StatevectorSimulator"], ""),
    "V2-076": (L, ["sansqrit.mps"], ""), "V2-089": (P, ["passport.runtime_seconds", "Plan.resources"], ""),
    "V2-090": (A, ["sansqrit.quantum.grover_search"], ""), "V2-092": (A, ["sansqrit.quantum.bernstein_vazirani"], ""),
    "V2-093": (A, ["sansqrit.quantum.simon"], ""), "V2-094": (A, ["phase_estimation", "iterative_phase_estimation"], ""),
    "V2-095": (A, ["amplitude_estimation"], ""), "V2-096": (A, ["quantum_counting"], ""),
    "V2-097": (A, ["swap_test", "hadamard_test"], ""), "V2-098": (A, ["teleport_state"], ""),
    "V2-099": (A, ["superdense_coding"], ""), "V2-100": (P, ["bb84"], "BB84 simulated qubit by qubit; E91 not implemented."),
    "V2-112": (P, ["state_preparation_unitary"], ""), "V2-116": (LP, ["sansqrit.qec"], ""), "V2-117": (LP, ["sansqrit.qec"], ""),
    "V2-139": (A, ["QUBO", "problem_to_qubo", "optimization.qubo"], ""), "V2-140": (A, ["finance.portfolio_allocation"], ""),
    "V2-141": (A, ["logistics.vehicle_routing", "manufacturing.job_shop_scheduling", "health.staff_rostering"], ""),
    "V2-147": (P, ["sansqrit.registry.register"], "User functions can be registered in-process; no signed plugin loading."),
    "V2-148": (LP, ["sansqrit.verification"], "Compares with Qiskit when installed."), "V2-149": (LP, ["sansqrit.interop"], ""),
    "V2-150": (LP, ["sansqrit.interop"], ""), "V2-155": (P, ["sansqrit.jobs"], "Local jobs API; no provider submission."),
    "V2-156": (A, ["preflight.quote", "max_cost"], ""), "V2-158": (L, ["sansqrit CLI"], ""),
    "V2-159": (P, ["sansqrit.jobs"], "Runs, inputs and results are recorded; no experiment UI."),
    "V2-160": (A, ["ArtifactStore", "OptimizerState"], ""), "V2-161": (A, ["sansqrit.__version__", "pyproject.toml"], ""),
    "V2-162": (A, ["ALGORITHM_MATURITY", "SansqritMaturityWarning"], ""), "V2-163": (P, ["tests/test_examples_sample.py"], "Sample of the 820 examples executed."),
    "V2-164": (A, ["tests/test_v2_differential.py"], ""), "V2-165": (A, ["sansqrit.quantum.simulator.equivalent"], ""),
    "V2-166": (A, ["tests (seeded statistical bounds)"], ""), "V2-167": (P, ["sansqrit.benchmarks"], "Reproducible local timings; no CI history."),
    "V2-169": (A, [".github/workflows/ci.yml", "build + twine check"], ""), "V2-171": (P, ["SANSQRIT_SANDBOX"], ""),
    "V2-172": (A, ["data_io.snapshot_id", "sansqrit.dataset"], ""), "V2-173": (LP, ["sansqrit.dataset"], ""),
    "V2-174": (L, ["sansqrit.dataset"], ""), "V2-177": (A, ["sansqrit.catalog.capability_matrix"], ""),
    "V2-181": (L, ["sansqrit plan", "explain_backend_plan"], ""), "V2-183": (P, ["Function Reference document"], ""),
    "V2-186": (O, [], "Contribution workflow lives in the GitHub repository (CONTRIBUTING, review rules), not in the package."),
}

# Gap register G-01..G-40 (architecture document) -> package status
GAPS: dict[str, tuple[str, list[str], str]] = {
    "G-01": (A, ["sansqrit.jobs.JobManager", "StateStore"], "SQLite locally; Postgres in service mode is not built."),
    "G-02": (A, ["ArtifactStore"], ""), "G-03": (A, ["sansqrit.solvers"], "HiGHS and OR-Tools; Gurobi/CPLEX adapters not built."),
    "G-04": (A, ["ProblemIR.check", "verify_* functions"], ""), "G-05": (A, ["evidence.verdict"], ""),
    "G-06": (O, [], "No plugin loading exists yet."), "G-07": (P, ["SANSQRIT_SANDBOX"], ""),
    "G-08": (O, [], "Builder repository."), "G-09": (A, ["preflight.quote", "max_cost"], ""),
    "G-10": (O, [], "No provider credentials are handled by this release."), "G-11": (O, [], "No result cache."),
    "G-12": (P, ["stable error codes", "idempotency keys", "JobManager.cancel"], "No timeouts/leases/dead-letter queue (local mode)."),
    "G-13": (P, ["contracts"], "Same contracts locally; service mode not built."), "G-14": (A, ["sansqrit.contracts", "ProblemIR", "CircuitIR"], ""),
    "G-15": (A, ["ProblemIR", "CircuitIR", "QUBO.to_pauli_sum"], ""), "G-16": (A, ["sansqrit.registry (one planner path)"], ""),
    "G-17": (O, [], "Diagram-level item."), "G-18": (O, [], "MIC is research (FP-30)."),
    "G-19": (A, ["data_io.apply_schema", "snapshot_id"], ""), "G-20": (A, ["passport.data_egress"], "Nothing leaves the machine in this release."),
    "G-21": (O, [], "Diagram-level item."), "G-22": (O, [], "Builder engine."), "G-23": (P, ["list_solvers", "tariffs.json"], ""),
    "G-24": (A, ["StateStore.audit", "StateStore.verify_audit_chain"], "Hash-chained audit log."), "G-25": (A, [".github/workflows/ci.yml", "tests/"], ""),
    "G-26": (P, ["passport cost and artifact ids"], ""), "G-27": (O, [], "Service mode only."), "G-28": (O, [], "Service mode only."),
    "G-29": (A, ["sansqrit.cluster (localhost bind, HMAC token, payload limit)"], ""),
    "G-30": (A, ["sansqrit.security.safe_path", "runtime file helpers"], ""),
    "G-31": (P, ["sansqrit.density"], "Noise channels exist; device profiles not built."),
    "G-32": (P, ["CircuitIR"], "Typed IR done; pass manager and source maps not built."),
    "G-33": (A, ["ResourceLimitExceeded with alternatives"], ""), "G-34": (O, [], "Write-back is off; not built."),
    "G-35": (O, [], "Research."), "G-36": (O, [], "Research."), "G-37": (P, ["catalog status", "tests"], ""),
    "G-38": (A, ["CircuitIR.from_legacy/to_legacy", "0.3 API kept"], ""), "G-39": (O, [], "Service mode."),
    "G-40": (O, [], "Specification text; this package does not claim Rust/WASM."),
}

# 2.0.0a3: scoped implementation evidence; broad requirements remain partial
# until all listed acceptance criteria have been exercised.
STATUS.update({
    "CMP-023": (P, ["sansqrit.compiler.compile_circuit"], "Ordered pass trace; fixed pass pipeline, not plugin-replaceable."),
    "CMP-043": (P, ["sansqrit.compiler.CompilerTarget"], "Undirected graph; no device calibration or directed couplings."),
    "CMP-049": (A, ["sansqrit.compiler.compile_circuit"], "Shortest-path SWAP insertion with restored layout and exact small-unitary check."),
    "CMP-054": (P, ["sansqrit.compiler.compile_circuit"], "Conditional routing restores logical layout; full CFG routing remains planned."),
    "CMP-084": (P, ["sansqrit.matrix_engine.MatrixEngine", "sansqrit.emulator.Emulator"], "Bounded structural expression recipe and sparse transitions; no unrestricted DAG optimizer."),
    "ME-017": (A, ["sansqrit.matrix_engine.MatrixEngine.plan"], "Coordinate join, arbitrary Python integer indices, numeric differential checks."),
    "ME-028": (P, ["sansqrit.matrix_engine.MatrixEngine"], "LRU entry/term limits; not a measured byte-level cache budget."),
    "ME-033": (A, ["sansqrit.matrix_engine.SparseMatrix.from_scipy", "SparseMatrix.to_scipy"], "COO/CSR/CSC interchange with allocation limits; huge coordinates native only."),
    "ME-035": (P, ["sansqrit.matrix_engine.MatrixEngine.multiply_batch"], "Lazy numeric batches; aggregate benchmark pending."),
    "ME-040": (P, ["sansqrit.compiler.compile_circuit"], "Opt-in adjacent bound local gate fusion; broad performance benchmark pending."),
    "ME-051": (P, ["sansqrit.matrix_engine.FormulaPlan.formulas"], "Bounded sparse formula reconstruction; provenance beyond retained plan unavailable."),
    "ME-053": (P, ["sansqrit.compiler.decompile"], "Strict interchange reconstruction, not arbitrary unitary inversion."),
    "ME-061": (P, ["sansqrit.emulator.Emulator"], "Structured 500-qubit GHZ and multi-control tests; no arbitrary 500-qubit claim."),
    "LUT-04": (A, ["sansqrit.matrix_engine.MatrixEngine.block"], "Canonical bytes and shape identify immutable local blocks."),
    "LUT-06": (P, ["sansqrit.matrix_engine.MatrixEngine.plan"], "Reuses shared-coordinate joins; external SpGEMM performance comparison pending."),
    "LUT-08": (A, ["sansqrit.matrix_engine.MatrixEngine.apply_sparse", "MatrixEngine.apply_dense"], "Local kernels do not expand full-register operator."),
    "LUT-11": (P, ["sansqrit.matrix_engine.MatrixStore"], "Exact-byte dictionary, compression, deduplicated matrix objects; broad storage benchmark pending."),
    "LUT-14": (A, ["sansqrit.matrix_engine.MatrixEngine.transitions"], "Structure cache separated from bound coefficients; changing parameter rebinds values."),
    "DATA-040": (P, ["sansqrit.pipeline.iter_batches"], "Pull-based bounded batches from caller's event source; durable checkpoint/cloud connectors pending."),
    "QML-030": (P, ["sansqrit.qml.kernel_experiment"], "Exact fidelity kernel holdout and matched RBF baseline; no shot-noise kernel estimate."),
})

# Alpha 4: newly exercised local functionality; partial denotes incomplete row acceptance.
STATUS.update({
    "ME-003": (P, ["sansqrit.matrix_engine.MatrixEngine"], "Public API and complex product parity; full historic suite pending."),
    "ME-005": (P, ["sansqrit.matrix_engine.MatrixEngine.multiply_adaptive"], "Explicit formula/CSR/BLAS dispatch with modeled numeric memory caps."),
    "ME-007": (A, ["sansqrit.matrix_engine.FormulaPlan.formulas", "sansqrit.matrix_engine.FormulaPlan.bind_values"], "Indexed 2x2 formula rebinding, verified products."),
    "ME-009": (A, ["sansqrit.matrix_engine.MatrixEngine.multiply_adaptive"], "Rectangular complex products and dimension guard."),
    "ME-010": (P, ["sansqrit.matrix_engine.MatrixEngine.transitions", "sansqrit.matrix_engine.FormulaPlan.formulas"], "Local templates; not all wire-width fixtures."),
    "ME-011": (A, ["sansqrit.matrix_engine.MatrixEngine.apply_sparse", "sansqrit.emulator.Emulator"], "Local matrix-vector differential and structured wide tests."),
    "ME-012": (P, ["sansqrit.matrix_engine.MatrixEngine.tensor_product"], "Bounded sparse Kronecker product, not implicit tensor DAG."),
    "ME-018": (A, ["sansqrit.matrix_engine.FormulaPlan.bind_values", "sansqrit.matrix_engine.MatrixEngine.multiply"], "Structural output positions and numeric zero removal."),
    "ME-019": (P, ["sansqrit.matrix_engine.FormulaPlan.selected"], "Selected evaluation skips unrequested products after plan build."),
    "ME-024": (A, ["sansqrit.matrix_engine.SparseMatrix", "sansqrit.matrix_engine.MatrixEngine.multiply_adaptive"], "Arbitrary-width integer coordinates, high-bit structured fixtures."),
    "ME-025": (P, ["sansqrit.matrix_engine.MatrixEngine"], "Term and modeled byte limits; not hard RSS/time limits."),
    "ME-026": (A, ["sansqrit.matrix_engine.FormulaPlan.fingerprint"], "Canonical structural fingerprint and mismatched-pattern refusal."),
    "ME-029": (A, ["sansqrit.matrix_engine.FormulaPlan.bind_values"], "Complex coefficient rebinding and shape checks."),
    "ME-030": (A, ["sansqrit.matrix_engine.FormulaPlan.evaluate_native"], "Vectorized reduction of all contributions, randomized complex parity."),
    "ME-037": (A, ["sansqrit.emulator.Emulator.state"], "Local position-only kernel, structured 500-qubit tests."),
    "ME-041": (A, ["sansqrit.emulator.Emulator.run"], "Exact separable product-state backend for single-wire gates/SWAP."),
    "ME-059": (A, ["sansqrit.matrix_engine.FormulaPlan"], "Executable 2x2 formulas and numeric rebinding inherited and exercised."),
    "ME-064": (P, ["sansqrit.matrix_engine.FormulaPlan.bind_values"], "Local cold/warm benchmark against Python and SciPy; broader profiling pending."),
    "ME-069": (P, ["sansqrit.matrix_engine.FormulaPlan.formulas", "sansqrit.matrix_engine.FormulaPlan.fingerprint"], "Inspectable terms and slot binding; no GUI."),
    "CMP-023": (P, ["sansqrit.compiler_passes.PassManager", "sansqrit.compiler.compile_circuit"], "Custom local pass pipeline and fixed built-in stages."),
    "CMP-024": (P, ["sansqrit.compiler_passes.CompilerPass", "sansqrit.compiler_passes.PassManager"], "Copied IR and contracts; no dedicated analysis invalidation framework."),
    "CMP-025": (A, ["sansqrit.compiler_passes.PassManager.run"], "Optional pass pre/postconditions with explicit failure."),
    "CMP-026": (P, ["sansqrit.compiler_passes.CompilerPass"], "Trusted caller-supplied Python pass; package discovery not implemented."),
    "CMP-030": (P, ["sansqrit.compiler.compile_circuit", "sansqrit.compiler_passes.PassManager.run"], "Callback with copied intermediate IR; persistent replay not automated."),
    "CMP-035": (A, ["sansqrit.compiler_passes.single_qubit_euler"], "Random complex unitary reconstruction including global phase."),
    "CMP-037": (P, ["sansqrit.compiler_passes.lower_three"], "Exact 3-wire Toffoli/CCZ/Fredkin only; general ancilla synthesis pending."),
    "CMP-039": (P, ["sansqrit.quantum.advanced.pauli_evolution", "sansqrit.quantum.advanced.trotter_evolution"], "Gate-level first/second-order Pauli product formula; bounded reference validation."),
    "CMP-043": (P, ["sansqrit.compiler.CompilerTarget"], "Directed CNOT connectivity; calibration not covered."),
    "CMP-052": (A, ["sansqrit.compiler.compile_circuit", "sansqrit.compiler_passes.validate_target"], "H conjugation reverses CNOT; exact directed fixtures."),
    "CMP-085": (P, ["sansqrit.compiler_passes.schedule"], "Per-gate finite duration validation; caller chooses common unit."),
    "CMP-086": (A, ["sansqrit.compiler_passes.schedule"], "ASAP dependency and shared resource serialization."),
    "CMP-087": (A, ["sansqrit.compiler_passes.schedule"], "ALAP schedules preserve dependencies and makespan."),
    "CMP-106": (P, ["sansqrit.compiler.CompiledCircuit.manifest"], "Content digest and pass trace; no signed artifact bundle."),
    "CMP-132": (P, ["sansqrit.compiler.CompiledCircuit.export"], "DOT/JSON dependency graph; external renderer not exercised."),
    "CMP-139": (A, ["sansqrit.compiler_passes.validate_target"], "Target basis and coupling legality validation."),
    "V2-024": (P, ["sansqrit.quantum.advanced.adjoint_gradient"], "Analytic adjoint on supported rotations, tested vs parameter shift; broader gates pending."),
    "V2-104": (A, ["sansqrit.quantum.advanced.trotter_evolution"], "First/second-order gate-level evolution, convergence fixture against expm."),
    "V2-110": (P, ["sansqrit.quantum.advanced.continuous_quantum_walk"], "Exact bounded adjacency matrix exponential, no circuit implementation."),
    "V2-114": (P, ["sansqrit.quantum.advanced.classical_shadows"], "Random local Pauli estimates with SE; Bell fixture, larger validation pending."),
    "V2-115": (P, ["sansqrit.quantum.advanced.state_tomography"], "State tomography with PSD projection, no process tomography."),
    "V2-125": (P, ["sansqrit.quantum.advanced.mitigate_readout"], "Synthetic assignment inverse, simplex projection, conditioning refusal."),
    "V2-126": (P, ["sansqrit.quantum.advanced.zero_noise_extrapolation"], "Numeric extrapolation from supplied measurements, no automatic noise scaling."),
    "AR-034": (P, ["sansqrit.quantum.advanced.continuous_quantum_walk"], "Exact adjacency Hamiltonian classical reference."),
    "AR-244": (P, ["sansqrit.quantum.advanced.classical_shadows"], "Local randomized measurements and uncertainty; scoped test."),
    "AR-293": (P, ["sansqrit.quantum.advanced.trotter_evolution"], "Small Hamiltonian evolution reference; no field/lattice gauge suite."),
    "CMP-096": (P, ["sansqrit.quantum.advanced.noisy_density"], "Synthetic local gate noise, six-qubit dense reference; no calibrated device model."),
    "QML-007": (P, ["sansqrit.qml.time_windows"], "Chronological input and target alignment; full backtesting pending."),
    "QML-008": (P, ["sansqrit.qml.angle_map"], "Angle embedding with entanglement; broader basis/amplitude work pending."),
    "QML-010": (P, ["sansqrit.qml.angle_map"], "Angle reuploading, no IQP implementation."),
    "QML-019": (P, ["sansqrit.quantum.advanced.adjoint_gradient"], "Shared expression gradient against shift reference."),
    "QML-032": (P, ["sansqrit.qml.project_kernel_psd"], "PSD Gram projection and correction diagnostics; out-of-sample transform pending."),
    "QML-035": (P, ["sansqrit.qml.QuantumKernelModel"], "Fit/predict multiclass fidelity ridge; benchmark and calibration incomplete."),
    "QML-036": (P, ["sansqrit.qml.QuantumKernelModel"], "Fidelity-kernel regression; held-out baseline suite incomplete."),
    "DATA-046": (P, ["sansqrit.pipeline.CheckpointStore"], "Durable monotonic CAS checkpoint, restart fixture; external exactly-once not provided."),
})
for _rid,_fn in {
    "IND-071":"retail.assortment_optimization","IND-074":"retail.shelf_allocation",
    "IND-106":"climate.emissions_abatement_portfolio","IND-062":"manufacturing.robot_task_assignment",
    "IND-075":"retail.fulfillment_assignment","IND-107":"technology.cloud_workload_placement",
    "IND-048":"energy.refinery_blending","IND-089":"agriculture.food_formulation",
    "IND-092":"public.emergency_resource_placement","IND-098":"construction.facility_allocation",
    "IND-105":"climate.environmental_sensor_placement","IND-061":"manufacturing.production_lot_sizing",
    "IND-040":"energy.storage_dispatch","IND-076":"telecom.spectrum_assignment",
}.items():
    STATUS[_rid]=(P,[_fn],"Scoped deterministic classical LP/MILP model with constraint verification. Quantum comparator/domain validation pending.")

STATUS.update({
    "ME-004": (A, ["sansqrit.matrix_engine.FormulaStore", "sansqrit.matrix_engine.FormulaPlan"], "Immutable symbolic plan, versioned persistence and explicit complex128 precision."),
    "ME-027": (P, ["sansqrit.matrix_engine.FormulaStore"], "Durable bounded symbolic plan store; general expression DAG persistence pending."),
    "ME-054": (P, ["sansqrit.matrix_engine.FormulaStore"], "Canonical versioned JSON within compressed SQLite objects; external registry workflow pending."),
    "ME-056": (A, ["sansqrit.matrix_engine.FormulaStore"], "On-demand persistence, hash/slot integrity and restart/corruption test."),
})

STATUS["ME-022"]=(P,["sansqrit.matrix_engine.MatrixEngine.multiply_chain"],"Dense-shape dynamic programming and adaptive execution; sparse fill-in cost optimization pending.")

# Alpha 5: scoped behavioural implementations. Broad roadmap requirements are
# deliberately partial where provider tests, measured performance or domain
# validation remain outstanding.
STATUS.update({
    "ADD-001": (A, ["sansqrit.quantum.partial_trace"], "Bounded pure/mixed density matrices; Bell reference."),
    "ADD-002": (A, ["sansqrit.quantum.entropy","sansqrit.quantum.mutual_information"], "Von Neumann entropy in bits; Bell and product references."),
    "ADD-003": (A, ["sansqrit.quantum.concurrence","sansqrit.quantum.negativity"], "Two-qubit concurrence and general bounded bipartite negativity."),
    "ADD-004": (A, ["sansqrit.quantum.fidelity","sansqrit.quantum.process_fidelity"], "Squared Uhlmann fidelity; normalized Choi process fidelity."),
    "ADD-005": (A, ["sansqrit.quantum.kraus_to_choi","sansqrit.quantum.choi_to_kraus"], "CPTP checks and amplitude damping round-trip."),
    "ADD-006": (A, ["sansqrit.quantum.schmidt"], "Pure bipartite SVD, checked against reconstruction."),
    "ADD-007": (A, ["sansqrit.quantum.operator_product","sansqrit.quantum.commutator"], "Sparse Pauli products checked against dense matrices."),
    "ADD-015": (P, ["sansqrit.optimization_tools.binary_frontier"], "Exact small binary Pareto reference; hardware resource objective integration pending."),
    "ADD-023": (P, ["sansqrit.matrix_codec.encode_matrix","sansqrit.matrix_codec.decode_matrix"], "Portable bounded SMX5 raw/dictionary selection with zlib; no tile/codec tournament."),
    "ADD-025": (P, ["sansqrit.FactorState.amplitude","sansqrit.AmplitudeDAG.amplitude"], "Selected amplitudes on factored or repeated-subtree states; generic Clifford query adapter pending."),
    "LUT-01": (A, ["sansqrit.matrix_codec.scalar_dictionary","sansqrit.matrix_codec.restore_scalars"], "Bitwise complex128 identities including signed zero; rejects NaN/Inf."),
    "LUT-09": (P, ["sansqrit.Emulator.run"], "Auto factor selection and guarded sparse fallback; calibrated crossover benchmarks pending."),
    "LUT-12": (P, ["sansqrit.matrix_codec.encode_matrix"], "SHA-256 integrity and portable wide-index encoding, not a chunked object store."),
    "LUT-17": (P, ["sansqrit.FactorState","sansqrit.AmplitudeDAG"], "500-wire Bell-pair and uniform examples, not arbitrary entangled states; RSS cap not certified."),
    "LUT-18": (P, ["sansqrit.FactorState.from_circuit","sansqrit.matrix_codec.decode_matrix"], "Explicit growth and payload refusals; full negative workload suite pending."),
    "MS-009": (P, ["sansqrit.matrix_codec.encode_matrix","sansqrit.matrix_codec.decode_matrix"], "500-bit coordinate round trip; not row-indexed retrieval."),
    "MS-010": (P, ["sansqrit.matrix_codec.encode_matrix"], "Fixed byte-width local coordinates, not sub-byte packing."),
    "MS-013": (A, ["sansqrit.matrix_codec.scalar_dictionary"], "Exact raw byte dictionary with ID width and raw-vs-dictionary size selection."),
    "MS-019": (P, ["sansqrit.AmplitudeDAG"], "Unweighted exact subtree-interned amplitude DAG; not weighted quantum DD."),
    "MS-021": (P, ["sansqrit.tensor_tools.kron_entry","sansqrit.tensor_tools.kron_apply"], "500-factor selected entry, bounded application; generic gate recipe benchmarks pending."),
    "MS-022": (P, ["sansqrit.tensor_tools.tensor_train","sansqrit.tensor_tools.reconstruct_train"], "TT-SVD with ranks and discarded Frobenius bound; MPO and measured time pending."),
    "MS-030": (P, ["sansqrit.matrix_codec.decode_matrix"], "Digest, length, entry and decompression bounds; independent adversarial fuzzing pending."),
    "AR-004": (P, ["sansqrit.AmplitudeDAG"], "Binary amplitude subtrees interned by exact bytes; no general symbolic arithmetic."),
    "AR-006": (P, ["sansqrit.matrix_codec.scalar_dictionary","sansqrit.AmplitudeDAG"], "Scalar/subtree identity; general expression algebra absent."),
    "AR-056": (P, ["sansqrit.tensor_tools.tensor_train"], "TT-SVD for explicit tensors including binary modes; no compressed-only QTT cross solver."),
    "AR-066": (P, ["sansqrit.tensor_tools.kron_apply"], "Matrix-free Kronecker application; full operator families pending."),
    "MR-009": (P, ["sansqrit.FactorState"], "Bounded entanglement component refusal; no generic low-rank approximation guarantee."),
    "MR-025": (P, ["sansqrit.FactorState","sansqrit.tensor_tools.tensor_train"], "Independent entangled components and TT rank reporting; full memory profiling pending."),
    "V2-077": (P, ["sansqrit.Emulator.run"], "On-demand merging of independent entangled factors; sparse fallback on resource refusal, not arbitrary dynamic migration."),
    "CMP-029": (A, ["sansqrit.compile_circuit"], "Deterministic identical artifact manifest for repeated bound fixture; deterministic routing."),
    "CMP-066": (A, ["sansqrit.compiler_passes.compress_single_qubit"], "Opt-in consecutive bound chains fused through MatrixEngine to U3 and phase."),
    "CMP-067": (A, ["sansqrit.compiler_passes.commute_cancel"], "Disjoint-wire inverse cancellation with measurement/label/control fences; default compiler pass."),
    "CMP-070": (P, ["sansqrit.compiler_passes.linear_map","sansqrit.compiler_passes.synthesize_linear"], "Exact GF(2) elimination; no optimum CNOT-count guarantee."),
    "CMP-094": (P, ["sansqrit.compiler.CompiledCircuit.run"], "Executable artifacts and reset-only dynamic fix; complete target fixture matrix pending."),
    "V2-011": (A, ["sansqrit.PassManager","sansqrit.compile_circuit"], "Pass trace and exact equivalence verification in scoped tests."),
    "LUT-07": (P, ["sansqrit.compile_circuit"], "Disjoint cancellation; no full canonical expression normal form."),
    "AR-210": (P, ["sansqrit.compiler_passes.commute_cancel","sansqrit.schedule_circuit"], "Disjoint commutation and dependency scheduling only."),
    "GL-009": (P, ["sansqrit.generate_code"], "Valid JSON-loaded Python plus request options; formal usability benchmark pending."),
    "V2-045": (A, ["sansqrit.DeviceProfile"], "Versioned profile schema, seconds, calibration age check and synthetic flag."),
    "CMP-149": (P, ["sansqrit.DeviceProfile"], "Validated programmatic schema; no visual editor."),
    "V2-049": (P, ["sansqrit.device_profile.thermal_relaxation"], "Analytic zero-temperature T1/T2 channel; scheduling-dependent idle integration pending."),
    "V2-025": (P, ["sansqrit.quantum.gradient"], "Adjoint then supported shift/finite differences; reported method/evaluations, no calibrated cost model."),
    "V2-026": (A, ["sansqrit.quantum.jacobian","sansqrit.quantum.hessian"], "Bounded Jacobian and central-difference Hessian; analytic fixture."),
    "V2-036": (P, ["sansqrit.quantum.natural_gradient"], "Fubini-Study finite-difference metric, regularized direction; finite-shot method pending."),
    "GL-057": (P, ["sansqrit.quantum.natural_gradient"], "Local analytic fixture; held-out QML comparison pending."),
    "AR-222": (P, ["sansqrit.quantum.natural_gradient"], "Exact-state reference objective and finite-difference metric; training benchmark pending."),
    "QML-023": (A, ["sansqrit.quantum.natural_gradient"], "Regularized small-system metric and analytic direction checked."),
    "V2-091": (A, ["sansqrit.quantum.deutsch_jozsa_table"], "General bounded Boolean truth-table oracle with constant/balanced promise validation."),
    "V2-103": (P, ["sansqrit.quantum.increment"], "Ancilla-free constant modular addition; general variable arithmetic library pending."),
    "AR-082": (P, ["sansqrit.quantum.repetition_experiment"], "Independent bit-flip majority experiment with exact binomial reference and Wilson interval, not full circuit decoder."),
    "AR-129": (P, ["sansqrit.quantum.lindblad"], "Bounded time-independent Lindblad matrix exponential with analytic amplitude decay."),
    "CG-020": (P, ["sansqrit.quantum.lindblad"], "Small dense Lindblad reference, not general time-dependent solver."),
    "AR-131": (P, ["sansqrit.quantum.apply_channel"], "CPTP Kraus representation bounded to 16-dimensional channel."),
    "AR-132": (P, ["sansqrit.quantum.kraus_to_choi","sansqrit.quantum.choi_to_kraus"], "Validated dense representation; benchmarks pending."),
    "AR-133": (P, ["sansqrit.quantum.pauli_transfer"], "Three-qubit dense channel transfer reference; hardware estimation pending."),
    "AR-250": (P, ["sansqrit.quantum.povm_probabilities"], "Exact POVM probabilities; shot estimators and uncertainty pending."),
    "AR-256": (P, ["sansqrit.quantum.mutual_information"], "Exact bounded-state reference; observational estimation pending."),
    "AR-257": (P, ["sansqrit.quantum.negativity"], "Exact bounded partial-transpose measure; shot estimation pending."),
    "AR-269": (P, ["sansqrit.quantum.entanglement_swapping"], "Ideal coherent Bell swapping and measured computed fidelity; network latency/noise pending."),
    "AR-306": (P, ["sansqrit.quantum.entropy"], "Dense exact subsystem entropy; complexity prediction calibration pending."),
    "AR-307": (P, ["sansqrit.quantum.schmidt"], "Schmidt singular values; predictor calibration pending."),
    "DATA-006": (P, ["sansqrit.data_flows.sqlite_batches"], "Read-only SQLite snapshot and bounded rows; remote SQL adapters pending."),
    "DATA-024": (A, ["sansqrit.TransformPlan"], "Versioned replayable select/rename/fill/scale/equality-filter transformations."),
    "DATA-043": (A, ["sansqrit.EventWindows"], "Explicit watermarks and late-event rejection; deterministic out-of-order fixture."),
    "DATA-044": (A, ["sansqrit.EventWindows.advance"], "Tumbling windows with count/sum/mean."),
    "DATA-045": (P, ["sansqrit.EventWindows.add"], "Bounded event and window counts with explicit refusal, not byte-hard backpressure."),
    "DATA-051": (P, ["sansqrit.EventWindows.add"], "In-memory duplicate IDs rejected or ignored; no durable transactional exactly-once processing."),
    "GL-016": (P, ["sansqrit.optimization_tools.binary_frontier"], "Exact small binary Pareto reference; general solver benchmark pending."),
    "GL-017": (P, ["sansqrit.optimization_tools.robust_binary"], "Finite-scenario minimax enumeration; general uncertainty sets pending."),
    "GL-020": (P, ["sansqrit.optimization_tools.repair_binary"], "Lexicographic binary repair with frozen decisions; enterprise override workflows pending."),
    "REV-016": (P, ["sansqrit.optimization_tools.repair_binary"], "Supports frozen decisions across caller-provided updates; rolling scheduler pending."),
    "REV-017": (P, ["sansqrit.optimization_tools.robust_binary"], "Finite-scenario worst-cost solution; general robust solver pending."),
    "REV-018": (P, ["sansqrit.optimization_tools.binary_frontier"], "Nondominated feasible binary reference; large continuous/MILP frontier pending."),
    "QML-002": (P, ["sansqrit.ml_tools.split_indices"], "Seeded disjoint random, group or chronological splits; combined policy and exhaustive leakage tests pending."),
    "QML-003": (P, ["sansqrit.ml_tools.Standardizer"], "Serializable train-only standardization; generalized preprocessing DAG pending."),
    "GL-048": (P, ["sansqrit.ml_tools.nystrom_features"], "Reusable landmark mapping; gradients and held-out comparison pending."),
    "QML-009": (P, ["sansqrit.ml_tools.amplitude_circuit"], "Known normalized state via bounded explicit unitary; scalable sparse preparation/depth pending."),
    "V2-170": (P, ["tools/release_inventory.py"], "Local direct dependency SBOM and checksums; signed CI, vulnerability and full transitive scan pending."),
    "V2-176": (P, ["tools/release_inventory.py"], "Direct dependency license metadata where declared; legal review and full dataset/license audit pending."),
    "GL-084": (P, ["tools/release_inventory.py"], "Direct dependency inventory; complete optional/transitive SBOM pending."),
    "IND-025": (P, ["health.clinical_trial_site_allocation"], "Deterministic administrative enrollment MILP; no trial-site clinical qualification or quantum comparison."),
    "IND-052": (P, ["mobility.charging_coordination"], "Slot energy dispatch LP; no grid flow dynamics or QUBO comparison."),
    "IND-054": (P, ["aerospace.aircraft_cargo_loading"], "Aggregate mass/volume knapsack; aircraft balance, safety certification, quantum benchmark pending."),
    "IND-086": (P, ["agriculture.crop_planning"], "Deterministic crop area LP; agronomic rotation and quantum benchmark pending."),
    "IND-110": (P, ["technology.advertising_allocation"], "Linear budget allocation; nonlinear response, held-out data and quantum benchmark pending."),
})
STATUS.update({
    "CMP-113": (P, ["sansqrit.compiler_exports.sdk_source"], "Generated Qiskit source embeds strict QASM2 subset; target SDK execution not tested here."),
    "CMP-114": (P, ["sansqrit.compiler_exports.qpy_bytes"], "Optional Qiskit QPY serializer, unavailable in local environment; external round-trip not tested."),
    "CMP-116": (P, ["sansqrit.compiler_exports.sdk_source"], "Generated Cirq source embeds strict QASM2 subset; Cirq importer compatibility not tested here."),
})

# Alpha 6 changes are maintained separately for traceable release deltas.
from .status_a6 import CHANGES as _A6_CHANGES
STATUS.update(_A6_CHANGES)

# Alpha 7 scoped additions; preserve all previous roadmap rows and acceptance criteria.
from .status_a7 import CHANGES as _A7_CHANGES
STATUS.update(_A7_CHANGES)

from .status_a8 import CHANGES as _A8_CHANGES
STATUS.update(_A8_CHANGES)

from .status_a9 import CHANGES as _A9_CHANGES
STATUS.update(_A9_CHANGES)

from .status_a10 import CHANGES as _A10_CHANGES
STATUS.update(_A10_CHANGES)

from .status_a11 import CHANGES as _A11_CHANGES
STATUS.update(_A11_CHANGES)

from .status_a12 import CHANGES as _A12_CHANGES
STATUS.update(_A12_CHANGES)

from .status_a13 import CHANGES as _A13_CHANGES
STATUS.update(_A13_CHANGES)

from .status_a14 import CHANGES as _A14_CHANGES
STATUS.update(_A14_CHANGES)

from .status_a15 import CHANGES as _A15_CHANGES
STATUS.update(_A15_CHANGES)

from .status_a16 import CHANGES as _A16_CHANGES
STATUS.update(_A16_CHANGES)

from .status_a17 import CHANGES as _A17_CHANGES
STATUS.update(_A17_CHANGES)

from .status_a18 import CHANGES as _A18_CHANGES
STATUS.update(_A18_CHANGES)

from .status_a19 import CHANGES as _A19_CHANGES
STATUS.update(_A19_CHANGES)

from .status_a20 import CHANGES as _A20_CHANGES
STATUS.update(_A20_CHANGES)

from .status_a21 import CHANGES as _A21_CHANGES
STATUS.update(_A21_CHANGES)

from .status_a22 import CHANGES as _A22_CHANGES
STATUS.update(_A22_CHANGES)

from .status_a23 import CHANGES as _A23_CHANGES
STATUS.update(_A23_CHANGES)
from .status_a24 import CHANGES as _A24_CHANGES
STATUS.update({k: v for k, v in _A24_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A24_CHANGES.items() if k in GAPS})
from .status_a25 import CHANGES as _A25_CHANGES
STATUS.update({k: v for k, v in _A25_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A25_CHANGES.items() if k in GAPS})
from .status_a26 import CHANGES as _A26_CHANGES
STATUS.update({k: v for k, v in _A26_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A26_CHANGES.items() if k in GAPS})
from .status_a27 import CHANGES as _A27_CHANGES
STATUS.update({k: v for k, v in _A27_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A27_CHANGES.items() if k in GAPS})
from .status_a28 import CHANGES as _A28_CHANGES
STATUS.update({k: v for k, v in _A28_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A28_CHANGES.items() if k in GAPS})
from .status_a29 import CHANGES as _A29_CHANGES
STATUS.update({k: v for k, v in _A29_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A29_CHANGES.items() if k in GAPS})
from .status_a30 import CHANGES as _A30_CHANGES
STATUS.update({k: v for k, v in _A30_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A30_CHANGES.items() if k in GAPS})
from .status_a31 import CHANGES as _A31_CHANGES
STATUS.update({k: v for k, v in _A31_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A31_CHANGES.items() if k in GAPS})
from .status_a32 import CHANGES as _A32_CHANGES
STATUS.update({k: v for k, v in _A32_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A32_CHANGES.items() if k in GAPS})
from .status_a33 import CHANGES as _A33_CHANGES
STATUS.update({k: v for k, v in _A33_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A33_CHANGES.items() if k in GAPS})
from .status_a34 import CHANGES as _A34_CHANGES
STATUS.update({k: v for k, v in _A34_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A34_CHANGES.items() if k in GAPS})
from .status_a35 import CHANGES as _A35_CHANGES
STATUS.update({k: v for k, v in _A35_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A35_CHANGES.items() if k in GAPS})
from .status_a36 import CHANGES as _A36_CHANGES
STATUS.update({k: v for k, v in _A36_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A36_CHANGES.items() if k in GAPS})
from .status_a37 import CHANGES as _A37_CHANGES
STATUS.update({k: v for k, v in _A37_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A37_CHANGES.items() if k in GAPS})
from .status_a38 import CHANGES as _A38_CHANGES
STATUS.update({k: v for k, v in _A38_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A38_CHANGES.items() if k in GAPS})
from .status_a39 import CHANGES as _A39_CHANGES
STATUS.update({k: v for k, v in _A39_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A39_CHANGES.items() if k in GAPS})
from .status_a40 import CHANGES as _A40_CHANGES
STATUS.update({k: v for k, v in _A40_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A40_CHANGES.items() if k in GAPS})
from .status_a41 import CHANGES as _A41_CHANGES
STATUS.update({k: v for k, v in _A41_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A41_CHANGES.items() if k in GAPS})
from .status_a42 import CHANGES as _A42_CHANGES
STATUS.update({k: v for k, v in _A42_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A42_CHANGES.items() if k in GAPS})
from .status_a43 import CHANGES as _A43_CHANGES
STATUS.update({k: v for k, v in _A43_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A43_CHANGES.items() if k in GAPS})
from .status_a44 import CHANGES as _A44_CHANGES
STATUS.update({k: v for k, v in _A44_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A44_CHANGES.items() if k in GAPS})
from .status_a45 import CHANGES as _A45_CHANGES
STATUS.update({k: v for k, v in _A45_CHANGES.items() if k not in GAPS})
GAPS.update({k: v for k, v in _A45_CHANGES.items() if k in GAPS})
