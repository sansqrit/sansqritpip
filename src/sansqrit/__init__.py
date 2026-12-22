"""Sansqrit: quantum DSL, simulators and verified decision functions with classical baselines.

2.0.0a1 adds the V2 platform layer: typed contracts, a function registry
(``sq.search/describe/plan/get/run``), Problem IR and QUBO transforms, HiGHS and
OR-Tools solver adapters, decision functions (routing, rostering, job shop,
portfolio, LP/MILP, DC optimal power flow, MaxCut, knapsack, QUBO), job lifecycle
with local state and artifact stores, cost and resource preflight, evidence
passports, a typed circuit IR with symbolic parameters, primitives, gradients and
circuit-level algorithms, and a searchable catalog of every roadmap row.

    >>> import sansqrit as sq
    >>> r = sq.run("optimization.knapsack", values=[6, 5, 4], weights=[3, 2, 2], capacity=4)
    >>> r.objective
    9.0

The top-level package is intentionally lightweight. Heavy simulator backends
(NumPy MPS, density matrix, distributed workers, QEC, optional vendor SDKs)
are imported lazily so commands such as ``sansqrit --help`` and
``from sansqrit.dsl import translate`` stay fast and reliable.
"""
from __future__ import annotations

__version__ = "2.0.0a22"

_LAZY_EXPORTS = {
    "run_isolated": (".isolation_a22", "run_isolated"),
    "synthesize_unitary": (".synthesis_a22", "synthesize_unitary"),
    "prepare_state": (".synthesis_a22", "prepare_state"),
    "synthesize_clifford": (".synthesis_a22", "synthesize_clifford"),
    "lower_clifford_t": (".synthesis_a22", "lower_clifford_t"),
    "translate_basis": (".synthesis_a22", "translate_basis"),
    "sabre_route": (".routing_a22", "sabre_route"),
    "compare_routing": (".routing_a22", "compare_routing"),
    "timeline": (".routing_a22", "timeline"),
    "pauli_block": (".algorithms_a22", "pauli_block"),
    "transform_singular_values": (".algorithms_a22", "transform_singular_values"),
    "solve_linear_qsvt": (".algorithms_a22", "solve_linear_qsvt"),
    "simulate_hamiltonian": (".algorithms_a22", "simulate_hamiltonian"),
    "iterative_amplitude": (".algorithms_a22", "iterative_amplitude"),
    "count_marked": (".algorithms_a22", "count_marked"),
    "variational_imaginary_time": (".evolution_a22", "variational_imaginary_time"),
    "quantum_krylov": (".evolution_a22", "quantum_krylov"),
    "variational_linear_solver": (".evolution_a22", "variational_linear_solver"),
    "molecule": (".chemistry_a22", "molecule"),
    "uccsd": (".chemistry_a22", "uccsd"),
    "adapt_uccsd": (".chemistry_a22", "adapt_uccsd"),
    "dissociation_curve": (".chemistry_a22", "dissociation_curve"),
    "GaussianState": (".fermion_a22", "GaussianState"),
    "spin_model": (".fermion_a22", "spin_model"),
    "lattice_spectrum": (".fermion_a22", "lattice_spectrum"),
    "CSSCode": (".qec_a22", "CSSCode"),
    "DetectorModel": (".qec_a22", "DetectorModel"),
    "OSDDecoder": (".qec_a22", "OSDDecoder"),
    "UnionFindDecoder": (".qec_a22", "UnionFindDecoder"),
    "logical_error_rate": (".qec_a22", "logical_error_rate"),
    "threshold_experiment": (".qec_a22", "threshold_experiment"),
    "magic_state_plan": (".qec_a22", "magic_state_plan"),
    "check_backend": (".capability_a21", "check_backend"),
    "support_matrix": (".capability_a21", "support_matrix"),
    "run_aer": (".sdk_a21", "run_aer"),
    "run_cirq": (".sdk_a21", "run_cirq"),
    "run_braket_local": (".sdk_a21", "run_braket_local"),
    "run_stim": (".sdk_a21", "run_stim"),
    "to_stim": (".sdk_a21", "to_stim"),
    "memory_circuit": (".qec_a21", "memory_circuit"),
    "decode_memory": (".qec_a21", "decode_memory"),
    "write_sql": (".sql_a21", "write_sql"),
    "read_sql": (".sql_a21", "read_sql"),
    "transitive_sbom": (".supply_chain_a21", "transitive_sbom"),
    "scan_tree": (".supply_chain_a21", "scan_tree"),
    "observable_query": (".heisenberg_a20", "observable_query"),
    "SparseChunkStore": (".matrix_a20", "SparseChunkStore"),
    "ImplicitGate": (".matrix_a20", "ImplicitGate"),
    "encode_row": (".matrix_a20", "encode_row"),
    "decode_row": (".matrix_a20", "decode_row"),
    "chunk_formula_plan": (".matrix_a20", "chunk_formula_plan"),
    "formula_source": (".matrix_a20", "formula_source"),
    "storage_benchmark": (".matrix_a20", "storage_benchmark"),
    "basis_map": (".qml_a20", "basis_map"),
    "feature_map": (".qml_a20", "feature_map"),
    "sparse_preparation": (".qml_a20", "sparse_preparation"),
    "chronological_windows": (".qml_a20", "chronological_windows"),
    "forecast_backtest": (".qml_a20", "forecast_backtest"),
    "born_train": (".qml_a20", "born_train"),
    "adaptive_study": (".qml_a20", "adaptive_study"),
    "verified_adjoint": (".qml_a20", "verified_adjoint"),
    "gradient_benchmark": (".qml_a20", "gradient_benchmark"),
    "gradient_variance_study": (".qml_a20", "gradient_variance_study"),
    "SQLiteCDC": (".stream_a20", "SQLiteCDC"),
    "read_atomic_inbox": (".stream_a20", "read_atomic_inbox"),
    "write_ready": (".stream_a20", "write_ready"),
    "Link": (".network_a20", "Link"),
    "QuantumNetwork": (".network_a20", "QuantumNetwork"),
    "teleport_link": (".network_a20", "teleport_link"),
    "bb84_link": (".network_a20", "bb84_link"),
    "graph_stabilizers": (".network_a20", "graph_stabilizers"),
    "cluster_teleport": (".network_a20", "cluster_teleport"),
    "cut_observable": (".cutting_a20", "cut_observable"),
    "compile_steane": (".qec_a20", "compile_steane"),
    "verify_steane": (".qec_a20", "verify_steane"),
    "transversal_faults": (".qec_a20", "transversal_faults"),
    "syndrome_extraction": (".qec_a20", "syndrome_extraction"),
    "echo_experiment": (".control_a20", "echo_experiment"),
    "grape_benchmark": (".control_a20", "grape_benchmark"),
    "drag_experiment": (".control_a20", "drag_experiment"),
    "adiabatic_experiment": (".control_a20", "adiabatic_experiment"),

    "QuditCircuit": (".models_a19", "QuditCircuit"),
    "fock_convergence": (".models_a19", "fock_convergence"),
    "verified_evolution": (".dynamics_a19", "verified_evolution"),
    "rabi_ramsey": (".dynamics_a19", "rabi_ramsey"),
    "spectroscopy_benchmark": (".dynamics_a19", "spectroscopy_benchmark"),
    "stabilizer_benchmark": (".qec_a19", "stabilizer_benchmark"),
    "repetition_benchmark": (".qec_a19", "repetition_benchmark"),
    "repetition_distance": (".qec_a19", "repetition_distance"),
    "boundary_matching": (".qec_a19", "boundary_matching"),
    "compare_decoders": (".qec_a19", "compare_decoders"),
    "density_tomography": (".information_a19", "density_tomography"),
    "information_experiment": (".information_a19", "information_experiment"),
    "povm_sample": (".information_a19", "povm_sample"),
    "pure_qfi_pauli": (".information_a19", "pure_qfi_pauli"),
    "chsh_experiment": (".information_a19", "chsh_experiment"),
    "discrimination_experiment": (".information_a19", "discrimination_experiment"),
    "grouped_expectation": (".information_a19", "grouped_expectation"),
    "shadow_experiment": (".information_a19", "shadow_experiment"),
    "DDManager": (".weighted_dd", "DDManager"),
    "DDMatrix": (".weighted_dd", "DDMatrix"),
    "EventLog": (".durable_events", "EventLog"),
    "SmallCode": (".qec_research", "SmallCode"),
    "ConnectorRegistry": (".enterprise_tools", "ConnectorRegistry"),

    "AmplitudeDAG": (".decision_diagram", "AmplitudeDAG"),
    "FactorState": (".factor_backend", "FactorState"),
    "DeviceProfile": (".device_profile", "DeviceProfile"),
    "TransformPlan": (".data_flows", "TransformPlan"),
    "EventWindows": (".data_flows", "EventWindows"),

    "FormulaStore": (".matrix_engine", "FormulaStore"),
    "PassManager": (".compiler_passes", "PassManager"),
    "CompilerPass": (".compiler_passes", "CompilerPass"),
    "schedule_circuit": (".compiler_passes", "schedule"),
    "QuantumKernelModel": (".qml", "QuantumKernelModel"),
    "CheckpointStore": (".pipeline", "CheckpointStore"),
    "trotter_evolution": (".quantum.advanced", "trotter_evolution"),
    "state_tomography": (".quantum.advanced", "state_tomography"),
    "adjoint_gradient": (".quantum.advanced", "adjoint_gradient"),
    "noisy_density": (".quantum.advanced", "noisy_density"),
    "classical_shadows": (".quantum.advanced", "classical_shadows"),

    "MatrixEngine": (".matrix_engine", "MatrixEngine"),
    "SparseMatrix": (".matrix_engine", "SparseMatrix"),
    "MatrixStore": (".matrix_engine", "MatrixStore"),
    "CompilerTarget": (".compiler", "CompilerTarget"),
    "compile_circuit": (".compiler", "compile_circuit"),
    "decompile": (".compiler", "decompile"),
    "Emulator": (".emulator", "Emulator"),
    "run_pipeline": (".pipeline", "run_pipeline"),
    "iter_batches": (".pipeline", "iter_batches"),
    "kernel_experiment": (".qml", "kernel_experiment"),

    "QuantumEngine": (".engine", "QuantumEngine"),
    "EngineConfig": (".engine", "EngineConfig"),
    "bell_state": (".engine", "bell_state"),
    "ghz_state": (".engine", "ghz_state"),
    "Circuit": (".circuit", "Circuit"),
    "run_code": (".dsl", "run_code"),
    "run_file": (".dsl", "run_file"),
    "translate": (".dsl", "translate"),
    "QuantumRegister": (".types", "QuantumRegister"),
    "QubitRef": (".types", "QubitRef"),
    "SansqritError": (".errors", "SansqritError"),
    "SansqritSyntaxError": (".errors", "SansqritSyntaxError"),
    "SansqritRuntimeError": (".errors", "SansqritRuntimeError"),
    "QuantumError": (".errors", "QuantumError"),
    "StabilizerEngine": (".stabilizer", "StabilizerEngine"),
    "DensityMatrixEngine": (".density", "DensityMatrixEngine"),
    "HierarchicalTensorEngine": (".hierarchical", "HierarchicalTensorEngine"),
    "optimize_operations": (".optimizer", "optimize_operations"),
    "StabilizerCode": (".qec", "StabilizerCode"),
    "LogicalQubit": (".qec", "LogicalQubit"),
    "get_code": (".qec", "get_code"),
    "logical_qubit": (".qec", "logical_qubit"),
    "analyze_operations": (".planner", "analyze_operations"),
    "analyze_features": (".planner", "analyze_features"),
    "explain_backend_plan": (".planner", "explain_backend_plan"),
    "BackendPlan": (".planner", "BackendPlan"),
    "CircuitFeatures": (".planner", "CircuitFeatures"),
    "dense_memory_estimate": (".architecture", "dense_memory_estimate"),
    "execution_flow_mermaid": (".architecture", "execution_flow_mermaid"),
    "architecture_layers": (".architecture", "architecture_layers"),
    "doctor": (".diagnostics", "doctor"),
    "backends": (".diagnostics", "backends"),
    "troubleshoot": (".diagnostics", "troubleshoot"),
    "export_for_hardware": (".hardware", "export_for_hardware"),
    "hardware_targets": (".hardware", "hardware_targets"),
    "scenario_info": (".scenarios", "scenario_info"),
    "load_scenarios": (".scenarios", "load_scenarios"),
    "sample_scenarios": (".scenarios", "sample_scenarios"),
    "export_scenarios": (".scenarios", "export_scenarios"),
    # ---- 2.0 platform layer
    "search": (".registry", "search"),
    "describe": (".registry", "describe"),
    "plan": (".registry", "plan"),
    "get": (".registry", "get"),
    "run": (".registry", "run"),
    "list_functions": (".registry", "list_functions"),
    "generate_code": (".registry", "generate_code"),
    "compare_scenarios": (".registry", "compare_scenarios"),
    "register": (".registry", "register"),
    "DecisionFunction": (".registry", "DecisionFunction"),
    "Result": (".contracts", "Result"),
    "Plan": (".contracts", "Plan"),
    "EvidencePassport": (".contracts", "EvidencePassport"),
    "ExecutionMode": (".contracts", "ExecutionMode"),
    "ExecutionRequest": (".contracts", "ExecutionRequest"),
    "FunctionManifest": (".contracts", "FunctionManifest"),
    "Maturity": (".contracts", "Maturity"),
    "ProblemIR": (".problem", "ProblemIR"),
    "QUBO": (".problem", "QUBO"),
    "CircuitIR": (".quantum", "CircuitIR"),
    "Parameter": (".quantum", "Parameter"),
    "PauliSum": (".quantum", "PauliSum"),
    "Sampler": (".quantum", "Sampler"),
    "Estimator": (".quantum", "Estimator"),
    "evidence_pack": (".evidence", "evidence_pack"),
    "save_evidence_pack": (".evidence", "save_evidence_pack"),
    "replay": (".evidence", "replay"),
    "quote": (".preflight", "quote"),
    "load_table": (".data_io", "load_table"),
    "FeatureNotAvailableError": (".errors", "FeatureNotAvailableError"),
    "ResourceLimitExceeded": (".errors", "ResourceLimitExceeded"),
    "BudgetExceededError": (".errors", "BudgetExceededError"),
    "ValidationError": (".errors", "ValidationError"),
}

_LAZY_MODULES = {"interop","verification","matrix_a10","compiler_a10","ml_a10","industry_a10","tensor_a9","compiler_a9","qec_a9","control_a9","matrix_a9","qml_a9","interop_a9","commercial_a9","science_a9","tensor_a8", "qec_a8", "dynamics_a8", "qudit_a8", "compiler_a8", "compiler_a7", "palette_engine", "science_experiments", "qec_a7", "business_wizard", "provider_contracts", "weighted_dd", "durable_events", "qec_research", "enterprise_tools", "decision_diagram", "factor_backend", "matrix_codec", "tensor_tools", "data_flows", "device_profile", "optimization_tools", "ml_tools", "algorithms", "qec", "catalog", "jobs", "quantum", "solvers", "problem", "functions", "evidence",
                 "matrix_engine", "compiler", "emulator", "pipeline", "qml", "preflight", "data_io", "security", "contracts", "registry", "benchmarks", "decision"}

__all__ = sorted(["__version__", *_LAZY_MODULES, *_LAZY_EXPORTS.keys()])


def __getattr__(name: str):
    if name in _LAZY_MODULES:
        import importlib
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    if name in _LAZY_EXPORTS:
        import importlib
        module_name, attr = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
