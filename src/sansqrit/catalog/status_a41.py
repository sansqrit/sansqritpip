"""A41: verified closures. Tests are in tests/test_a41_*.py."""
CHANGES = {}


def add(ids, apis, note, status="available"):
    for key in ids.split():
        CHANGES[key] = (status, ["sansqrit." + a for a in apis.split()], note)


add("AR-005", "egraph_a41.saturate_optimize", "E-graph over gate lists; each rule checked as a matrix, small results against the source. Runtime, memory and growth recorded. Stops at limits: not optimal, and slow on long circuits.")
add("AR-214", "certificate_a41.compile_with_proof certificate_a41.check_certificate", "Compiled circuit with rewrite steps that a separate checker replays on small windows, also on 200 qubits; gate, depth and time reported. Floating point; unsigned; no proof assistant.")
add("AR-218", "cost_a41.CostModel cost_a41.fit_cost_model cost_a41.choose_circuit cost_a41.optimize_for", "Gate and idle errors fitted to simulated noisy circuits predict unseen ones better than gate counts; drives choice and rewriting with equality checks. No hardware calibration used.")
add("V2-010", "qir_a41.qir_adapt", "QIR for base, adaptive and Helios targets; our profile checker, LLVM's verifier and Quantinuum's qir-qis run when installed, and a missing one is reported as not run.")
add("GL-108", "qir_a41.QirDevice qir_a41.check_conformance qir_a41.qir_round_trip", "Exact round trips of a 14-circuit workload, threshold 1e-9; violations of a written device description are named; Q# output is read. No device was asked. No loops on measurements.")
add("GL-102", "dynamic_a41.DynamicDevice dynamic_a41.validate_dynamic", "Measurement, reset, branches and loops against a written device description, with warnings and exact OpenQASM 3 and QIR round trips to 6 qubits. No device was asked; QIR has no loops.")
add("V2-154", "tket_a41.tket_compile", "TKET places and routes; connections, gate counts and equivalence (to 10 qubits, or probabilities to 8) are checked here. Sparse graphs often raise gate counts.")
add("V2-130", "budget_a41.error_budget budget_a41.error_dashboard budget_a41.trotter_bound", "Known bounds and unknown terms of each approximate mode in a text or HTML table; bounds compared with exact values. Grid networks, sampled stabilizer sums and photon cutoff say unknown.")
