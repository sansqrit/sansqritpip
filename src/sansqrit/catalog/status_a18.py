"""A18 completed acceptance only; no partial promotions."""
CHANGES={}
def add(ids,apis,note):
    for key in ids.split():CHANGES[key]=("available",["sansqrit."+a for a in apis.split()],note)

add("ADD-018", "matrix_engine.MatrixEngine.numeric_session matrix_a18.NumericSession.evaluate",
    "Repeated bound structural content returns the same immutable MatrixResult object; changed content misses. Authenticated local handles and byte-limited lookup.")
add("API-026 DATA-033", "matrix_a18.NumericSession.evaluate matrix_engine.MatrixEngine.numeric_session",
    "Verified changed C in (A@B)@C recomputes exactly changed leaf and parent; unaffected A@B result reused. Value/digest and independent NumPy reference checked.")
add("API-028", "matrix_a18.TenantMatrixCache matrix_engine.MatrixEngine.tenant_cache",
    "Trusted local provisioning creates separate per-tenant caches with random bearer tokens, explicit revoke, denial of cross-token and cross-session handle resolution, no warm reuse after reprovision or changed bindings. External identity federation outside the local cache contract.")
add("ADD-021 LUT-16", "matrix_a18.NumericSession.evaluate matrix_a18.NumericSession.stats",
    "Reproducible 64x64 nested-product and four-qubit PQC benchmarks, disabled/LRU/priority modes, cold and warm samples, median/p95, actual process peak RSS including interpreter, Python traced bytes, charged work, hits/misses, independent NumPy/native reference errors. No blanket acceleration claim.")
add("COM-010", "matrix_a18.NumericSession.evaluate matrix_a18.CircuitExpressionPlan.run",
    "End-to-end numeric nested-product and PQC cache-disabled vs LRU vs work-priority execution, full fresh/repeated/changed binding results, memory, misses and reference parity recorded.")
add("LUT-05", "matrix_a18.NumericSession.evaluate matrix_a18.NumericSession.stats",
    "Actual operation-result compute table, immutable byte-backed values, bounded logical bytes and entry count, cold/warm exactness, disabled path, eviction and oversize admission refusal tested.")
add("LUT-18", "matrix_a18.NumericSession.evaluate tensor_a18.TensorSession",
    "Negative controls for excessive shape, work, nodes, workspace, cancelled request, invalid binding, 500-wire dense identity refused; exact structured 500-wire tensor query accepted. Honest benchmark includes native comparison and overhead.")
add("ME-057", "matrix_a18.NumericSession.evaluate matrix_engine.MatrixEngine.numeric_session",
    "In-memory per-node evaluation with cold/warm binding and numeric-evaluation intervals reported separately. No IO per gate term; process RSS and native comparison measured.")
add("AR-006", "matrix_a18.CircuitExpressionPlan matrix_a18.NumericSession.evaluate",
    "Canonical bound DAG hashes share immutable result handles and invalidate dependencies; 2–6 wire PQC states/gradients compared with native tangent simulator, unique nodes/payload/shape, runtime and peak traced/process memory recorded.")
add("ME-047 CG-023", "matrix_engine.MatrixEngine.circuit_expression matrix_a18.CircuitExpressionPlan",
    "Stable symbolic gate slots, balanced noncommutative expression DAG and native parameter IDs retained, reusable multiple binding and analytic rotation/phase derivative tests. PersistentTemplates remains optional compiler template path.")
add("ME-048 REV-037 REV-038", "matrix_a18.NumericSession.jvp matrix_a18.rotation_block matrix_a18.CircuitExpressionPlan.run",
    "True analytic directional matrix-expression differentiation through products, tensor products, sums, adjoints and block diagonals; nonlinear shared RX and PQC gradients tested against independent finite differences/native analytic state tangents after parameter updates.")
add("CMP-082", "matrix_a18.CircuitExpressionPlan.run matrix_engine.MatrixEngine.circuit_expression",
    "PQC noiseless expectation and state/observable Jacobians match native analytic tangent implementation on small circuits; exact bounded full-matrix DAG backend with reusable symbolic local gate slots.")
add("CMP-081", "compiler_a18.verified_gradient_compile compiler_a18.fuse_parametric",
    "Real symbolic same-axis fusion retains nonlinear/shared input IDs; original and compiled analytic gradients, states and independent finite-difference expectation agree at multiple bindings.")
add("API-016", "compiler_a18.parameter_sweep emulator.Emulator.parameter_sweep",
    "Validated ordered parameter batch with sampler or estimator, optional persistent compiler templates, deterministic seed and bound reference parity with independent calls. Invalid unbound row refused before executing any row.")
add("CMP-071 AR-207", "compiler_a18.optimize_phase_regions compiler_a8.extract_phase_polynomial",
    "Seeded mixed static CNOT/phase region extraction/resynthesis checked independently on every basis word and exact full-unitary incl global phase. Gate/depth/count/resource metrics and compilation time reported; no worse weighted candidate selected.")
add("V2-112", "science_a18.prepare_state",
    "Native RY/RZ/CNOT Gray-code state preparation for arbitrary normalized complex amplitudes and nonnegative probabilities, 1–8 wires, exact-phase fidelity/depth/entanglers; invalid probability/normalization and width rejected.")
add("CMP-038 V2-103", "science_a18.arithmetic science_a18.verify_arithmetic",
    "Native X/CNOT/Toffoli modular addition/subtraction, multiply-accumulate and less-than oracle. Exhaustive data truth tables widths 1–4, all basis statevector parity widths 1–2, explicit clean scratch count and cleanup; declared width cap 5.")
add("V2-056", "science_a18.teleport_report quantum.textbook.teleport_state",
    "Arbitrary normalized complex input teleportation: independent exact Choi instrument four branches, each probability 1/4 and correct reduced Bob density, trajectory fidelity and branch frequency fixture match feed-forward.")
add("AR-007", "tensor_a18.TensorSession tensor_a15.optimize_plan",
    "Exact doubled-network baseline/multi-heuristic contraction order with no worse selected work, seeded dense references, actual intermediate shape/payload checks, runtime, peak traced/process memory, topology growth and planner overhead.")
add("CG-007 COM-011", "tensor_a18.TensorSession.expectation tensor_a18.TensorSession.marginal emulator.Emulator.tensor_session",
    "Direct compressed ket/bra Pauli and projector contractions with no expanded state; random entangled widths 2–6 match independently computed native exact means/marginals; 500-wire product fixture and resource refusal.")
add("CG-014 CG-015 CMP-098 V2-078", "tensor_a18.TensorSession.report tensor_a18.TensorSession.sample emulator.Emulator.tensor_session",
    "Exact CPU tensor network from static circuit, plan reused for conditional-prefix sampling and observables. All edge bond dimensions 2, no truncation, predicted/live measured intermediate payload and work equal; sample distribution compared to dense reference on random circuits, emitted limits and 500-wire structured fixture.")
