"""A20 evidence-backed acceptance closure; every changed ID was partial."""
CHANGES={}
def add(ids,apis,note):
    for key in ids.split():CHANGES[key]=("available",["sansqrit."+a for a in apis.split()],note)
add("LUT-11 MS-010","matrix_a20.encode_row matrix_a20.decode_row matrix_a20.storage_benchmark",
    "Versioned sub-byte packed deltas and exact-byte complex value dictionary, 16/64/500-bit clustered and random support with repeated/unique values; actual metadata-inclusive encoded bytes, encode/decode latency and physical SQLite file bytes. No universal compression claim.")
add("LUT-12 MS-009","matrix_a20.SparseChunkStore matrix_engine.MatrixEngine.sparse_chunk_store matrix_a20.chunk_formula_plan",
    "Atomic immutable SHA-256 row-chunk CAS with versioned manifest; exact first/last/seeded random 500-bit row/column retrieval, deduplication, quota rollback, corrupt root/chunk and unsupported row version rejection. Structure-only selected formula plan rebinds changed numeric contents after touched pattern validation.")
add("ME-051","matrix_engine.MatrixEngine.formula_source matrix_a20.formula_source",
    "Retained selected formula shows exact A[0,0]*B[0,0] + A[0,1]*B[1,0] terms with coordinate and slot provenance; distinguishes structural zero from outside-plan output.")
add("MS-021 ME-061","matrix_engine.MatrixEngine.implicit_gate matrix_a20.ImplicitGate matrix_a20.chunk_formula_plan",
    "Generic local-unitary embedded selected entries and sparse application checked against dense small reference; 500-wire GHZ via H and 499 CNOT local recipes with peak support two, full norm and source recipe evidence; selected 2^500 sparse product and changed coefficients. Prior implicit Kronecker recipes retained. No arbitrary dense 500q claim.")
add("QML-007","qml_a20.chronological_windows qml_a20.forecast_backtest",
    "Explicit target index, past-only input/horizon, chronological train/validation/test and train-only scaler; future mutation leaves train data and selected hyperparameters unchanged. Walk-forward actual past values assumed.")
add("QML-008 QML-010","qml_a20.basis_map qml_a20.feature_map",
    "Validated binary basis and RY angle encodings; reupload and IQP H-diagonal-H with data-driven nearest-neighbor ZZ phases; independent one/two-wire analytic matrix and probability checks, map depth and pair fidelity across repetitions.")
add("QML-009","qml_a20.sparse_preparation",
    "Sparse prefix-conditional rotation synthesis plus clean ancilla phase kickback. Arbitrary normalized complex sparse vectors up to 32 data wires; bounded gate/support work; small dense and larger sparse numerical checks, fidelity, depth and roundoff discard recorded. Logical multi-controls, not hardware decomposition.")
add("QML-019","qml_a20.verified_adjoint",
    "Seeded small random parameter bindings, adjoint vs independent shift, explicit rejection of noise and unsupported analytic gates.")
add("QML-021","qml_a20.gradient_benchmark",
    "Ordered two-thread gradient execution vs sequential with identical seed schedule, exact observed equality, separate cold/warm timing, traced Python allocation and shot/circuit accounting. No speedup assertion.")
add("QML-022","qml_a20.adaptive_study",
    "Multiple non-eigenstate widths and repeated independent seeds against exact expectation; checkpoint-union Hoeffding target and explicit insufficient-shot outcome with total shots.")
add("QML-025 AR-219 AR-238","qml_a20.gradient_variance_study",
    "Seeded finite circuit family 2/4/6 wires, shot and independent analytic gradient variance, bootstrap descriptive uncertainty, repeated seeds, shot/circuit cost, timed probe and classical tanh gradient comparator. Explicitly inconclusive asymptotic plateau diagnosis; not a universal training theorem.")
add("QML-036","qml_a20.forecast_backtest",
    "Held-out chronological one-step forecast projected quantum observable ridge vs tuned linear ridge and persistence. RMSE/MAE, validation-only selection, empirical validation residual 90th percentile and held-out descriptive coverage, not guaranteed time-series confidence.")
add("QML-041 V2-042 AR-230","qml_a20.born_train",
    "Train native conditional-RY Born probability model with actual optimizer and fixed train samples; independently held-out empirical data, seeded sampled outcomes, TV/KL/mode coverage versus categorical MLE and independent bit generator. Report time, circuit evaluations and shots; categorical baseline equally expressive, no advantage claim.")
add("DATA-041 DATA-046 DATA-051","stream_a20.SQLiteCDC.write stream_a20.SQLiteCDC.consume stream_a20.SQLiteCDC.read_outbox",
    "Actual SQLite insert/update/delete trigger log, atomic local sink and outbox/checkpoint; immutable request IDs prevent repeats after later changes, conflicting IDs rejected. Actual subprocess exit during transaction, reopen and verify rollback/replay with one committed outbox item per change. Local exactly-once only, external sink requires its own idempotency.")
add("DATA-042","stream_a20.write_ready stream_a20.read_atomic_inbox",
    "Bounded polling of trusted ready-file inbox with fsync and exclusive atomic publish protocol; incomplete partial files ignored, duplicate publication and mutation/oversize rejected. Cooperative producer and filesystem semantics required.")
add("AR-268 AR-269 AR-277 AR-189","network_a20.QuantumNetwork network_a20.teleport_link",
    "Routed bounded independent geometric link scheduling, exponential memory decoherence, swap failures/censoring, actual sampled Bell Pauli convolution and exact conditional visibility; arbitrary input noisy teleportation analytic fidelity/latency/attempts/classical-bit accounting, reference fixtures. Educational idealized model, no hardware network.")
add("AR-278","network_a20.bb84_link",
    "Educational BB84 with independent loss, intercept/resend and bit error; analytic sift and QBER comparison with Wilson interval, elapsed modeled time and classical bits; zero detections explicit. No secure key generation or security claim.")
add("AR-173 AR-174 AR-175","network_a20.graph_stabilizers network_a20.cluster_teleport",
    "Small chain/star/complete graph amplitudes and stabilizer eigenvalues independently checked; two one-bit cluster teleportations H squared with actual X-basis measurements and feed-forward, all four instrument branches and arbitrary complex state fidelity, gate/depth and state bytes.")
add("AR-100 AR-119 AR-127 V2-120","qec_a20.compile_steane qec_a20.verify_steane qec_a20.transversal_faults",
    "Typed Steane [[7,1,3]] transversal Clifford lowering X/Z/H/S/Sdg/CNOT/CZ/SWAP, source gate ranges, actual encoded isometry equality and leakage, exhaustive single input Pauli fault propagation per gate and perfect block recovery, latency and logical/physical gate/depth counts. Encoded inputs; not universal FT or noisy syndrome gadgets.")
add("AR-112","qec_a20.syndrome_extraction",
    "Actual reusable-ancilla H-controlled-P-H syndrome measurement on projected stabilizer code states, all single X/Y/Z faults for Steane and five-qubit code; deterministic Born outcomes vs symplectic syndromes and decoder logical result, measured latency; ideal ancilla only.")
add("AR-020 V2-083","cutting_a20.cut_observable",
    "4/6/8q one-CNOT cut observable reconstruction via four bra-ket products and actual local Pauli Born samples, exact dense reference, shot count, partition sizes, coefficient error propagation, traced allocation and runtime vs dense; unsupported multi-cut rejected.")
add("V2-082 MR-012","heisenberg_a20.observable_query",
    "Bounded multi-Pauli near-Clifford Heisenberg expansion, backward identity causal-cone skip, exact dense comparison with connected/disconnected cases, timing/traced memory, 499 of 500 unrelated gates skipped, explicit opt-in term truncation with L1 discarded-operator bound; fail closed on exact cap.")
add("AR-149","control_a20.echo_experiment",
    "Finite detuned pulse echo versus matched elapsed idle, adaptive evolution versus independent matrix exponentials with fidelity, convergence and trace/PSD checks.")
add("AR-150","control_a20.grape_benchmark",
    "Seeded two-axis target under drift, actual L-BFGS-B GRAPE, independent central-difference gradients and matrix exponential fidelity/physical unitarity, time and costs. Synthetic control.")
add("AR-153","control_a20.drag_experiment",
    "Three-level anharmonic model with Gaussian and derivative quadrature, actual bounded beta optimization; no-DRAG baseline, refined propagation, leakage and excitation probability with norm and convergence. No device calibration.")
add("AR-156","control_a20.adiabatic_experiment",
    "Adaptive finite linear Hamiltonian schedule, sampled eigenvalue gap, initial/final ground reference, duration sweep, convergence and physical validation, density bytes and evaluation budget. Sampled gap not continuous certificate.")
