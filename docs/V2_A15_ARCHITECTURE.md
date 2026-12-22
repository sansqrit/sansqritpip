# Sansqrit v2 alpha 15 — selected execution and verified compilation

## Matrix Intelligence Core
* `MatrixEngine().coordinate_query()` returns a bounded evaluator for immutable matrix-expression DAGs. `query(expr, [(row,col),...])` evaluates requested entries by sparse row/column intersection, using exact-byte leaf fingerprints and independent cache keys for each expression and coordinate. It never materializes the full composite. Logical cache entries, work and structural support are bounded; arbitrary dense products can still require exponential arithmetic.
* `Emulator().selected_state(circuit, bases, observables)` runs exact selected tensor contractions for amplitudes and for Pauli overlaps via U† P U. A shared topology plan is used for requested basis outputs. The 500-wire GHZ/product/line-graph suite compares to analytic answers; high-support full-state expansion is refused.
* `Emulator().optimized_amplitude(circuit,basis)` compares greedy and several alternative tensor contraction order heuristics. Exact small-state reference is independent. Models peak/live tensor elements and arithmetic, not actual process RSS.

## Compiler and emulator
* `PersistentTemplates(path).sweep(circuit, rows, target=...)` persists data-only compiled symbolic templates. Cache identity includes full expression tree, target, version, options and caller-supplied tenant. Binding is fresh, and exact reference verification is on by default (small static/dynamic circuits only). SQLite logical bytes and entries are bounded. Checksums detect corruption but do not authenticate hostile writers; authenticate tenant outside the SDK.
* `linear_superopt(circuit)` performs exact BFS shortest CNOT synthesis for contiguous CNOT/SWAP blocks on 2–4 wires. Cost counts SWAP as three CNOTs; no directed topology or general universal synthesis claim. `defer_measurements(circuit)` transfers supported classical conditions to quantum controls and verifies full quantum instruments; rejects reset, overwritten records and arbitrary measured-wire use.
* `Emulator().timed_density(circuit,durations,relaxation)` applies Markovian T1/T2 idle channels and optional gate-local CPTP/noisy readout. Each wire's tuple is (T1,T2[,ground population]), all times in seconds. Gate durations schedule operations; only idle intervals and explicit post-gate channels are noisy. Static gates and terminal measurements only; no pulse/time-dependent gate dynamics or physical device calibration.

## Algorithms and QML
* `science_a15.modular_add(width)` is an ancilla-free reversible modulo 2**width adder, with inverse subtraction. Explicit multi-control gates may be expensive to lower. `verify_adder` independently exhausts small truth tables.
* `science_a15.isometry_complete(columns)` completes a small orthonormal isometry into a dense local unitary, not native hardware synthesis.
* `science_a15.bb84` and `e91` are educational Monte Carlo QBER/CHSH reference models, not cryptographic implementations.
* `ml_a15.NystromQuantum` selects train-only landmarks and converts fidelity Gram values to PSD-projected features. `heldout_nystrom` compares fixed-ridge approximated and exact kernels against RBF, reports error and pair counts; optional sampled kernel executes local circuits. No hardware or commercial advantage claims.

## Data and business
* `data_a15.mapping_preview` reports candidate ambiguity and missing required mappings. Explicit user overrides and validated source/output hashes preserve provenance.
* `data_flows.sqlite_batches(...,allowed_columns=...)` enforces exact local table/column read allowlist including WHERE predicates, plus read-only connection, query-only and authorizer. No remote authentication.
* `business_a15.infeasibility_certificate` emits numerical LP-relaxation Farkas certificate only if residual, normalization and contradictory weighted RHS are verified. It must not be claimed for purely integer contradictions. `conflict_rows` uses bounded solver calls for deletion-minimal conflicts with fixed variable bounds. `repair_binary` verifies minimum Hamming-distance binary repair and secondary original objective while respecting hard constraints/pins.
* `release_a15.dependency_inventory` and `artifact_manifest` capture declared installed dependency metadata and file digest; no claim of legal or vulnerability clearance.

## Validation
Run `python -m unittest discover -s tests -p 'test_a15_development.py' -v`, then `python tools/validate_a15.py evidence.json`. The release register tracks 300 selected outstanding entries, excluding all Alpha 14 selected IDs. External SDK/device tests and arbitrary-scale production validation remain separate gates. Timings are local synthetic, not guaranteed speedups.
