## 2.0.0a47

- `MatrixEngine.fold`, `fold_circuit`, `deferred`, `folds`: folded matrices of any shape; exact numbers for whole numbers, fractions and Clifford+T; block views; tensor products factor by factor. Folded operands go through `multiply`.
- `multiply_adaptive`: new method `folded`; `auto` uses it where every other method would refuse and the operands fold well.
- Fixed: decision diagram products were forgotten after each call, also in `SubgraphCache`.
- Changed: Python plugins need `unsandboxed_python=True`; matrix tokens need a store and old self-contained matrix tokens are refused; every job record carries its tenant.
- `ibm_a47`: device snapshots, job seconds and a suppression comparison. Tested against a local stand-in, not on IBM hardware.
- `examples/python`: 525 self-checking programs in five areas, with `tools/run_examples.py` and a test that runs each of them.
- README rewritten to describe the current package.
- Fixed: `shor9`, `steane7`, and `five_qubit` encoders/decoders in `sansqrit.qec` now produce and invert the code states; `syndrome_circuit` handles mixed X/Y/Z stabilizers; `single_error_lookup_table` includes `Y` errors for non-CSS codes (keeping CSS lookup tables such as `shor9` unchanged).
- Fixed: CI `learning` job pins `numpy<2.6` for TensorFlow compatibility (`np.issubdtype` export error).
- Fixed: `zyz_angles` in `sansqrit.synthesis_a22` preserves `phi + lam` from diagonal entries so near-diagonal leaves no longer lose precision in `synthesize_unitary`.
- Fixed: CI `connectors` job sets `UCX_TLS=tcp,sm,self` to avoid MPICH/UCX `mana_0` init failures on GitHub Actions Ubuntu runners, and `test_a23_performance` uses a `1.5` ratio threshold matching `limit=0.5`.
- Fixed: `physics` CI job passes `--retry-all-errors` when fetching NIST ML-KEM vectors.

## 2.0.0a46

- `pilot_a46`: a pilot is promoted only with its owner, data rights, baseline, exit criteria and real evidence.
- `assurance_a46`, `wasm_a46` (new extra `plugins`): split manifests, revocation, model cards; signed, sandboxed WebAssembly plugins.
- `builder_a46`: the gate arithmetic the visual builder calls.
- Architecture, runbook and pilot playbook; contributing guide with a sample plugin and its checks.
- No roadmap row of the package changes status.

## 2.0.0a45

- `streams_a45`, `stores_a45`, `vault_a45`, `workspace_a45`: Kafka, MQTT, WebSocket and SSE, checkpoints, S3, InfluxDB, secrets, a tenant workspace.
- `devices_a45`, `providers_a45`: compile and replay on published IBM calibrations; CUDA-Q kernels; Azure Quantum; resource estimates.
- `supply_a45`, `research_a45`: licence and data review, experiments with baselines. New extras `streams`, `objects`, `vault`, `devices`, `azure`, `cudaq`.
- 19 acceptance rows completed; 72 remain partial, 23 not available, 28 outside the package.

## 2.0.0a44

- `editor_a44`: check `.sq` programs without running them; VS Code extension in `sansqrit/vscode`.
- 1 acceptance row completed; 79 remain partial, 35 not available, 28 outside the package.

## 2.0.0a43

- `science_a43`, `symbolic_a43`: QUBO/Ising reports, a lattice gauge study, a robust pulse, sensing, symbolic matrices.
- `cluster_a43`, `lowering_a43`: MPI, Dask and Ray; atom moves, waveforms and Quil-T against declared limits.
- `sources_a43`, `market_a43`: Delta, Iceberg, Kuzu and text sources; signed packages. New extras `symbolic`, `cluster`, `lakehouse`, `graph`, `sign`.
- 15 acceptance rows completed; 79 remain partial, 36 not available, 28 outside the package.

## 2.0.0a42

- `proofs_a42`, `override_a42`: exact proofs of infeasibility and objective limits; repair of manual changes.
- `drafting_a42`, `glossary_a42`, `workflow_a42`: problems from plain sentences, column mapping, a workflow builder page.
- `lessons_a42`, `distributed_a42`, `sbom_a42`, `sciformat_a42`, `quil_a42`; `docs/MATRIX_FORMAT.md`. New extras `science`, `quil`.
- 13 acceptance rows completed; 85 remain partial, 45 not available, 28 outside the package.

## 2.0.0a41

- `egraph_a41`, `certificate_a41`, `cost_a41`: equality saturation, compiled circuits with checkable steps, a fitted cost model.
- `qir_a41`, `dynamic_a41`: QIR for a target with validators and round trips; dynamic circuits against a device description.
- `tket_a41`: TKET compilation with connectivity and equivalence checks. `budget_a41`: error budgets with unknown terms.
- `MPSEngine` counts the cuts that removed values (`dropped_cuts`, `dropped_weight`). New extra `sansqrit[helios]`.
- 8 acceptance rows completed; 91 remain partial, 52 not available, 28 outside the package.

## 2.0.0a40

- `pathsum_a40`, `smt_a40`: equality of circuits for all inputs, by sums over paths and by satisfiability with checked proofs.
- `zx_a40`, `zh_a40`: ZX simplification with circuit extraction, and ZH diagrams for exact amplitudes.
- `stabilizer_train_a40`: states as a Clifford circuit applied to a tensor train (`structures_a29.MovingTrain` gained `move_to` and `apply_cores`).
- `hoare_a40`, `reversible_lang_a40`, `oracle_a40`: Hoare logic, a reversible language, oracles from formulas.
- New extra `sansqrit[smt]` (Z3).
- 8 acceptance rows completed; 94 remain partial, 57 not available, 28 outside the package.

## 2.0.0a39

- `contract_a39`: one description for REST, OpenAPI 3.1 and MCP, with a check for breaking changes. `gateway_a39`, `gateway_server_a39`, `client_a39`: the service, its network side and a client that repeats safely.
- `identity_a39`, `usage_a39`: company accounts with scoped rights; budgets, charges, refunds and comparison with bills.
- `operations_a39`: regions, service levels, backup and restore drills, releases and rollback, OpenTelemetry.
- `hybrid_a39`: checkpoints, failover, deadlines and reuse of counts. `service_cases_a39`: five measured cases.
- `admission_a39`: requests are planned in a process with limits on time and memory. `isolation_a22.cap_memory`: a process limits its own memory.
- Before publication two reviews found 24 faults in the service; all are repaired and have tests.
- `finance.derivative_pricing` and the functions with Pauli terms state the right type of their inputs in `describe`; so do `health.staff_rostering` and `retail.promotion_planning`.
- `cache_a31.admission_study` lets the policies take turns, so that a disturbance meets all of them (also in the last commit of 2.0.0a38).
- 20 acceptance rows completed; 98 remain partial, 61 not available, 28 outside the package.

## 2.0.0a38

- `gaussian_a38`, `scf_a38`, `correlation_a38`: integrals, Hartree-Fock, three density functionals, MP2, CCSD(T), exact and excited energies for H to Ne.
- `chemistry_a38`: molecules, files, shapes, vibrations, saddle points, reactions, error propagation, active spaces.
- `fermion_a38`: fermion algebra, four qubit mappings, swap networks, circuits of fermionic gates. `dmrg_a38`: ground states as tensor trains.
- `quantum_chemistry_a38`: cluster circuits, excited states, phase estimation and its cost. `materials_a38`: bands, superconductors, Hubbard chain.
- `chemistry_cases_a38`: fourteen questions from industry next to classical methods, and a lesson.
- Data: five basis sets from the Basis Set Exchange (BSD-3-Clause, text included).
- 29 acceptance rows completed; 98 remain partial, 81 not available, 28 outside the package.

## 2.0.0a37

- `automl_a37`: training with one call, four ways to load rows, errors of measured kernels, a benchmark that reports losses, one circuit in four frameworks.
- `quality_a37`: expressibility, entanglement and slopes, and whether they say anything about learning.
- `design_a37`: circuits that are grown, made smaller or searched for, with records that can be made again.
- `attention_a37`: attention from overlaps of states next to classical attention.
- `traingrad_a37`: derivatives through tensor trains with a limit for the error. `structures_a29.MovingTrain`: a train that gates act on.
- `pages_a37`: a circuit designer with named angles and a page of training runs. `keras_a37`: a TensorFlow function and a Keras layer (`pip install sansqrit[tensorflow]`).
- 29 acceptance rows completed; 121 remain partial, 87 not available, 28 outside the package.

## 2.0.0a36

- `faults_a36`: experiments from gates, joint measurements and noise; relations between results are found by following the state.
- `patches_a36`: surface code memory with helper qubits, growing, moving, joint measurement, CNOT, injected states, honeycomb code.
- `codes_a36`: gauge fixing, T states that check themselves, an exact and a learned decoder, a library of codes.
- `logical_a36`: Clifford+T circuits as patch instructions, places and ways, T state factories, error budget.
- `anyons_a36`: Fibonacci, Ising, toric code and SU(2) anyons, braids as gates, knots.
- `algorithms_a36`: fast-forwarded walks, rejection sampling, thermal states, Metropolis, differential equations, all grids at once, principal components, singular values, recommendations, semidefinite programs, kernels.
- 28 acceptance rows completed; 124 remain partial, 113 not available, 28 outside the package.

## 2.0.0a35

- `lowrank_a35`: hierarchical and nested blocks, operators in two parts, Tucker form, sums of products, trees, and trains built from samples.
- `exactforms_a35`: exact roots of unity and dyadic numbers, one matrix for all angles, dictionaries of values and blocks, grammars.
- `layouts_a35`: bitmaps in the Roaring format, perfect hashing, versions, Z curve, bits, families of sets, blocks and symmetry, mixed precision.
- `formstudy_a35`: bytes, time and error of all these forms against the ordinary way.
- `diagrams_a35`: decision diagrams with numbers, Pauli words or no labels, a changing qubit order, tensors as diagrams.
- `forecast_a35`: forecasts of time, memory and error, checked on new circuits, and a learned choice of the engine.
- `reuse_a35`: equal expressions, dependencies, precision of kept results, files for several programs, and when keeping pays.
- `fused_a35`: circuits as prepared blocks and as steps between basis states. `adaptive_a35`: states whose form changes during a run. `parquet_a35`: experiments and sparse matrices in Parquet.
- 56 acceptance rows completed; 125 remain partial, 140 not available, 28 outside the package.

## 2.0.0a34

- `links_a34`: entangled pairs, purification, memories, repeaters, routes, requests with deadlines, and a comparison with the best that is possible without a repeater.
- `remote_a34`: circuits split over machines with the fewest pairs, times, and an error-correcting code across two machines.
- `qkd_a34`: E91, decoy pulses, an untrusted relay, shared secrets, a complete BB84. `mlkem_a34`: ML-KEM (FIPS 203), checked with all test cases of NIST. Both are for study, not for real data.
- `blind_a34`: computing by measurements, on a server that learns only the graph, with tests of the server; sealed states.
- `tomography_a34`: states, operations and gate sets from counts, with fewer measurements where possible.
- `noise_lab_a34`: experiments for T1, T2, reading and gate errors; every input is saved.
- `calibration_a34`: calibrations of IBM Quantum, Amazon Braket and tables; history, expiry, native gates, repeated runs, and a test of a device model.
- `resources_a34`: contextual fraction, discord, capacities of a channel.
- 40 acceptance rows completed; 149 remain partial, 172 not available, 28 outside the package.

## 2.0.0a33

- `light_a33`: modes of light, exact Gaussian states, photon counting with a cutoff, boson sampling, fusion, limits of a chip.
- `oscillator_codes_a33`: binomial, cat and GKP codes with exact error rates.
- `atoms_a33`: neutral atoms under light, limits of a machine, export to the Amazon Braket SDK, gates by moving atoms.
- `annealing_a33`: quantum annealing for up to 14 variables, chains on a machine graph, chain strength, reading answers back.
- `open_a33`: environments with memory (HEOM), Redfield, jumping noise, process tensors, pulses from random waves.
- `leakage_a33`: extra levels, unwanted coupling, neighbours, correlated errors, and what each does to error correction.
- `magic_a33`: amplitudes and means of circuits with few T gates on many qubits, and a planner that measures your computer.
- `cancel_a33`: probabilistic error cancellation and a saved policy for error mitigation.
- `lattice_a33`: ground states on square grids with tree and grid tensor networks.
- The API index no longer cuts a signature in the middle of an address. The documentation check reports failures as annotations.
- 43 acceptance rows completed; 149 remain partial, 212 not available, 28 outside the package.

## 2.0.0a32

- `ibm_a32`: sign-in with an IBM Cloud API key, list of devices, least busy device, translation to the gates and links of a device, jobs that return their id at once, polling, counts as JSON. No other package is needed. Not yet tested with IBM's real service.
- `sansqrit ibm save | account | forget | backends | program | submit | status | result | cancel | jobs`.
- The local service has an admin page for the IBM account, with a token of its own, and the circuit editor can send circuits to IBM.
- `devices_a32`: reasons and routes for circuits that a device cannot run, agreement with several targets before sending, a job queue whose jobs can be cancelled while they run, one job on several backends.
- `suppress_a32`: averages raw, with corrected reading, and extrapolated to no error, with standard errors and shots.
- `lab_a32`: a device lab in the browser. `drift_a32`: devices that get worse after a calibration.
- Fixed: the service took the unread body of a refused request for the next request on the same connection.
- 6 acceptance rows completed; 149 remain partial, 255 not available, 28 outside the package.

## 2.0.0a31

- `plan_execution` and `execute_circuit` choose among all engines, forecast the memory, and need permission before they approximate.
- Structured gate kernels: 2.5 to 14 times faster in the measured circuits with 16 and 20 qubits. They are slower below 12 qubits, where the plain loop stays in use for small gates. `SANSQRIT_CORE=reference` brings the old loop back, `check` compares both on every gate.
- `qnode` differentiates circuits with measurements, resets and conditions in the middle; `jit_a31` compiles whole training loops with JAX.
- `compiled_sweep` runs many settings of one circuit; `partition_a31` cuts circuits into groups; `explain_forms` shows step by step why two circuits are equal.
- `exact_a31` calculates gates and states without rounding; `template_a31` stores formulas as data.
- Caches and lookup tables are kept only where a measurement shows a gain. `docs/CORE_REPORT.md` also shows where SciPy and MKL are faster.
- Angles can use `tan` and `log`.
- CI installs the oldest and the newest supported versions of Qiskit, Cirq, PennyLane and the other optional packages. Qiskit 1.1 is now the oldest supported version.
- New extras: `sansqrit[mkl]`, `sansqrit[zfp]`.
- Fixed: `quantum_phase_estimation` and `superdense_coding` from 0.3 returned wrong results.
- Fixed: `run_aer` with a noise model gave wrong results for two-qubit noise with old versions of Aer, seen with 0.15 and 0.16. No error was shown.
- Fixed: `SansqritDevice` did not work with PennyLane before 0.44, so not at all on Python 3.10. `distill_enumeration` failed with NumPy 1.26 on Linux.
- `iterative_amplitude` starts again when its intervals exclude each other, instead of raising an error; `restarts` counts it.
- 36 acceptance rows completed; 147 remain partial, 263 not available, 28 outside the package.

## 2.0.0a30

- `compile_source` keeps the line of the `.sq` program for every output instruction; `explain_page` shows it on one page that contains the compiled artifact.
- `python -m sansqrit.service_a30` starts the compiler as a local service with a circuit editor, jobs that can be cancelled, and versions that never change.
- `rewrite` applies 90 proven rules through gates that commute; `normal_form` and `form_key` recognise circuits that differ only in the order of such gates.
- Passes share analyses, and `PassChooser` learns which passes suit a circuit and a device.
- `pauli_circuit` and `ansatz_compile` need 23 instead of 64 two-qubit gates for a UCCSD ansatz of 4 modes. `pack_support` and `line_order` make sparse and tensor-train simulations smaller.
- `MetricLog` streams numbered measurements from jobs and survives restarts.
- `docs/COMPILER_BOARD.md` shows which compilers are right on which circuits; `tools/reproducible_build.py` builds the same files again.
- Fixed: errors in `.sq` programs named the line of the translated program instead of yours.
- Fixed: `from_qiskit` lost the order of the qubits that Qiskit's transpiler leaves; it is now in the metadata.
- Fixed: `zx_simplify` stopped with an error when a check ran out of time. It now leaves that part unchanged and says so.
- 14 acceptance rows completed; 168 remain partial, 278 not available, 28 outside the package.

## 2.0.0a29

- QIR in the base and adaptive profiles: write, check, read, verify with LLVM and run on Microsoft's simulator.
- MLIR text in the `qc` dialect of MQT Core 4, lowered by its compiler to QIR.
- pytket and PyZX in both directions, simplification with the ZX calculus that checks every change, and equivalence checking with MQT QCEC.
- Q# source with branches and bounded loops, compiled and run by Microsoft's compiler. Its usage statistics are switched off by default.
- OpenQASM 3 for Amazon Braket with a check before submission, and pulse calibrations in the OpenPulse form.
- `Train` stores states and matrices as tensor trains; `circuit_diagram` reorders the qubits of a decision diagram while a circuit runs.
- `compare_forms` measures dense, sparse, diagram and train forms of a matrix and says for how many uses each pays.
- Stored tableaus with expectations, and `frame_sample` for Clifford circuits with noise.
- `docs/STRUCTURE_RESULTS.md` compares all of this with NumPy, SciPy, MQT DDSIM and Stim.
- One test of the performance gate no longer depends on what else the computer is doing.
- 20 acceptance rows completed; 174 remain partial, 286 not available, 28 outside the package.

## 2.0.0a28

- Reverse derivatives through real and complex arrays and circuits; shift rule, natural gradient and shots that grow with the noise.
- `compare_models` gives every method the same trials, chooses on validation rows and tests once; series are tested forward in time.
- Trained, projected and repaired quantum kernels, kernels with landmarks, and blocks that are kept when rows are added.
- `ParameterSweep` evaluates one circuit for many settings with exact derivatives; `compile_model` shortens circuits and keeps the derivatives.
- Learned choices of simulator, contraction order and cache, inside limits that are calculated and not learned.
- Optional: a PyTorch layer, JAX functions and scikit-learn estimators (`pip install sansqrit[ml]`), and exchange of trainable circuits with Qiskit and PennyLane.
- Task contract, data quality, experiment log, portable models, group reports, model registry with shadow and rollback, drift alarms, private training.
- `docs/LEARNING_RESULTS.md` compares all of this with classical methods.
- Fixed: when two processes shared a `PlanCache`, its index could keep an entry whose file was already removed. Results were right, but the entry used up space in the limit.
- 67 acceptance rows completed; 181 remain partial, 299 not available, 28 outside the package.

## 2.0.0a27

- SMX files for matrices in six layouts with a digest for each part, positions of up to 500 bits and exact values.
- A content-addressed store, texts for QR codes, sweeps stored as changes, rounded states with a stated loss, Parquet, and checked NPZ and Matrix Market files.
- `product` forecasts size and memory, chooses a route and gives the reason; `ProductPlan` keeps the structure for other values; `exact_product` calculates with fractions.
- `lower_circuit` turns circuits of up to 500 qubits into local matrices; `trace` names the gates behind an amplitude.
- `docs/MATRIX_STORAGE_RESULTS.md` compares all of this with SciPy.
- Security: cluster workers, their clients and the artifact store limit the size of unpacked data. Before, a small message could expand to gigabytes.
- Fixed: `matrix_engine.decode_matrix`, `decode_expression` and `FormulaStore` raise `ValidationError` for deeply nested input instead of `RecursionError`.
- 49 acceptance rows completed; 191 remain partial, 356 not available, 28 outside the package.

## 2.0.0a26

- `solve_before` returns a checked answer before a deadline or says that there is none; `tournament` compares solvers on one problem; plans can be repaired, adapted and solved in parts.
- Downloads with checks of address, size and digest; paged services; credentials that are removed from output; runs without a network.
- Bounded queues, summaries of files larger than memory, schema changes, triggers, workflows that continue after a crash, monitoring, spending limits and rules for claims.
- Data sets with licence and digest, time series without leakage, scenarios, a choice of encoding by measured cost, and job limits.
- `tools/check_docs.py` also runs `python -m sansqrit.<module>` commands.
- Fixed (also in 2.0.0a24 and 2.0.0a25): recipes failed on Python 3.10.
- 32 acceptance rows completed; 195 remain partial, 401 not available, 28 outside the package.

## 2.0.0a25

- 42 industry studies (`study("IND-062")`): business measures, broken rules, time, price and intervals next to MILP, CP-SAT, OR-Tools routing and others. All results are in docs/INDUSTRY_STUDIES.md, including the many in which the classical method wins.
- A workspace for several tenants: sign-in, roles, a reviewer inbox, approval before writeback, retries that write once, a signed audit record, replay and retention.
- Results of functions for decisions with high stakes cannot be written before a review of the function was approved.
- A log filter that removes named fields and credentials.
- Fixed: the shadow prices of "at least" constraints had the wrong sign in `optimization.linear_program` and `solve_highs`.
- Fixed: programs exported for Cirq failed without the package `ply`; `sansqrit[cirq]` now includes it.
- CI shows failing tests as annotations.
- 54 acceptance rows completed; 196 remain partial, 432 not available, 28 outside the package.

## 2.0.0a24

- Compiler in stages (`compile_stack`): each pass states what it needs and breaks, a source map links every gate to its origin, and exports list what the format loses.
- Device descriptions with calibration age, a noise emulator and a choice of backend that explains every refusal.
- Base and adaptive targets; protected regions; a search over compilers that keeps only correct results.
- Equality saturation, SAT synthesis, Pauli frames, automatic uncomputation, qubit reuse, a small typed language and a decompiler.
- Learning models, generative models, reservoirs and natural gradients, each reported next to classical methods.
- Physical resource and shot estimates with their assumptions; a business case that requires every cost item.
- Recipes join several functions and pin their versions; signed catalogues exchange them as data only.
- A local job queue with time limits, leases, retries and dead letters.
- Fixed: a call pinned with `name@version` ran the newest version instead.
- Fixed: options of the wrong type or range were passed on; an approved job lost some of its options.
- `compile_circuit` reaches every gate set that contains a known one- and two-qubit combination; before, it refused many.
- 43 acceptance rows completed; 248 remain partial, 434 not available, 28 outside the package.

## 2.0.0a23

- Third-party plugins: found without importing them, loaded only after a signed approval of the exact files, with contract tests and an audit log.
- Programs with `if`, `while` and `for` on measured bits: exact interpreter, compiler, block graph and OpenQASM 3.
- Readers for TSPLIB95, Solomon, G-set and OR-Library files that refuse anything they do not understand.
- `explore(circuit)`: a circuit diagram with sliders for notebooks. Eight starter notebooks. New extra `notebook`.
- `run_braket`: local runs by default; a paid cloud task needs a ticket for exactly that circuit, device and shot count.
- `format_support()` and docs/FORMATS.md: what each circuit format can carry.
- Fixed: the `.sq` language refused syntax that its reference describes.
- Fixed: an idempotency key given with different inputs returned the older result; concurrent processes could run a job twice.
- Fixed: `max_route_distance=0` was ignored, and tight time windows could be lost to rounding in vehicle routing.
- Fixed: numbers typed in Excel were refused by business workbooks; Cirq source with barriers did not load in Cirq.
- CI runs every documented snippet and link, all notebooks, and a speed comparison with the last release.
- Translating `.sq` programs takes about 40 percent less time.
- 19 acceptance rows completed; 266 remain partial, 459 not available, 28 outside the package.

## 2.0.0a22

- **Security:** a crafted `.sq` program could run host commands and open any file in all earlier releases, even with
  `SANSQRIT_SANDBOX=1`. Fixed. Programs no longer see `Path`, `str.format` or whole Python modules.
- `run_isolated` and `sansqrit run --isolated` run untrusted programs in a restricted process with time, memory and output limits.
- Fixed: `ECR` never entangled (two signs missing) and the 0.3 engines applied `DCX` as one CNOT. Both errors date from 0.3.6;
  recompute results that used these gates.
- The stabilizer engine accepts SX, SXdg, CY, DCX, iSWAP, ECR and MS.
- Unitary, state, Clifford and Clifford+T synthesis; native gate sets; SABRE routing; idle timelines, decoupling and twirling.
- Block encodings, QSP/QSVT, qubitization, amplitude estimation, quantum walks, imaginary time and Krylov methods.
- STO-3G integrals for H, He, Li and O, UCCSD, ADAPT-VQE and qubit tapering; matchgate simulator and lattice models.
- LDPC, colour and Bacon-Shor codes, Stim detector-model text, union-find and BP+OSD decoders, flag circuits, distillation.
- `load_qpy` and pinned QPY versions with clear version errors. Faster one- and two-qubit gates in the V2 simulator.
- 76 acceptance rows completed; 282 remain partial, 462 not available, 28 outside the package.

## 2.0.0a21

- Qiskit, Aer, Cirq, qsim, PennyLane, Braket (local), Stim and PyMatching bridges tested against the real packages.
- Qiskit V2 primitives and a PennyLane device backed by the Sansqrit simulator.
- OpenQASM 2/3, QPY and generated Qiskit source load in Qiskit for every gate they export.
- Fixed: missing surface-code boundary checks, reversed Cirq bitstrings, Braket and Stim checks that compared nothing,
  gates dropped into QASM comments, SQLite files left locked on Windows.
- Changed: `surface_code(d)` returns d²−1 stabilizers; unsupported gates and unknown backends are refused before a run.
- Typed SQLite tables, backend capability checks, transitive SBOM and a committed-file scan in CI.
- 16 formerly partial acceptance rows completed; 319 remain partial, 501 not available, 28 outside the package.

## 2.0.0a20

- Canonical bit-packed sparse row chunks, content-addressed row storage and selected formula rebinding.
- Transactional SQLite CDC, immutable request IDs, crash replay and outbox.
- Native QML encoders, Born training, chronological held-out forecasting, gradient evidence.
- Noisy quantum-link models, graph/cluster measurements, Steane logical Clifford compiler.
- Sampled one-CNOT circuit cutting, bounded Heisenberg expansion, finite-pulse/GRAPE/DRAG/adiabatic control.
- 46 formerly partial acceptance rows completed; 335 remain partial.

## 2.0.0a19

- Finite-shot quantum information, CHSH, shadows, QFI, grouping and tomography.
- Ideal-syndrome stabilizer benchmarks, weighted boundary matching, same-data decoder comparisons.
- Adaptive continuous-time dense GKSL, Rabi/Ramsey and channel/spectral references.
- Typed mixed-radix circuits and photonic cutoff convergence.
- 45 previously partial acceptance rows completed; 381 remain partial.

## 2.0.0a18

- Core MatrixEngine numerical result interning, incremental dependency reuse,
  byte-limited lookup, authenticated tenant-scoped caches and analytic JVP.
- Reusable symbolic circuit expression DAG and verified nonlinear-gradient compilation.
- Exact tensor marginals, observables and conditional-prefix sampling with plan telemetry.
- Verified phase regions and ordered checked parameter sweeps.
- Native state preparation, reversible arithmetic and arbitrary-state teleportation evidence.
- 32 completed acceptance requirements; zero partial promotions.

## 2.0.0a17

- Work-aware core MatrixEngine coordinate query policy and symbolic simplification.
- Verified compiler candidate optimization, legal permutation, commuting schedule,
  bounded arbitrary small unitary synthesis and data-only canvas.
- Analytic H/H2 Gaussian integrals, RHF/FCI, fermion encodings and response.
- Checked dispatch, adaptive shot allocation, local job lifecycle and replay locks.
- Noise mitigation, fault-tolerant estimation, bounded path sums, magic diagnostics,
  detector error witness and verified rolling binary optimization.
- Exact 204-row continuation; completed versus partial acceptance recorded separately.

## 2.0.0a15

- Bounded selected-coordinate structural contraction and 500-wire selected state/observable suite.
- Persistent parameterized compiler templates, exact small linear synthesis and measurement deferral.
- Multi-heuristic tensor planning and scheduled T1/T2 idle noise.
- Reversible arithmetic, isometry, educational BB84/E91 and Nyström QML features.
- Numerical infeasibility evidence, binary solution repair, mapping preview, SQL read allowlists and artifact inventory.

## 2.0.0a14

- Shared Merkle DAG, matrix-free structured application, reusable Toeplitz/circulant FFT operators.
- Verified weighted topology routing candidates and explicit idle schedules.
- Dynamic gate-local noisy trajectory simulation, ideal-syndrome degenerate decoder and bounded code distance/erasure checks.
- Analytic PQC tangents, quantum geometry and local transactional approval/outbox.
- Evidence-led 300-entry continuation register; incomplete items remain explicit.

## 2.0.0a10

- Versioned persistent expression DAG, selected evaluation and dependency-local binding.
- Compiler replay, fixed-point cycle detection, export manifest and strict timing.
- Train-only preprocessing, PSD kernel projection, fidelity and metric references, adaptive shots.
- 66 synthetic industry LP/MILP independent bounded reference comparisons and optional QAOA eligibility results.

## 2.0.0a9

- Persistent topology plans, bounded expression result cache, CPU slice/process and optional GPU execution.
- Bounded compiler presets and exact local rules, placement, timing, Pareto and differential tools.
- Weighted QEC, adaptive experiments, logical repetition reference and decoder registry.
- Analytic GRAPE, noise and pulse references, QML provider/gradient metrics.
- Strict export profiles, explicit external conformance skips, classical comparison benchmarks and scientific APIs.

## 2.0.0a8

- Selected amplitude and local expectation integrated into Emulator, with immutable matrix-block reuse.
- Operator Schmidt cutting, exact numeric phase-polynomial compiler pass, gate cost model.
- Toric CSS and bounded exact graph matching, Monte Carlo confidence intervals.
- Local noise trajectories, thermal channel, piecewise evolution and spin echo.
- Mixed-radix qudit and finite Fock photonic reference.

## 2.0.0a7

- Exact-byte scalar palette pair lookup and reusable formula coefficients.
- Exact bounded instrument verification, symbolic compile cache, composite library, MCX/MCZ decomposition, SVG and capability manifests.
- HHL and Shor small circuits, ADAPT-VQE, QSP/LCU, QEC and information references.
- 78 newly callable scoped industry functions; all 110 industry register names now runnable, 113 registry entries total. Optional bounded QAOA comparator.
- XLSX template CLI, synthetic inputs, model cards and targeted regression.

## 2.0.0a6

- Weighted decision diagram arithmetic, terminal sampling and SDD6 serialization; structured 500-qubit cluster demonstration.
- Optional native C++ formula binder, typed CuPy adapter, symbolic control lowering and local process executor.
- Chemistry, QEC, advanced algorithms, QML and numerical reference methods.
- Seven commercial decision models, durable local events and connector controls.
- Scoped regression tests, notebook and benchmarks; incomplete features tracked in the runtime catalog.

## 2.0.0a5

- Add exact factorized terminal simulator, bounded subtree DAG, SMX5 binary matrix codec and TT-SVD/Kronecker utilities.
- Add quantum information, channel conversions, Lindblad reference, derivatives, protocols and structured device profiles.
- Add disjoint cancellation, single-wire compression, GF(2) synthesis, generated Qiskit/Cirq source and optional QPY export; fix reset/condition-only execution.
- Add replayable transforms, read-only SQLite, event windows, ML preparation, robust/Pareto/repair tools and five classical domain models.
- Update catalog and retain scoped regression tests. No production completeness or arbitrary 500-qubit claim.

## 2.0.0a4

- NumPy vectorized symbolic slot binding, adaptive multiplication, formula persistence, product-state sampler.
- Compiler pass interfaces, exact three-wire decomposition, U3 synthesis, directed CNOT, DAG export and schedules.
- Hamiltonian simulation, tomography, shadow estimates, adjoint gradients and local synthetic noise.
- Fidelity kernel fit/predict and checkpoint store. 14 classical industry model additions.
- Scoped catalog changes; no production readiness or universal large-circuit claim.

## 2.0.0a3 — Matrix Intelligence and Compiler alpha

- Sparse coordinate formula plans, numeric binding, reusable local block and
  transition caches, SciPy sparse adapters, versioned exact-byte SQLite CAS.
- Typed compiler with conservative rewrite, shortest-path routing, limited basis
  lowering, opt-in block fusion and bounded verification; strict export/import.
- Resource-aware matrix emulator, explicit MPS and stabilizer sampling, dynamic
  dense trajectory handling, Sampler integration and two new CLI commands.
- Bounded event ingestion and mapped decision pipeline, reproducible quantum
  fidelity kernel experiment with RBF comparator.
- Corrected reset-only trajectory handling, MPS normalization during sampling and
  allocation guard for reference equivalence. Catalog scopes and new regression tests.
- No claim of arbitrary 500-qubit simulation, vendor parity or full roadmap completion.

# Changelog

## 2.0.0a2 - acceptance testing fixes (21 Dec 2026)

A feature-by-feature acceptance suite (tests/acceptance, about 3,200 checks) now tests every row of the unified register:
each built row against an independent reference, each unbuilt row for a clean SQ-300 refusal. It found the bugs below.

Security
- .sq programs could run host code: `__import__('os').system(...)` executed on the host. Translated programs are now checked
  before they run; imports, underscore names and attributes, and eval/exec/open/getattr style built-ins are refused (SQ-703).
- OpenQASM import no longer turns an undeclared name such as `__import__` into a symbolic parameter; OpenQASM 3 parameters must
  be declared with `input` (SQ-246).

Fixed
- CSV rows with more or fewer fields than the header were accepted silently; they now raise SQ-255 with the line number.
- `apply_schema` read the column list from the first row only, so a column missing from row 1 was dropped and replaced by its
  default in every row; it now uses every row's columns. Invalid rows are quarantined (with `strict=False`) and every default
  that was filled in is reported; a column that matches two fields is flagged.
- `infer_schema` treated numeric text as text, and guessed day/month order and currencies; it now parses numbers and refuses
  ambiguous dates and currency symbols (SQ-257).
- Unknown input names (a typo such as `capcity`, or `model="ac"`) were ignored; they now raise SQ-202 with a suggestion.
- A requested solver that a function does not use was ignored; it now raises SQ-204.
- Wrong input types (for example `values=0`) raised a raw TypeError; they now raise ValidationError SQ-205.
- `optimization.maxcut` with `mode="simulator", allow_fallback=True` above 16 nodes ran the 2^n QAOA anyway; it now falls back
  to HiGHS and records `fallback_used`.
- `sq.plan` showed 0 qubits for the QAOA path of maxcut, knapsack and qubo; it now shows the qubits and statevector memory.
- `energy.optimal_power_flow` takes `model="dc"`; any other model raises SQ-300 (AC OPF is not built).
- `compare_scenarios` rows now carry the scenario inputs, the input hash and the solution, so each scenario can be reproduced.
- A corrupted artifact raised a raw gzip error; it now raises VerificationError SQ-501.
- `ProblemIR` accepted NaN and infinite coefficients and bounds with lower above upper; these now raise SQ-203.
- `state_preparation_unitary` accepted vectors whose length is not a power of two or whose norm is zero; these now raise SQ-220.
- `DensityMatrixEngine.apply_kraus` accepted channels that are not trace preserving; it now checks completeness.
- `Circuit.add("RX", q, params=[t])` failed with "RX expects 0 parameter(s)"; gate names are now case-insensitive and unknown
  names are refused with the list of known gates.
- `minimize(..., state=result.state)` failed because the saved state is a dict; dict checkpoints are accepted.
- `sansqrit solve --input '{...}'` now accepts inline JSON, as its help says.
- Solver adapters (`solve_highs`, `solve_qp`, `solve_qubo_exact`, `solve_qubo_annealing`, `solve_qubo_qaoa`) showed `(*args, **kwargs)`
  as their signature and were missing from the Function Reference; they now keep their real signatures.
- Catalog: three out-of-package rows now say where they live; five API references were corrected.

Documentation
- `CircuitIR.unitary` documents its qubit order (first listed qubit = most significant matrix bit).

## 2.0.0a1 - V2 platform alpha (21 Dec 2026)

First alpha of the Sansqrit V2 architecture from the Unified Master Specification. The 0.3.6 public API is kept.

Added
- Typed contracts (`sansqrit.contracts`): FunctionManifest, ExecutionRequest, Plan, Result, EvidencePassport, ErrorInfo, Maturity, ExecutionMode, JobState.
- Function registry: `sq.search`, `sq.describe`, `sq.plan`, `sq.get`, `sq.run`, `sq.generate_code`, `sq.compare_scenarios`; versioned names (`name@1.0.0`) and aliases.
- Problem IR with hard and soft constraints, QUBO and Ising transforms with automatic penalty calibration, decoding and independent feasibility checks.
- Solver adapters: HiGHS LP/MILP (scipy), SLSQP and trust-constr QP, OR-Tools routing and CP-SAT (extra `ortools`), exact enumeration, simulated annealing, QAOA.
- Decision functions: optimization.linear_program, optimization.knapsack, optimization.maxcut, optimization.qubo, logistics.vehicle_routing, health.staff_rostering, manufacturing.job_shop_scheduling, finance.portfolio_allocation, energy.optimal_power_flow (DC). Each one re-verifies its answer, runs a baseline and writes a verdict.
- Job lifecycle with a SQLite state store, content-addressed artifact store, hash-chained audit log, idempotency keys, approval for spend caps, cancel and replay.
- Cost preflight from a dated tariff table (IBM, AWS Braket, Azure Quantum list prices) and hard spend caps; resource preflight that refuses before allocating.
- Data layer: CSV, TSV, JSON, NDJSON, Excel, Parquet and DataFrame input; schema mapping, unit conversion, quality report, snapshot hash; table output.
- Quantum layer (`sansqrit.quantum`): CircuitIR with symbolic parameters, binding, sweeps, JSON (.sqir), mid-circuit measurement, reset and conditions; strict OpenQASM 2/3 export and import; dense reference simulator; Sampler and Estimator; parameter-shift (with chain rule), finite-difference and SPSA gradients; checkpointable optimisers; VQE, QAOA, quantum kernels, a variational classifier; circuit-level textbook algorithms decoded from samples.
- Catalog of all 1,353 unified register rows and 40 architecture gaps with package status; 104 catalogued industry functions registered as not available.
- CLI commands: search, describe, fplan, solve, catalog, counts, jobs, convert, tariffs, solvers, benchmark.
- Evidence packs in Markdown, HTML and JSON.
- Tests: unit, property (hypothesis) and differential tests against NumPy and scipy; a sample of the bundled examples; GitHub Actions workflow for Python 3.10 to 3.13.

Changed
- `scipy` is now a base dependency (HiGHS baseline on every decision run).
- `sansqrit.algorithms`: toy, formula and classical-shortcut helpers warn with SansqritMaturityWarning and name the circuit-level replacement; `bernstein_vazirani` and `simon_algorithm` now decode from measurement samples instead of returning their input.
- `Circuit.run(backend="auto")` no longer runs extended-stabilizer plans on the Clifford-only tableau.
- Project URLs point at the GitHub repository. README rewritten; the 0.3.6 manual moved to docs/LEGACY_README_0_3_6.md.

Security
- Distributed worker binds to 127.0.0.1 by default, requires an HMAC token for other interfaces, limits payload size and confines checkpoint paths (G-29).
- .sq file helpers are confined to the workspace; SANSQRIT_SANDBOX=1 disables file access (G-30).
- OpenQASM importer only accepts the standard includes and rejects unsupported blocks.

Fixed
- The failing planner test from 0.3.6 (a Clifford-only circuit is correctly planned on the stabilizer engine; the test now covers the hierarchical rule with non-Clifford gates).

Notes
- The repository history contains a "0.4.0" changelog section that was never published; PyPI went from 0.3.6 to 2.0.0a1.


## 0.3.2 - QEC framework release

Author/maintainer metadata set to **Karthik V**.

Added:

- Dedicated `sansqrit.qec` module.
- QEC code registry: bit-flip, phase-flip, repetition, Shor 9, Steane 7, five-qubit perfect code, and surface-code helper layouts.
- `LogicalQubit` abstraction.
- Stabilizer syndrome extraction circuit generation.
- Syndrome measurement and correction pipeline.
- Decoder interface with repetition, lookup, and educational surface-code decoders.
- Logical gate helpers: logical X/Z/H/S/CNOT.
- QEC DSL runtime functions.
- Backend planner and lookup profile helper modules.
- QEC docs and examples.

Notes:

- The surface-code decoder is educational and interface-compatible, not a high-performance MWPM decoder.
- Dense arbitrary 120+ qubit simulation remains infeasible; use stabilizer/MPS/sparse-sharded planning.


## 0.4.0

- Added packaged precomputed lookup data under `sansqrit/data/`.
- Added static single-qubit 2x2 matrix JSON tables.
- Added static two-qubit 4x4 matrix JSON tables.
- Added gzipped embedded full-register transition tables for all static single-qubit gates on 1..10 qubits and every target position.
- Updated the sparse engine middle layer to use embedded lookup tables before arithmetic fallback.
- Added documentation and tests for packaged lookup files.

# Changelog

## 0.3.0

- Expanded the package README into a complete tutorial and reference.
- Added a 250-program Sansqrit example corpus across quantum algorithms, physics, chemistry, finance, cybersecurity, communications, robotics, climate, logistics, QML, stabilizer, MPS, sparse, noisy, hybrid, and distributed patterns.
- Added 150-qubit sparse real-time application examples that avoid dense expansion.
- Added full DSL syntax tables, backend selection guidance, AI/ML training notes, and PyPI publishing steps.
- Packaged examples and documentation inside the wheel for code-generation and AI tooling.

## 0.1.0

Initial Python package release.

- Sparse quantum state-vector backend.
- Local sharded backend and threaded single-qubit update path.
- Precomputed lookup table support for static one-qubit gates.
- Sansqrit `.sq` DSL translator and CLI.
- Circuit builder and OpenQASM 2/3 export.
- Gate set equivalent to the corrected Rust Sansqrit core plus common aliases.
- Reference algorithms and 100 example programs.

## 2.0.0a11 — 2026-12-21
- 50 previously partial roadmap entries advanced, 32 bounded acceptance promotions.
- Native static circuit .sq parsing/serialization, adapter preflight, target validation, strict QASM parsing, custom data-only instruction registry, profiling, differential fuzzing.
- Actual persistent structural formula-plan reuse, shared DAG cache optimization, matched numerical matrix baselines and operation inspection.
- Calibrated local density instruments, readout calibration, one-qubit process reconstruction, actual shot-executor overlap kernels and held-out ML comparisons.
- Solver-backed conflict extraction and frozen-commitment reoptimization; bounded read-only SQLite queries; approved signed data-only extensions.
- Individually audited all 820 trusted bundled examples. External SDKs and general plugin sandbox still require separate validation.

## 2.0.0a12

- Bounded non-executing legacy circuit AST lowering and numeric definition graph.
- Opt-in exact GF(2) linear reversible rewrite; selected-coordinate matrix formula binding.
- Static local backend preflight and content-addressed seeded experiment replay.
- Group-safe exact duplicate splitting, bounded scenario/Pareto/override references, local DIMACS adapter.
- 42 industry model synthetic scenario validations; external and production acceptance remains open.

## 2.0.0a13
- Persistent selected-coordinate formula LRU, sparse-support chain optimization and support analysis.
- Immutable target/binding keyed compile cache and dependency report.
- Bounded product and dense state preparation, fixed pilot shot allocation.
- Hard-linear finite scenario MILP, sampled Pareto frontier, strict TSPLIB and SDF subsets.
- 24 bounded exact QUBO/MILP comparisons; 21 local QAOA runs with decoded feasibility.

## 2.0.0a16 — Alpha 16

Continuation of the 241 outstanding entries in A15. Adds persistent exact block CAS, 1–8 local-wire transition templates across 1–500 logical wires, validated rule registry, precision-isolated cache, bounded scoped composite compiler and CLI, pinned placement, diagrams, restricted circuit runner, approved data-only plugin lifecycle, numerical science references, verified binary uncertainty/Pareto baselines, objective perturbation comparisons and bounded DD order exploration. See the exact 241-feature register and A16 architecture for limits. External dependencies/hardware and unimplemented acceptance remain explicit; no general quantum speedup claim.
