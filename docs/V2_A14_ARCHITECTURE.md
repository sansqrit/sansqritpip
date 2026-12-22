# Sansqrit 2.0.0a14 — local research and development release

Alpha 14 extends Alpha 13; existing APIs remain. This is not hardware certification or a claim of quantum advantage.

## Matrix intelligence
`MatrixEngine.expression_store(path)` stores canonical expression roots in SQLite with shared immutable nodes, checksums and logical payload limits. Each expression retains its numeric leaf values; distinct leaves remain distinct. `MatrixEngine.apply_expression(expr, vector)` applies structured Kronecker/add/product/block-diagonal/adjoint operators without materializing the full composite. `MatrixEngine.fft_operator(column, row)` prepares a reusable Toeplitz or circulant operator. Vector size, structure, numeric work and cache limits still apply; arbitrary highly entangled 500-qubit states cannot be represented in general.

## Compiler and emulator
`compiler_a14.route_candidates` compares four static undirected routing strategies, includes weighted links and restores the logical layout. Six-wire dense exact verification is the default; larger circuits require explicitly disabling it. `idle_schedule` computes dependency timestamps but does not simulate idle physical noise. `noise_a14.trajectories` samples gate-local CPTP Kraus operators and noisy classical feedback, with seeded output and a simultaneous sampling bound. The original density backend remains an independent small-system reference.

## QEC and QML
`qec_a14.distance`, `erasure_check` and `degenerate_decoder` are bounded exact small one-logical-qubit stabilizer algorithms. They do not model full repeated syndrome extraction or fault-tolerant hardware. `qml_a14.state_jacobian` handles supported analytic rotation derivatives, repeated and nonlinear parameters; `geometry`, `natural_direction`, and `tangent_kernel` expose exact floating-point pure-state quantities.

## Business interaction
`governance_a14.LocalApprovalOutbox` uses tenant-scoped SQLite transactions, distinct requester/reviewer and a local idempotent committed output. Authentication and authorization are caller responsibilities. This is not a real external writeback, vault, enterprise deployment, or secure erasure.

## Reproduction
Run `python -m unittest discover -s tests -p 'test_a14_development.py' -v` and `python tools/validate_a14.py benchmarks.json` with the package installed. The release register separates promoted scope, partial progress and unchanged outstanding work. The 300-row selection excludes all IDs selected in A13. Local synthetic benchmarks do not demonstrate general speedups, and no physical device or Windows execution is claimed.
