# Sansqrit V2 Alpha 11 — integrated correctness and verification

Version 2.0.0a11, 21 December 2026. Continuation of cumulative A10 source; 50 existing partial roadmap rows advanced, 32 promoted on bounded acceptance, 18 remain partial. No new roadmap rows. The full catalog and original acceptance criteria are retained.

## Architecture

```mermaid
flowchart TD
  A[Legacy Circuit / typed CircuitIR / static .sq / QASM] --> B[Strict parsing and validated IR]
  B --> C[Compiler / passes / routing / target validation]
  C --> D[Adapter registry and format-specific semantic checks]
  C --> E[MatrixEngine and typed emulator]
  E --> F[Structural plan slots / in-memory cache / optional SQLite FormulaStore]
  E --> G[Exact bounded noisy density branches and recorded classical bits]
  B --> H[ShotExecutor: local circuit sampler or caller-authorized provider]
  H --> I[Overlap kernel / train-only preprocessing / held-out comparison]
  J[Business data: SQL snapshots / workbook / CSV] --> K[ProblemIR and solver]
  K --> L[Conflict diagnosis and frozen commitment reoptimization]
  D --> M[Evidence: digest, version, limits, execution count, pass/fail]
  F --> M
  G --> M
  I --> M
  L --> M
```

## Main changes

- compiler_a11: static non-executing native circuit subset, canonical emit, exact symbol UID and signed-zero matrix preservation, diagnostics, adapter metadata and conservative capability checks, reference fixtures, differential fuzzing, profiling and data-only named instruction templates. This is not a full parser for arbitrary old .sq Python-like programs.
- compiler.py / quantum/qasm_io.py / quantum/circuit_ir.py: legacy builder conversion, strict target validation, declaration and condition checks, reject unsupported QASM directive semantics, wire/arity/bounds/compose validation. Native .sq source preserves features that QASM cannot express. External SDK validation remains open.
- matrix_engine.py: optional FormulaStore integrated into actual plan lookup, validates returned shape/pattern and term cap; corruption fails closed. Plans contain structural slots only, never assumed numeric results. Changed coefficients reuse plans. Cached expression digests and visited nodes prevent duplicate DAG traversal. Benchmarks separately report BLAS/CSR/formula timing and tracked allocations.
- noise_a11: caller-supplied CPTP Kraus channels and per-wire readout, exact unnormalized block density branches keyed by recorded classical bits, measurement/reset/feedback, bounded resource guard, local counts, calibration Wilson intervals, one-qubit exact process tomography. Not hardware calibration.
- ml_a11: actual overlap circuits through ShotExecutor, preflight whole execution budget, local circuit sampling and held-out stratified train/validation/test comparison to tuned classical RBF. No quantum advantage.
- business_a11: deletion-filter conflict analysis under fixed domains, reoptimization with frozen commitments; solver diagnosis not a mathematical IIS certificate or native MIP warm-start.
- security_a11: HMAC verification + caller-approved digest for declarative typed circuit extensions only; no arbitrary Python module import/execute. Existing general DSL remains trusted, not a service-grade sandbox. SQLite query-only transactions now have VM-step budget.

## Key API examples
```python
from sansqrit.compiler import compile_circuit
from sansqrit.compiler_a11 import parse_sq, emit_sq, lint_sq
c = parse_sq("let c = CircuitIR(2)\nc.h(0)\nc.cx(0,1)")
artifact = compile_circuit(c, verify=True)
assert sum(artifact.run(shots=64, seed=1).counts.values()) == 64
assert lint_sq(emit_sq(c))["valid"]
```
```python
from sansqrit.matrix_engine import MatrixEngine, FormulaStore, SparseMatrix
store = FormulaStore("structural_cache.sqlite")
engine = MatrixEngine(plan_store=store)
a = SparseMatrix.from_dense([[1,2],[3,4]])
r = engine.multiply(a,a)
```
```python
from sansqrit.noise_a11 import NoiseModel
from sansqrit.emulator import Emulator
m = NoiseModel(calibration_id="synthetic", readout={0:[[.9,.1],[.1,.9]]})
report = Emulator().run_noisy(c,m,shots=128,seed=1)
```

Use tools/validate_a11.py for exact evidence and tools/validate_examples_a11.py for trusted corpus smoke tests. Scope all claims to bounded local CPU fixtures. Full optional external SDK/provider, GPU, distributed cluster, physical calibration, security audit and held-out real industry datasets are not validated here.
