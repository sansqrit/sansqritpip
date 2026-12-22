# Sansqrit 2.0.0a16 — implementation and verification

Alpha 16 continues the **exact 241 unadvanced Alpha 15 entries**. The release register is authoritative: promoted means the scoped acceptance was demonstrated; partial means work and evidence advanced but acceptance is not complete. Remaining items are not represented as implemented.

## Architecture

```mermaid
flowchart TD
    A[One-line API / SQIR / declarative subroutine table / local workbook] --> B[Schema and capability validation]
    B --> C[Lexical definition expansion and instruction lineage]
    C --> D[Bounded configured compiler passes]
    D --> E[Physical placement, target and reference checks]
    E --> F[Shared Matrix Engine / specialized declared backend]
    F --> G[Structural formula plans and coordinate contractions]
    F --> H[Local sparse transition templates]
    F --> I[Exact content-addressed block cache]
    F --> J[Precision-isolated product cache]
    G --> K[Resource-bounded results]
    H --> K
    I --> K
    J --> K
    K --> L[Reference comparisons, evidence, regression gate]
    B --> M[Restricted AST runner / approved data-only plugins]
    M --> F
```

### Matrix layer

- `MatrixEngine(block_store=BlockStore(path))` interns exact immutable complex128 blocks by shape and bytes in a local SQLite CAS. Each logical payload is stored once; reopen reuse works across instances. Logical payload and entry limits are enforced; database file overhead is measured separately. Hashes detect corrupt data, not an attacker who can replace both data and hash.
- `LocalFormula.prepare(width, wires, matrix)` precomputes ordered local nonzero row slots, bit masks and offsets. `evaluate(state, matrix)` binds values with identical support; rejects changed pattern. Width 1–500; local 1–8 wires. This is **not** general 500-qubit simulation: support can reach exponential sizes and is guarded.
- `structured_apply` applies identity, controlled bit permutation and controlled phase without dense arrays. Sparse emulator multicontrol operations use the shared core path.
- `formula_registry_v1.json` contains 500 validated width descriptors and three rule families. Generative descriptors replace full-register formula enumeration.
- `PrecisionProducts` isolates complex128 and approximation namespaces including tolerance. Complex64 results must be verified against the bounded complex128 reference before admission. No claim of exact mathematical real arithmetic.
- `execution_plan` exposes numerical buffer and term estimates and eligibility for formula, CSR, dense. Actual process RSS may be larger. On the 32x32 fixture, warm formula reuse beats its own cold path, while prepared CSR and dense BLAS are faster. Future work: true reusable symbolic SpGEMM, calibrated crossover, GPU and distributed execution.

```python
from sansqrit.matrix_engine import MatrixEngine
from sansqrit.matrix_a16 import BlockStore
import numpy as np

engine = MatrixEngine(block_store=BlockStore("blocks.db"))
h = np.array([[1,1],[1,-1]])/np.sqrt(2)
formula = engine.local_formula(500, [499], h)
amplitudes = formula.evaluate({0: 1+0j}, h)
assert len(amplitudes) == 2
```

### Compiler

`lower_program` accepts a **data-only** definition table with local wire arity, lexical parameter names, gate/call steps, explicit wires, parameters, integer repeat, inverse. Cycles, duplicates, expansion and scope errors are rejected. Expressions use the restricted parameter parser. Source lineage identifies definition name, step and repetition. The final IR is a standard CircuitIR; optimize/compile using existing target validation and export.

```python
from sansqrit.compiler_a16 import lower_program, pipeline
from sansqrit.quantum.parameters import Parameter

definitions = {
    "rotation": {"wires": 2, "parameters": ["x"], "steps": [
        {"gate": "CRx", "wires": [0,1], "params": ["x/2"]}
    ]},
    "main": {"wires": 2, "parameters": ["theta"], "steps": [
        {"gate": "rotation", "wires": [0,1], "params": ["2*theta"], "repeat": 2}
    ]}
}
theta = Parameter("theta")
result = lower_program(definitions,"main",arguments=[theta])
c = result["circuit"].bind([0.3])
compiled = pipeline(c, {"version":1,"passes":["cancel"],"verify":True,"max_operations":100})
```

CLI: `python -m sansqrit.compiler_a16 source.sqir pipeline.json output.sqir --trace trace.json`. No overwrite. Supported passes: cancel, lower_three, diagonal, zx_local, linear. Each stage optionally passes bounded exact verification; unsupported dynamic/parameter states can refuse. `placed_compile` is exact bounded interaction placement (up to 9 physical sites) with pinned and reserved sites and preserved measurement indices; actual reference verification has stricter small-system limits.

`diagram` renders PNG/PDF/SVG with common structure metadata, optional `sansqrit[diagrams]`; images are not executable. `dependency_artifacts` returns DOT and graph JSON; Graphviz locally rendered. External SDK conformance remains pending for unavailable packages.

### Science and research

- `lindblad_piecewise`: column-major dense GKSL propagator, finite Hermitian Hamiltonian and validated density, bounded dimension <=16, trace and PSD after each segment. Piecewise constant only.
- `verified_trotter`: first/second-order product formula, doubling until exact bounded reference operator-norm difference meets declared tolerance.
- `gradient_report`: supported single-angle analytic adjoint or explicit shift; unsupported analytic gates fail and require finite difference explicitly. Counts evaluations, elapsed seconds, state/tape storage estimates, independent reference gradient comparison.
- `plateau_experiment`: seeded random circuits, gradient samples and bootstrap percentile interval of sample variance, not an asymptotic proof.
- `gaussian_number_conserving`: Slater determinant amplitudes and correlation matrix for single-particle orbital evolution, sorted occupied modes, capped Fock support.
- `ordered_dd`: candidate whole-circuit wire permutations for weighted DD, logical basis restoration, measured candidate node counts. No in-place sifting or generalized decision diagram claim.
- Research evidence compares small Clifford conjugation, lightcones, bipartition cutting, operator Schmidt, amplitude DAG and ZX-inspired local rewrites to dense reference. Python traced memory excludes untracked native allocations.

### Commercial and governance

- `verified_scenarios`: finite scenario, common first-stage hard binary decisions, expected and worst objective, enumerated reference vs MILP. No recourse.
- `exact_frontier`: exhaustive binary two-objective frontier, each nondominated epsilon slice independently checked by MILP.
- `benchmark_variants`: three seeded synthetic objective perturbations for scoped models; reference enumeration, HiGHS, eligible bounded exact QUBO; timings, gaps, constraints, modeled cost only with caller-specified hourly rate. No claim of actual business ROI, hardware or public held-out validation.
- `run_restricted`: restricted static circuit grammar and bounded dense work; refuses imports, arbitrary host calls, attributes, general loops, over-budget widths and operations. Not a container or general Python security sandbox.
- `ApprovedExtensions`: local versioned HMAC authenticated, digest-approved SQIR artifact install/uninstall. No remote Python loading; key management external.
- `discover_connectors`: metadata-only discovery including installed declarations and collision reporting, never automatically loads arbitrary third-party entry points.
- `performance_gate`: only matching verified workload/reference/environment/backend/timing boundary samples; explicit threshold and conservative observed timing range. Unmatched comparisons refuse. Historical CI gate baseline pending.

## Reproduction

```bash
python -m pip install -e ".[diagrams,data]"
python -m unittest discover -s tests -p 'test_a16_development.py'
python tools/research_a16_benchmark.py
python tools/benchmark_oneline.py
```

Use release kit evidence files for the exact prior selection, per-industry outcomes, local timing observations and dependency inventory. No actual GPU/QPU or noninstalled SDK was validated. No repository tag, PyPI publication or Windows installation was performed by this Linux workspace.
