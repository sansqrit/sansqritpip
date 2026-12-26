# Sansqrit 2.0.0a17 — research and execution architecture

**Alpha release, 22 December 2026.** Continuation of the 204 not-promoted
entries in the Alpha 16 241-entry register. All earlier features, documentation
and roadmap IDs remain in the distribution. An available status means the
stated bounded acceptance was implemented and locally tested, not unlimited
generality, external SDK conformance or commercial production readiness.

## Architecture and interfaces

```text
 Python one-liners / DSL / JSON canvas / XYZ-SDF H2
                  |
      validated circuits, expressions, ProblemIR
                  |
 compiler_a17: legal baseline -> vetted pass candidates -> cost/Pareto
       |                  |                       |
 proof records       resource preflight     custom device profiles
       |                  |
 execution_a17: checked sample / observe / adaptive shots / ordered batches
       |                  |                       |
       |              local jobs             seeded lockfile
       |
 MatrixEngine: local formulas, CAS, matrix blocks, expression DAGs,
               selected coordinate query -> LRU or work-aware retention
       |
 declared compatible existing CPU simulators and bounded research backends
       |
 science / QEC / chemistry / business -> reference results and evidence
```

Existing interfaces and defaults are kept. New methods are deliberately
bounded; callers opt into work-priority caching rather than silently switching
all existing workloads. Existing specialized backends may bypass the checked
wrapper; the common end-to-end calculation-planner contract remains partial.

## Matrix Engine: expression/block reuse

```python
from sansqrit.matrix_engine import MatrixEngine
from sansqrit.matrix_a9 import matrix, Expr, identity
import numpy as np
engine = MatrixEngine()
a = matrix(np.array([[1, 2], [3, 4]], dtype=complex))
e = Expr("matmul", (2, 2), (a, a))
q = engine.coordinate_query(policy="work_priority", max_cache_entries=32)
print(q.query(e, [(0,0), (1,1)]))
print(q.query(e, [(0,0), (1,1)]))
print(engine.simplify_expression(Expr("matmul",(2,2),(identity(2),a))))
```

Core A16 local formula/shape registry, sparse coordinate operations, versioned
content-addressed blocks and expression DAGs are retained. Work-priority
admission tracks charged subtree work and divides by logical retained entries.
Only content/digest-specific matches are reused. Evict cheaper retained
computations first; reject an incoming computation if it cannot repay the
logical capacity cost. This is not a predictive global cost model, native
memory accounting, or blanket speedup. Default LRU is unchanged. Symbolic
simplification removes proven identities, inverse permutations and double
adjoints; never cancels an arbitrary adjoint product.

Seeded nested 4x4 expression, four selected coordinates, eight repeated queries:
16-entry cache: charged work 1664 uncached, 1664 LRU, 198 priority.
64-entry: 1664, 1044, 148. 512-entry: 1664, 148, 148. These are internal
work units, not FLOPs or generally applicable speedup. At full capacity,
priority is not guaranteed faster than LRU. Arbitrary 500-qubit dense
execution remains exponentially expensive. Sparse support can grow under
superposition and entanglement, and formulas cannot store all possible
values or eliminate fundamental complexity. See A16 for structured 500-wire
examples and prior native CSR/BLAS comparison.

## Compiler

```python
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.compiler_a17 import optimized_candidates, proof_record, verify_proof
c = CircuitIR(2).h(0).h(0).cx(0,1).cx(0,1)
r = optimized_candidates(c, level=3, weights={"gates": 1, "depth": .5})
assert verify_proof(proof_record(c, r["selected"]["circuit"]))
```

Preset 0 retains the target-legal baseline. Presets 1–3 explore verified
adjacent, diagonal, linear, commuting and generic block candidates.
Every selected candidate is numerically equivalence-checked on bounded inputs.
Metrics include gate count, depth, multi-qubit count, T-count and configurable
synthetic duration/error proxies; not measured hardware fidelity.
Commuting scheduler preserves all shared-wire dependencies except exact
diagonal pairs; max 8 wires and 256 operations. Visual JSON canvas
(`sansqrit.canvas/1`) is data-only, not an interactive GUI. Relabeling retains
classical measurement indices. Proof records are reproducible numerical checks,
not formal theorem-prover certificates or authenticated signatures.
Givens/Gray path/projector decomposition of arbitrary U(2), U(4), U(8) emits
H/S/Rz/CNOT basis gates. Twelve random fixtures max absolute element error
1.18e-14; entangler count can be large. KAK, recursive or approximate
synthesis, and real-device validation remain outstanding.

## Execution

```python
from sansqrit.quantum.circuit_ir import bell_circuit
from sansqrit.quantum.observables import PauliSum
from sansqrit.execution_a17 import sample, observe, adaptive_observe, LocalJobs
c = bell_circuit()
print(sample(c, shots=1024))
print(observe(c, PauliSum(2, {"XX":1,"ZZ":1}), shots=1024))
print(adaptive_observe(c, PauliSum(2,{"XX":1,"ZI":1}), total_shots=4096))
with LocalJobs() as jobs:
    print(jobs.wait(jobs.submit(c, shots=256)))
```

Checked eligibility selects structural estimators, explicit backend overrides
or rejects; it does not establish optimal latency. Adaptive independent-Pauli
shot allocation uses per-term pilot variance and a nonzero variance floor,
keeps at least two final shots per term and excludes pilot shots from final
estimate. The seeded 10,000-shot fixture allocated 64 pilot, 833 final X and
9,103 final Z; estimate 1.0002197 vs exact 1.0. This does not demonstrate QML
training advantage. Lockfile validates circuit digest, Python, NumPy, SciPy,
platform and package version, backend and expected counts. Local jobs use
threads; cancellation of running work is cooperative (discard result), not
a hard OS interruption. No cloud submissions or priced provider execution.

## Chemistry model card: neutral H2

Input: two hydrogen atoms, bond 0.74 angstrom, two electrons, four spin
orbitals, real s-type contracted basis. Basis STO-3G hydrogen parameters
(3.42525091, 0.62391373, 0.16885540; contraction coefficients
0.15432897, 0.53532814, 0.44463454) are standard H STO-3G values.
References for Gaussian integral conventions and basis values:
[Gaussian integral notes](https://joshuagoings.com/assets/integrals.pdf),
[Ohio State quantum chemistry handout](https://research.cbc.osu.edu/sokolov.8/wp-content/uploads/2023/05/Handout_16.pdf).
Analytical s-Gaussian overlap, kinetic, attraction and Coulomb integrals;
RHF self-consistency and number-sector FCI; JW Pauli representation with
nuclear term included exactly once. Reference tolerance 1e-6 hartree for
rounded energy fixture; exact sector cross-check 1e-10. Local results:

| Quantity | Result |
|---|---:|
| Nuclear repulsion (hartree) | 0.7151043391 |
| RHF total (hartree) | -1.1167593074 |
| FCI total (hartree) | -1.1372838345 |
| JW vs direct sector maximum eigenvalue difference | 4.44e-16 |
| Geometry response FD agreement | 1.50e-9 |
| Basis exponent response FD agreement | 1.47e-13 |
| Contraction coefficient response agreement | 7.49e-9 |

```python
from sansqrit.chemistry_a17 import h2_model, h2_response
m = h2_model(.74, units="angstrom")
print(m["fci_energy"], m["energy_units"])
print(h2_response(parameter="distance"))
```

Dipole mapped through JW and checked against classical density; neutral
symmetric H2 near zero. Frozen projection checked against RHF, full projection
against FCI. Parity and Fenwick occupation encodings are explicit Clifford
basis transformations; no full general Bravyi–Kitaev tree claim. Geometry
and basis response use stationary-force equations with finite difference
integral derivatives, including Pulay terms, not end-to-end autodiff.
XYZ and limited V2000 SDF neutral H2 only. No general ab initio engine or
independent external chemistry SDK validation.

## Error correction, mitigation, research

- Global folding + zero-noise extrapolation uses synthetic depolarizing
  noise: error 0.0562 raw, 0.0112667 mitigated on seeded fixture; 20,000 vs
  60,000 shots. Not measured hardware improvement.
- H2 ideal joint spectral number/energy postselection: mixed fixture raw
  -0.86063 hartree, filtered -1.1372838; 14.935% discarded. This assumes ideal
  joint spectral measurement, not an implementable generic QPU protocol.
- JSON-driven illustrative fault-tolerant count estimate: distance 9,
  2,324 physical qubits, factory 12,500 cycles. Caller parameters
  (logical counts, patch factor, code phenomenology, threshold, factories,
  cycle time) explicit. Excludes routing/distillation fidelity and actual
  fault-tolerant scheduling.
- Graphlike detector model JSON and shortest syndrome-state search support
  independent faults. Reject hyperedges; no Stim/PyMatching parity.
- Exact bounded path sums retain amplitude interference, compared to local
  dense reference on 2–6 qubits. Exponential worst-case. Magic Rényi-2
  pure-state diagnostic enumerates Paulis; Bell and T-state references.
- Bounded BFS reversible synthesis, numerical Hoare subspace implications,
  explicit compute/action/uncompute with ancilla cleanliness. No general
  SAT/SMT, automatic uncomputation or formal type system.

## Commercial optimization

Local hard-linear binary rolling reoptimization repairs previous assignment
for changed constraints and solves deterministic pinned neighborhoods.
Each result checked on original model and separately solved HiGHS baseline.
Three synthetic instances objective 7, 4, 9 with zero gap; not solver-native
warm start, real commercial workload evidence, or quantum speedup.

## Reproduce / acceptance

With Python 3.12 and NumPy/SciPy versions recorded in the JSON evidence:
```sh
python -m pip install -e .
python -m unittest discover -s tests -p 'test_a17_development.py' -v
python -m unittest discover -s tests -p 'test_a*development.py'
python -m unittest discover -s tests -p 'test_a3_architecture.py'
python tools/validate_a17.py <existing-output-directory>
```
Benchmark timing is local single invocation, Python traced allocations only
(not process RSS/native allocation). Refer to release kit benchmark JSON,
logs, exact feature CSV and complete remaining workqueue. Outstanding external
SDK/GPU/QPU/cluster integration, full compiler formal methods, genuine user
studies, commercial adoption, provider pricing and production security are
not represented as completed.
