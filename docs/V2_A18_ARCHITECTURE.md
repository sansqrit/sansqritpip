# Sansqrit 2.0.0a18 — completed-only release

Alpha 18 closes 32 previously outstanding acceptance requirements. It changes
no other catalog statuses; previously incomplete work remains incomplete.
The available status refers to the actual supported and tested contract,
not unrestricted scale, remote/cloud conformance or production deployment.

## Architecture

```text
CircuitIR + native ParameterExpression       Structured matrix Expr
                  |                                 |
        verified symbolic fusion             validated binding
                  |                                 |
      CircuitExpressionPlan -> balanced expression DAG
                         |
              MatrixEngine.numeric_session
                |      |       |
          numeric    cached    analytic JVP
          result     handles   through DAG
                |      |       |
       independent state/expectation/gradient reference

     MatrixEngine.tenant_cache -> owner provisions tokens
         -> separate bounded per-tenant NumericSession
         -> immutable authenticated result handles; revoke

 CircuitIR -> Emulator.tensor_session -> doubled ket/bra network
             -> selected contraction plan -> expectation/marginal
             -> conditional-prefix sampling (no expanded vector)
             -> actual work and tensor payload verification

 CircuitIR -> verified compiler phase regions / parameter sweep
             -> checked emulator sample or observe

 State vectors / probability vectors -> native RY/RZ/CNOT preparation
 Reversible arithmetic -> X/CNOT/Toffoli with scratch cleanup
 Dynamic teleportation -> exact instrument + trajectory cross-check
```

## Numeric matrix execution

```python
from sansqrit.matrix_engine import MatrixEngine
from sansqrit.matrix_a10 import parameter
from sansqrit.matrix_a9 import Expr
import numpy as np

a, b, c = [parameter(k, (2, 2)) for k in "ABC"]
ab = Expr("matmul", (2, 2), (a, b))
abc = Expr("matmul", (2, 2), (ab, c))
data = {"A": np.array([[1, 2], [3, 4]]),
        "B": np.eye(2), "C": np.eye(2)}
engine = MatrixEngine()
with engine.numeric_session(policy="work_priority") as session:
    x = session.evaluate(abc, data)
    y = session.evaluate(abc, data)
    assert x["handle"] is y["handle"]
    assert y["work"] == 0
    z = session.evaluate(abc, {**data, "C": 2*np.eye(2)})
    print(z["value"], z["misses"], session.stats())
```

Result keys are exact bound-expression digests, not shapes alone. Numeric
results carry immutable complex128 bytes and a session-authenticated handle.
Work-aware retention ranks measured charged computation per logical byte;
LRU and disabled are explicitly selectable. Local cache budget is
retained result payload plus accounted fixed metadata; interpreter and
allocator overhead measured separately. Per-request shape, traversal,
work, temporary payload, timeout and cooperative cancellation checks.
Native BLAS operations cannot be hard interrupted and internal allocations
are outside the payload budget. Large structured expressions must use
the existing selected-coordinate APIs rather than this dense numeric
session. This is not an arbitrary 500-qubit state simulator.

Local tenant separation:
```python
cache = engine.tenant_cache(max_tenants=4)
token = cache.provision("tenant-a")
result = cache.evaluate("tenant-a", token, abc, data)
print(cache.resolve("tenant-a", token, result["handle"]))
cache.revoke("tenant-a", token)
```
Provisioning is an owner-only trusted local operation. Token checks use
cryptographic random capabilities and constant-time digest comparison;
tenants have separate result tables; re-provisioning starts cold. This is
not external SSO/RBAC, host process isolation or a public multi-tenant server.

## Differentiated PQC matrix DAG

```python
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.quantum.parameters import Parameter, sin
from sansqrit.quantum.observables import PauliSum

t = Parameter("theta")
qc = CircuitIR(2).rx(t*t, 0).cx(0, 1).ry(sin(t), 1)
plan = engine.circuit_expression(qc)
observable = PauliSum(2, {"ZI": 1, "XX": .3}).to_matrix()
with engine.numeric_session() as session:
    r = plan.run(session, {t: .3}, observable=observable, wrt=t)
    print(r["expectation"], r["gradient"])
```

The balanced noncommutative product uses stable symbolic gate slots and
fixed gate matrices, with no recompilation of unrelated subtrees. Supported
parametric gates Rx/Ry/Rz/RXX/RYY/RZZ/RZX/Phase/U1/CP; exact analytic local
angle differentials multiplied by native scalar expression derivatives.
General matrix-leaf JVP applies product, Kronecker, sum, adjoint and block
rules. This is real-directional autodiff of complex matrices, not a claim
of holomorphic calculus through conjugation. Width <=6 for complete dense
circuit embeddings; old sparse and selected methods remain independent.

## Exact compressed tensor execution

```python
from sansqrit.emulator import Emulator
from sansqrit.quantum.circuit_ir import bell_circuit
from sansqrit.quantum.observables import PauliSum

s = Emulator().tensor_session(bell_circuit())
print(s.expectation(PauliSum(2, {"XX": 1, "ZZ": 1})))
print(s.marginal({0: 1, 1: 1}))
print(s.sample(1024, seed=7))
print(s.report())
```

Ket and conjugate networks link via per-wire Pauli/marginal projectors.
Contraction candidates baseline/rank/flops/memory; deterministic exact
floating-point result. Each subsequent operator query reuses the plan.
Output remains a scalar; sampling sequentially conditions on bit prefixes
and caches evaluated prefix probabilities rather than constructing full
amplitudes. Total work, input/intermediate/live tensor elements and
prefix cache are bounded. All network edges dimension 2, no bond
truncation; intermediate rank can grow and cause explicit refusal.
Actual intermediate data sizes and operation shapes match model; payload
bytes are not process RSS. Seeded random 2–6 wire references and a structured
500-wire circuit tested; arbitrary highly entangled 500-wire circuits not
promised.

## Compiler & algorithms

```python
from sansqrit.compiler_a18 import optimize_phase_regions, verified_gradient_compile
from sansqrit.science_a18 import prepare_state, arithmetic, teleport_report

# arbitrary normalized probabilities, actual native gates
prep = prepare_state([.1, .2, .3, .4], probabilities=True)
print(prep["fidelity"], prep["depth"])

# reversible modulo addition, native X/CNOT/Toffoli
adder = arithmetic(3, "add")
print(adder["native_gates"], adder["clean_ancillas"])

# end-to-end bound sweep with independent seeds
sample_rows = Emulator().parameter_sweep(qc, [{t: .1}, {t: .5}], shots=128)
```

Maximal CNOT/phase regions resynthesized and compared against every basis
phase function and complete matrix including global phase. Adjacent symbolic
rotations fuse while retaining original parameter identifiers; analytic
gradients checked against original and independent finite differences.
State-prep uses cyclic Gray-code uniformly controlled RY and RZ rotations
with explicit phase including global phase; width 1–8, native CNOT count,
fidelity/depth reported. Arithmetic includes modular addition/subtraction,
multiply-accumulate, and less-than XOR flag, width 1–5; every scratch
ancilla uncomputed, exhaustive truth tables through width 4 and independent
statevector verification through width 2. Teleportation verifies arbitrary
complex input and four exact outcome branches (probability 0.25 each) with
reduced Bob density and feedforward trajectory counts.

## Evidence, reproduction, scientific scope

```bash
python -m pip install -e .
python -m unittest discover -s tests -p 'test_a18_development.py' -v
python tools/validate_a18.py a18_benchmarks.json
```

Benchmark JSON: disabled/LRU/priority cache policy runs in separate processes,
cold/warm binding/evaluation times, median and p95, lookup misses, charged
work, Python traced allocations and process high-water RSS. Timings include
Python overhead; RSS includes imports and the allocator, not a live buffer
estimate. NumPy BLAS baseline is included; cached work reduction is not
identical to wall-clock speedup. The independent random PQC and tensor
fixtures are local CPU evidence. No actual external SDK/QPU/GPU/distributed
execution, production deployment or commercial quantum advantage tested.

Release source includes all prior APIs, examples and architecture documents.
The completed-only CSV records the exact original acceptance requirement and
verified API(s); the full outstanding work queue remains unchanged apart from
those removals.
