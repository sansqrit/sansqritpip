# Alpha 31: one core, one planner

This release closes 36 roadmap rows (21 partial, 15 not available before). 438 rows of the A20 backlog remain open: 147 partial, 263 not available and 28 outside the package.

Everything ran on one computer. No cloud service, device or GPU was used. No method here is new; [the core report](CORE_REPORT.md) names the established work behind each part and shows where it is slower than SciPy or MKL.

| module | what it does |
|---|---|
| `planner_a31` | one list of all engines, one planner in front of them |
| `core_a31` | faster gate kernels, and a switch back to the old loop |
| `qnode_a31`, `jit_a31` | derivatives through measurements; whole training loops compiled |
| `sweep_a31` | many settings of one circuit; cost of loading and reading data |
| `partition_a31` | circuits cut into groups |
| `forms_a31` | why two circuits are equal, step by step |
| `exact_a31` | gates and states without rounding |
| `template_a31`, `expression_a31` | formulas as data, and expressions that are calculated once |
| `cache_a31`, `scalars_a31`, `mkl_a31` | caches and tables that must prove their worth, comparison with MKL |
| `study_a31`, `widths_a31` | which form suits which circuit; exact sizes for 1 to 500 qubits |
| `routes_a31`, `versions_a31` | every algorithm on the new core; tested versions of other packages |

## Ask, and see who answers

```python
from sansqrit.planner_a31 import execute, memory_budget, plan_execution, trace
from sansqrit.quantum import CircuitIR

ghz = CircuitIR(300).h(0)
for q in range(299):
    ghz.cx(q, q + 1)
print(plan_execution(ghz, "counts").explain())
print(execute(ghz, "counts", shots=100, seed=1).value.keys() <= {"0" * 300, "1" * 300})

chain = CircuitIR(40)
for q in range(39):
    chain.append("Ry", [q], [0.3 + q / 10]).cx(q, q + 1)
result = execute(chain, "expectation", observable={20: "Z"})
print(result.plan.engine, result.value)

with trace() as seen, memory_budget(1 << 20):
    CircuitIR(3).h(0).statevector()
print(seen)
```

The planner chooses the engine with the smallest forecast of memory and lists why every other one was refused. If nothing fits, `execute` raises an error with all reasons. An approximation needs `allow_approximate=True` and comes with a bound of its error.

Every simulator in the package, also those of version 0.3, reports to the same list before it allocates a state. `memory_budget` therefore limits all of them, and an inner block cannot raise the limit of an outer one. It counts the first allocation of each engine, not the memory of the whole program.

## The old core is still there

```python
from sansqrit.core_a31 import core_mode
from sansqrit.quantum import CircuitIR

c = CircuitIR(14).h(0).cx(0, 13)
with core_mode("reference"):
    old = c.statevector()
with core_mode("check"):      # both, and an error if they differ
    new = c.statevector()
print(abs(old - new).max() < 1e-12)
```

`SANSQRIT_CORE=reference` does the same for a whole program. All tests of the package pass with the new core, with the old one and in the comparing mode. In the core report the new kernels were 2.5 to 14 times faster on circuits with 16 and 20 qubits; an earlier run gave 4 to 9 times. Below 12 qubits they are slower for small gates, so the plain loop stays in use there.

## Derivatives through measurements

```python
import numpy as np
from sansqrit.qnode_a31 import mean, qnode, results

@qnode(3, clbits=2)
def teleport(c, angle):
    c.append("Ry", [0], [angle]).h(1).cx(1, 2).cx(0, 1).h(0).measure(0, 0).measure(1, 1)
    c.append("X", [2], condition=(1, 1)).append("Z", [2], condition=(0, 1))
    return mean({2: "Z"}), results([0, 1])

value, bits = teleport(0.7)
print(np.isclose(value, np.cos(0.7)), bits)
print(np.isclose(teleport.jacobian(0.7)[0], -np.sin(0.7)))
print(teleport.with_shots(1000, seed=1).report(0.7).jacobian_errors[0])
```

All results of measurements are followed and added with their weights. The number of branches is limited by `max_branches`. NumPy functions work on the arguments, and the function can be part of a longer classical calculation with `autodiff_a28`. Values and derivatives agree with PennyLane to 1e-12. `counts()` has no derivative.

With JAX installed, `compile_training` compiles all steps of a training loop at once. For the hydrogen molecule on 2 qubits with 200 steps, the loop took 0.49 s step by step and 0.008 s compiled, after 1.03 s of compiling. It pays from the third run on. A single energy pays only after about a thousand calls, and at 16 qubits with 64 bits never.

## Many settings, and an honest account

```python
import numpy as np
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.parameters import Parameter
from sansqrit.sweep_a31 import Timing, account, compiled_sweep

a = Parameter("a")
c = CircuitIR(3).h(0).cx(0, 1).append("Ry", [1], [a]).cx(1, 2)
print(compiled_sweep(c).expectations(np.linspace(0, 3, 5)[:, None], {0: "Z", 2: "Z"}))

machine = Timing(3e-8, 3e-7, 1e-6, 2e-4, 0.5, 0.3, 0.00035)
bill = account([0.1, 0.5, 2.0, 1.0], CircuitIR(2).h(0).cx(0, 1), "probabilities", precision=0.02, timing=machine)
for line in bill["table"]:
    print(line)
print(bill["shots"], bill["seconds"], bill["price"])
```

100 settings took 0.01 s instead of 0.20 s on 4 qubits, 0.05 to 0.08 s instead of 0.57 s on 8, and 2.1 s instead of 3.05 s on 12. The gain shrinks as the state becomes the work.

`account` counts what is often left out: loading the numbers, repeating the circuit for the wanted precision, and putting the answer together. The times in `Timing` are yours; the ones above are an example, not a device.

## Cut a circuit

```python
from sansqrit.partition_a31 import amplitudes, plan_partition
from sansqrit.quantum import CircuitIR

c = CircuitIR(60)
for q in range(60):
    c.append("Ry", [q], [0.1 * q])
for q in range(59):
    c.append("CZ", [q, q + 1])
plan = plan_partition(c, max_group=15)
print([len(g) for g in plan.groups], plan.terms, plan.slices)
print(amplitudes(c, [0, 1], plan=plan).values)
```

This suits circuits with few gates between groups. Every cut gate multiplies the work, and a plan that does not fit into `max_bytes` is refused.

## Why are these two circuits equal?

```python
from sansqrit.forms_a31 import explain_forms
from sansqrit.quantum import CircuitIR

a = CircuitIR(3).h(0).append("SWAP", [1, 2]).rz(0.3, 0).rz(0.4, 0)
b = CircuitIR(3).h(0).rz(0.7, 0).cx(1, 2).cx(2, 1).cx(1, 2)
print(explain_forms(a, b).text)
```

Each step names the gates that are replaced and the difference of their matrices. If no small steps are found, the report has one step for the whole circuit. Where a circuit came from is reported if it carries that record, otherwise as "unavailable". It works up to 8 qubits.

## Without rounding

```python
from sansqrit.exact_a31 import exact_state, exactly_equal
from sansqrit.quantum import CircuitIR

c = CircuitIR(1).h(0).append("T", [0]).h(0)
print(exact_state(c).text(0))
print(exactly_equal(CircuitIR(1).h(0).h(0), CircuitIR(1)))
```

Angles must be multiples of π/256; others are refused, not rounded. Use `exactly_equal` to prove that two small circuits have the same matrix.

## Formulas as data

```python
import numpy as np
from sansqrit.expression_a31 import ExpressionGraph
from sansqrit.template_a31 import registry

t = registry()["matmul"]
a, b = np.eye(4), np.arange(16.0).reshape(4, 4)
plan = t.plan({"A": a.shape, "B": b.shape}, [(1, 2)], patterns={"A": a != 0, "B": b != 0})
print(plan.terms, plan.evaluate(t, {"A": a * 2, "B": b}))

g = ExpressionGraph()
x, y = g.matrix(a), g.matrix(b)
print((x @ y + 2 * (x @ y)) is 3 * (x @ y))
print(g.row(g.gate(500, [[0, 1], [1, 0]], [499]), 0).keys() == {1 << 499})
```

A formula is read by a small parser of its own and cannot call code. A plan works only for the template, version and formula that made it.

## Caches and tables have to pay

- `WorkCache` predicts from measurements whether finding a result again is faster than calculating it. On a mix with many repeats it saved 20 to 35 % of the time against no cache. It was not better than simply keeping the most recent results, but it stored about half as many. Without repeats any cache cost 20 to 50 % more, because keys take time too.
- `ScalarTable` measures both ways when it is made and uses the table only if that is faster.
- `FixedSide` (`ProductPlan.with_left`) is faster than SciPy when the same large sparse matrix is multiplied with new values often enough: 13 to 561 times in the core report. For bands SciPy stays faster, and for two-qubit gates it did in one of two runs. Against MKL the result depends on the run: faster on four of five workloads in the core report of this release, on two of five in an earlier run. MKL plans much faster in both.
- `zfp_pack` gives back every bit. It was smaller than zlib with sorted bytes in one of seven families, a smooth surface. Measure your own data with `zfp_study`.

## Which form suits which circuit

`family_study` builds eight families of circuits as vector, sparse state, decision diagram, tensor train, tableau and others, and reports forecast, memory, time and error. Failures stay in the table with their reason. `bond_growth` shows that random deep circuits need all bonds: an exact train is refused there, and cutting to 32 of 64 bonds leaves an error that is reported next to its bound.

`catalog_footprint` counts what a catalogue of all gates on all places would need: 231,794,001 entries for 500 qubits, about 21 GB. This package stores 44 patterns in 3,327 bytes and builds the rest when you ask.

## Other packages

```python
from sansqrit.versions_a31 import version_table

for row in version_table("data"):
    print(row["package"], row["limits"], row["state"])
```

CI installs the oldest and the newest listed versions and runs the comparisons with both. Versions in between are not tested. A missing package raises an error that contains the command to install it. The smallest version of Qiskit is now 1.1.

## Fixed

- **`quantum_phase_estimation` of version 0.3 gave wrong phases** for most inputs, because the inverse transform received its qubits in the opposite order.
- **`superdense_coding` of version 0.3 exchanged its two bits** when they differed.
- The 0.3 transform `qft` and all other library algorithms were checked again with both cores: 39 algorithms, all right.
- With Aer 0.15 and 0.16, `run_aer` with a noise model gave wrong counts for two-qubit noise without an error. These versions read matrices marked as read-only in the wrong order; they now receive copies.
- The PennyLane device needed a class that only PennyLane 0.44 and later has. It now also works with 0.40, the oldest supported version.
