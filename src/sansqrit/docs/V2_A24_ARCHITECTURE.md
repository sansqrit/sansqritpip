# Sansqrit 2.0.0a24: compiler stack, learning models, estimates and recipes

**Release date:** 23 December 2026. Engineering alpha on top of A23. It closes 43 roadmap rows: 18 that were partial and 25
that were not available. 248 rows remain partial, 434 are not available and 28 belong outside the package, so 710 of the 864
rows open at A20 are still open. The roadmap is not complete.

## Modules

| Module | Contents | Checked against |
|---|---|---|
| `stack_a24` | compiler stages, pass manager, source map, export reports | exact comparison, Qiskit |
| `device_a24` | device descriptions, noise emulator, choice of a backend | closed forms, Qiskit Aer |
| `profiles_a24` | base and adaptive targets, postponed measurements | exact outcome probabilities |
| `explore_a24` | protected regions, search over compilers | exact comparison |
| `frames_a24` | Pauli frames, removal of unmeasured operations | exact outcome probabilities |
| `reversible_a24` | circuits from logic, uncomputation, pebbling | all inputs, exhaustive search |
| `egraph_a24` | equality saturation for Clifford+T circuits | matrices, cheapest one-qubit words |
| `sat_a24` | smallest reversible circuits, amplitudes by model counting | exhaustive search, simulator |
| `typed_a24` | single-assignment form, linear types, qubit reuse, decompiler | hand-written circuits |
| `learn_a24`, `generative_a24` | learning models with classical baselines | finite differences, known optima |
| `estimate_a24` | physical resources, shot numbers, business case | hand calculation |
| `recipes_a24` | several functions as one, signed catalogues | direct calls, tampered files |
| `jobs.queue_a24` | local queue with time limits and retries | killed processes |

## Corrected in this release

- `sq.run("name@1.0.0", ...)` ignored the version if a newer one was registered. A pinned call now stays pinned.
- Options such as `seed` and `time_limit` are checked for type and range; before, some wrong values were passed on.
- An approved job kept only some of its options. It now keeps all of them.
- `compile_circuit` can target any gate set with `U3`, `Rz` and `SX`, or `Rz` and `Ry`, plus `CNOT`, `CZ`, `ECR` or `RXX`. Before, it refused many of them.

## Compiler

Compile for a device, look up where an operation came from, and export:

```python
import sansqrit as sq
from sansqrit.stack_a24 import compile_stack

c = sq.CircuitIR(3).h(0).cx(0, 2).rz(0.4, 2)
artifact = compile_stack(c)
print(artifact.verify(), artifact.origins(0))
print(artifact.export("qasm3")["losses"])
```

Fewer T gates by equality saturation, and all useful trade-offs between several compilers:

```python
import sansqrit as sq
from sansqrit.egraph_a24 import saturate
from sansqrit.explore_a24 import pareto_search

c = sq.CircuitIR(2).cx(0, 1).t(0).cx(0, 1).h(1).append("Tdg", [0]).h(1).t(1)
small, report = saturate(c)
print(report["t_count"], report["gates"])
for row in pareto_search(c, metrics=("t_count", "two_qubit_gates"))["frontier"]:
    print(row["compiler"], row["metrics"])
```

Run a circuit on fewer qubits, and track Pauli corrections in software:

```python
import sansqrit as sq
from sansqrit.frames_a24 import track_pauli_frame
from sansqrit.typed_a24 import reuse_qubits

c = sq.CircuitIR(3, 3).ry(0.7, 0).h(1).cx(1, 2).cx(0, 1).h(0).measure([0, 1], [0, 1])
c.x(2, condition=(1, 1)).z(2, condition=(0, 1)).measure(2, 2)
r = track_pauli_frame(c)
print(r.verify(), r.outputs[2], r.report["operations_waiting_for_a_measurement"])
print(reuse_qubits(c)[1]["qubits"])
```

A typed program cannot copy or forget a qubit:

```python
from sansqrit.typed_a24 import compile_typed

program = """
fn main(t: angle) -> (bit) {
    q = new()
    s = scratch()
    q = rx(t, q)
    q, s = cx(q, s)
    m = measure(q)
    return m
}
"""
print(compile_typed(program, "main", t=0.3).report)
```

Reversible circuits with few ancillas:

```python
from sansqrit.reversible_a24 import Logic, compile_logic

f = Logic(4)
f.output(f.and_(f.and_(f.and_(0, 1), 2), 3))
for space in (2, 3):
    plan = compile_logic(f, max_ancillas=space)
    print(space, plan.report["toffoli"], plan.verify()["correct"])
```

## Learning

Every experiment reports exact and sampled accuracy on held-out rows next to two classical methods. The results are for the
data given and for simulation without noise; they do not show a quantum advantage.

```python
import numpy as np
from sansqrit.learn_a24 import experiment, reuploading

x = np.random.default_rng(0).uniform(-1, 1, (60, 2))
y = np.where((x ** 2).sum(1) < 0.6, 1.0, -1.0)
r = experiment(reuploading(2), x, y, steps=40, seeds=(0, 1), shots=500)
print(r["accuracy_with_shots"], r["classical"], r["verdict"])
```

## Estimates

```python
import sansqrit as sq
from sansqrit.estimate_a24 import business_case, estimate_resources

c = sq.CircuitIR(3).h(0).rz(0.3, 0).cx(0, 1).t(1).cx(1, 2)
r = estimate_resources(c, precision=0.01)
print(r["range"]["physical_qubits"], r["shots"])
for line in r["assumptions"]:
    print("-", line)

none = dict.fromkeys(["implementation", "integration", "data_preparation", "training", "licences", "support", "compute", "staff", "error_losses", "benefit_per_year"], 0)
print(business_case({**none, "licences": 40, "staff": 60}, {**none, "implementation": 80, "licences": 50, "staff": 20}, uncertainty={"implementation": (60, 120)})["verdict"])
```

T counts of rotations follow [Ross and Selinger](https://arxiv.org/abs/1403.2975) and [Selinger](https://arxiv.org/abs/1212.6253), the
layout follows [Litinski](https://arxiv.org/abs/1808.02892).

## Recipes

```python
from sansqrit.recipes_a24 import Recipe, Step

recipe = Recipe("buy-and-pack", "1.0", [
    Step("buy", "optimization.linear_program", {"c": [-1.0], "A_ub": [[0.5]], "b_ub": [{"$input": "money"}]}),
    Step("pack", "optimization.knapsack", {"values": {"$input": "values"}, "weights": {"$input": "weights"},
                                           "capacity": {"$step": "buy", "path": "solution.x.x0"}}),
]).pin()
result = recipe.run(money=2.5, values=[3, 4, 5], weights=[2, 3, 4])
print(result.output, result.provenance["steps"][1]["from_steps"])
```

`sign_catalogue` and `open_catalogue` exchange pinned recipes. A catalogue holds data only: it can name functions that are
installed, but cannot bring code.

## Not covered

No GPU, cloud account, cluster or quantum device was used. Device descriptions shipped with the tests are synthetic. Exact
comparisons are limited to small circuits, as stated for each function.
