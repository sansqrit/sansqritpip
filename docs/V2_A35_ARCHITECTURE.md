# Alpha 35: smaller matrices, diagrams, forecasts and using results again

This release is about cost. It adds forms for matrices and states that use their structure, forecasts of time and memory that are checked on new circuits, and several ways to use a result twice without ever getting a wrong one.

Many of these forms are smaller but slower. The tables below say so. Times were measured with one thread on one Windows computer with Python 3.14 and NumPy 2.5; run the studies on yours before you decide.

| Module | What it does | Checked against |
| --- | --- | --- |
| `lowrank_a35` | hierarchical matrices, operators in two parts, tensors as small pieces | full arrays, stated error limits |
| `exactforms_a35` | exact numbers, one matrix for all angles, dictionaries, grammars | full arrays, exact fractions |
| `layouts_a35` | bitmaps, perfect hashing, versions, bits, symmetry, mixed precision | full arrays, the library `pyroaring` |
| `formstudy_a35` | measures every form against the ordinary way | itself with wrong forms |
| `diagrams_a35` | three kinds of decision diagrams, live reordering, tensors as diagrams | full states, node counts of MQT DDSIM |
| `forecast_a35` | time, memory and error before a run; a learned choice of the engine | circuits that were not used for learning |
| `reuse_a35` | equal expressions, dependencies, precision, several programs | direct calculation |
| `fused_a35` | circuits as prepared blocks and as steps between states | full states, sparse products |
| `adaptive_a35` | a state in parts whose form changes during the run | full states |
| `parquet_a35` | experiments and sparse matrices in Parquet files | what was written |

## Smaller forms

```python
import numpy as np
from sansqrit.lowrank_a35 import HSS, function_train, split_operator

p = np.linspace(0, 1, 512)
kernel = 1 / (1 + 25 * (p[:, None] - p) ** 2) + np.eye(512)
h = HSS.of(kernel, tolerance=1e-10)
b = np.ones(512)
print(kernel.nbytes / h.bytes, abs(kernel @ h.solve(b) - b).max())
print(split_operator(np.kron(np.eye(8), np.ones((8, 8))), 3).rank)
f = function_train(np.exp, 0.0, 1.0, 40)          # 2^40 points, never written out
print(f.total() / 2**40, f.bytes)
```

`error_bound` is a proven limit. `sampled_error` is only the largest difference that was seen at some points.

`study()` compares every form with the better one of a plain array and SciPy's compressed rows. Some lines for matrices of side 1,024:

| Form and case | Smaller by | Faster by | Pays after |
| --- | ---: | ---: | ---: |
| matrix for all angles, 200 pairs | 16.7 | 1,070 | 1 use |
| independent blocks, eigenvalues | 1.4 | 37 | 1 use |
| blocks of a symmetry, eigenvalues | 0.09 | 21 | 1 use |
| sum of products | 84 | 11 | 7,882 uses |
| bits in words, product modulo 2 | 8 | 3.1 | 1 use |
| Tucker form | 42 | 2.9 | 84 uses |
| train from samples, sum of all | 372 | 2.2 | 94 uses |
| compressed bitmap | 14 | 1.9 | 20 uses |
| operator in two parts | 120 | 1.9 | 816 uses |
| Kronecker sum | 28 | 1.7 | 1 use |
| mixed precision | 2 | 0.60 | never |
| tree of cores | 39 | 0.57 | never |
| nested blocks, smooth kernel | 17.7 | 0.55 | never |
| train of binary digits, sum of all | 1,930 | 0.40 | never |
| hierarchical blocks, smooth kernel | 5.8 | 0.30 | never |
| dictionary of values, Clifford and T gates | 6.5 | 0.28 | never |
| grammar, repeated rows | 20 | 0.27 | never |
| perfect hashing | 20 | 0.10 | never |
| function in place of a matrix | 868 | 0.08 | never |
| families of sets | 2.5 | 0.04 | never |
| Z curve, seven diagonals | 1.4 | 0.02 | never |
| 51 versions with shared tiles | 50 | 0.02 | never |
| dictionary of blocks, equal blocks | 1.4 | 0.02 | never |
| dyadic numbers | 16 | 0.01 | never |

A factor below 1 means larger or slower. More than half of the forms never gained time here: use them when memory is the limit. Noise has no structure to use, so every form that was tried on it is larger than the plain array, except lower precision.

```python
from sansqrit.formstudy_a35 import study

for line in study(size=256, repeats=1, only=["nested blocks", "bits in words"]):
    print(line)
```

`Chain` divides one error budget among several approximate operators. `split_growth` shows why cutting a circuit is limited: every CNOT gate across the cut doubled the size of the operator.

## Exact numbers and one matrix for all angles

```python
from sansqrit.exactforms_a35 import AngleMatrix, BlockBook, Cyclo
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.parameters import Parameter

print(Cyclo.root(5) ** 5 == Cyclo.root(1), Cyclo.sqrt(2) * Cyclo.sqrt(2) == Cyclo.sqrt(4))
m = AngleMatrix.of(CircuitIR(2).h(0).append("Rz", [1], [Parameter("a")]).cx(0, 1))
print(m.at([0.3]).round(3))
```

`AngleMatrix` is a sum of waves, so one form gives the matrix and exact derivatives for all angles. The number of terms can grow exponentially with the number of angles; `max_terms` stops it.

## Decision diagrams

```python
from sansqrit.diagrams_a35 import compare_growth, run_diagram
from sansqrit.quantum import CircuitIR

c = CircuitIR(8)
for q in range(8):
    c.h(q)
for q in range(4):
    c.append("CZ", [q, q + 4])
print(run_diagram(c).nodes, run_diagram(c, labels="pauli").nodes, run_diagram(c, reorder=1.5).nodes)
print(compare_growth(c)["peak"])
```

Largest number of bytes during a run with 10 qubits:

| Circuit | Vector | Nonzero list | Train | Numbers | Pauli words | No labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GHZ | 16,384 | 48 | 1,152 | 760 | 258 | 168 |
| CZ between far qubits | 16,384 | 24,576 | 43,648 | 3,720 | 258 | 1,016 |
| Fourier transform of a basis state | 16,384 | 24,576 | 320 | 400 | 258 | 6,136 |
| layers of random gates | 16,384 | 24,576 | 43,648 | 40,920 | 25,641 | 24,568 |

The last three columns are the diagrams. They win on structure and lose on random circuits, where the vector is the smallest of all. The code is Python and slow: the random circuit took 2 to 5 seconds. For speed use MQT DDSIM, whose node counts agree with ours.

## Forecasts

```python
from sansqrit.forecast_a35 import Forecast, treewidth, interaction_graph, workload

f = Forecast.of("schmidt_rank").fit(workload(30, seed=1, qubits=(4, 8)))
new = workload(10, seed=2, qubits=(4, 8))
p = f.predict(new[0])
print(p, f.check(new))
print(treewidth(interaction_graph(new[0])))
```

A factor of 1.1 means that half of the forecasts are off by at most 10%. "Guess" is the best constant answer. The last column is the time of the forecast divided by the time of the calculation itself, for these small circuits.

| Quantity | Median factor | Guess | Worst | Time of the forecast |
| --- | ---: | ---: | ---: | ---: |
| time of a full state | 1.12 | 1.62 | 1.24 | 0.02 |
| time with T gates | 1.12 | 1.32 | 1.24 | 0.02 |
| time of a train | 1.09 | 2.07 | 1.42 | 0.003 |
| effective rank | 1.20 | 1.25 | 4.8 | 0.13 |
| Schmidt rank | 1.10 | 2.00 | 3.2 | 0.08 |
| nodes of a diagram | 1.34 | 1.79 | 18 | 0.007 |
| time of a contraction | 1.08 | 1.64 | 1.43 | 0.93 |
| peak of a contraction | 1.25 | 1.41 | 1.56 | 9.7 |
| error of single precision | 1.21 | 1.40 | 1.69 | 1.0 |
| bytes of a diagram | 1.58 | 1.88 | 20 | 0.30 |
| bytes of a nonzero list | 1.15 | 2.83 | 6.0 | 0.37 |

Look at the worst cases: a forecast for a diagram can be wrong by a factor of 20. The effective rank is hardly better than a guess. The peak of a contraction needs a complete plan, which took ten times as long as these small contractions; it is useful only before large ones. `will_fit` uses the range and not the middle, and it cannot promise anything for circuits that differ from those it learned from.

`LearnedPlanner` chooses among the engines of `planner_a31`. On 14 new small circuits its choice took 1.007 times the best time; the fixed rules took 1.066 times. But planning itself took twice as long as running these small circuits. It is useful for long runs only.

## Using results again

```python
import tempfile
import numpy as np
from sansqrit.reuse_a35 import Matrices, Recipes, reuse_study

t = Matrices()
a, b = t.leaf(np.random.default_rng(0).normal(size=(4, 4))), t.leaf(np.ones((4, 4)))
print((a @ b).H == b.H @ a.H)

g = Recipes()
g.set("h", np.diag([1.0, 2.0]))
g.rule("levels", ["h"], np.linalg.eigvalsh)
g.rule("gap", ["levels"], lambda e: float(e[1] - e[0]))
print(g.get("gap"), g.runs)
with tempfile.TemporaryDirectory() as folder:
    for name, row in reuse_study(folder, size=100, repeats=1).items():
        print(name, row["direct_seconds"], row["cold_seconds"], row["warm_seconds"], row["pays_after"])
```

Milliseconds for matrices of side 600, every result compared with the direct one:

| What is used again | Direct | Empty | Filled | Pays after |
| --- | ---: | ---: | ---: | ---: |
| equal expressions | 83 | 237 | 105 | never |
| results that a change does not touch | 77 | 24 | 0.18 | 1 use |
| results that are precise enough | 3.5 | 1.4 | 0.003 | 1 use |
| a file shared by programs | 64 | 83 | 14 | 2 uses |
| parts of a train of 60 qubits | 136 | 8.2 | 5.4 | 1 use |

The first line is a warning. A matrix is named by its content, and reading all its entries takes longer than a product of this size. The table of expressions saved half of the products and still lost. `BreakEven` measures this on your computer and predicts the crossing: for one product of two matrices it was above side 700, and at 1,200 a kept product paid after 6 uses (5 were predicted).

What the caches promise:

- `Recipes` calculates again only what depends on a change, and stops where a result stays the same.
- `ToleranceCache` never answers an exact question with an approximate result.
- `SharedStore` keeps name spaces with different secrets apart. A damaged or foreign file counts as missing. The numbers are **not encrypted**; who can read the folder can read them.

## Circuits as blocks

```python
from sansqrit.fused_a35 import Blocks, Transitions
from sansqrit.quantum import CircuitIR

run = Blocks()
for angle in (0.1, 0.2, 0.3):
    state = run.state(CircuitIR(3).append("Ry", [0], [angle]).cx(0, 1).cx(1, 2))
print(run.prepared, abs(state[0]))
t = Transitions.of(CircuitIR(40).h(0).cx(0, 39))
print(t.report["states"], t.state())
```

Eight circuits with 12 qubits and two different structures took 42 ms gate by gate, 152 ms with empty caches and 17 ms with filled ones. Here blocks pay from the sixth pass on. Without a cache they are 14 times slower than gate by gate, so do not use them for a circuit that runs once.

`Transitions` holds only basis states that are reached. It is small for circuits with few of them and doubles with every H gate on a new qubit; `max_states` stops it.

## States that change their form

```python
from sansqrit.adaptive_a35 import AdaptiveState
from sansqrit.quantum import CircuitIR

s = AdaptiveState(50).run(CircuitIR(50).h(3).cx(3, 47))
print(s.sample(10, seed=1), len(s.parts), s.bytes)
```

Qubits that never met are kept apart. A part is a list of nonzero amplitudes, a vector or a diagram. If a gate or a conversion does not fit into `max_bytes`, it is refused and the state stays as it was. Nothing is cut off. A list can hold up to 64 qubits, and a general state of 50 qubits fits in no form.

## Parquet files

```python
import tempfile
from scipy import sparse
from sansqrit.parquet_a35 import TransitionCatalog

with tempfile.TemporaryDirectory() as folder:
    c = TransitionCatalog(folder)
    key = c.add_matrix(sparse.eye(1000) * 1j)
    c.add_experiment("ring", {"angle": 0.3}, {"energy": -1.2}, matrices=[key])
    print(c.rows(key, 10, 12).nnz, c.experiments()[0]["results"])
```

One million entries in a matrix of side 200,000:

| File | Megabytes | Write (s) | Read (s) | Read 1% of the rows (s) |
| --- | ---: | ---: | ---: | ---: |
| Parquet | 15.5 | 0.52 | 0.22 | 0.009 |
| SciPy file | 20.8 | 0.019 | 0.019 | 0.020 |
| SciPy file, compressed | 11.6 | 0.57 | 0.073 | 0.070 |
| text | 37.5 | 3.3 | 1.0 | 1.0 |

Use Parquet if other programs read the data or if you need a part of a large file. For whole matrices in Python, SciPy's own file is faster.

## Status

This release closes 56 roadmap rows. 293 rows of the A20 backlog remain open: 125 partial, 140 not available and 28 outside the package.
