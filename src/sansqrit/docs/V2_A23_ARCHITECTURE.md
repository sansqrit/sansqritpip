# Sansqrit 2.0.0a23: plugins, control flow, benchmark files and checked documentation

**Release date:** 23 December 2026. Engineering alpha on top of A22. It closes 19 roadmap rows: 16 that were partial and 3
that were not available. 266 rows remain partial, 459 are not available and 28 belong outside the package, so 753 of the 864
rows open at A20 are still open. The roadmap is not complete.

## Modules

| Module | Contents | Checked against |
|---|---|---|
| `plugins_a23` | signed approval, loading, conformance tests and an audit log for third-party packages | installed test wheels |
| `controlflow_a23` | programs with `if`, `while` and `for` on measured bits, block graph, OpenQASM 3 | separate interpreter, Qiskit Aer |
| `instances_a23` | TSPLIB95, Solomon, G-set and OR-Library files | published optima |
| `formats_a23` | supported constructs of each circuit format | the exporters themselves |
| `braket_a23` | local Braket runs; cloud tasks only with a ticket | Braket local simulator |
| `notebook_a23` | circuit diagram with sliders | a real Jupyter kernel |

See also [formats](FORMATS.md), [plugins](PLUGINS.md) and the [index of all functions](API_INDEX.md).

## Corrected in this release

- The `.sq` language now accepts the syntax its reference describes. The reference itself had examples that did not run.
- An idempotency key given with different inputs is refused; before, it returned the older job's result.
- Two processes can no longer both run a job with the same key, or break the chain of the audit log.
- `optimization.vehicle_routing` honours `max_route_distance=0`, keeps decimal distances exact and no longer loses tight time windows to rounding.
- Business workbooks accept numbers typed in Excel.
- Cirq source with barriers can be loaded by Cirq.

## Examples

Repeat until a measurement gives 1, at most ten times:

```python
import sansqrit as sq
from sansqrit.controlflow_a23 import bit

p = sq.Program(1, 1)
p.h(0).measure(0, 0)
with p.while_(bit(0, 0), max_iterations=9):
    p.reset(0).h(0).measure(0, 0)
run = sq.interpret(p)
print(run.probabilities(), run.unfinished_probability)
print(sq.program_to_qasm3(p))
```

Read and solve a routing benchmark file:

```python
from sansqrit.instances_a23 import parse_tsplib95

text = """NAME: square
TYPE: TSP
DIMENSION: 4
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION
1 0 0
2 0 10
3 10 10
4 10 0
EOF
"""
square = parse_tsplib95(text)
print(square.evaluate([[2, 3, 4]], labelled=True))
```

Rerun a circuit within limits, without a notebook:

```python
import sansqrit as sq
from sansqrit.quantum import Parameter

explorer = sq.explore(sq.CircuitIR(1).rx(Parameter("angle"), 0))
print(explorer)
```

## Performance gate

`python tools/performance_gate.py` runs the released version and the working tree in turn and compares workloads that return the
same answer. The limit is 25 percent by default and can be set with an option. A slowdown fails the gate only if both the median
and the fastest time exceed the limit in two separate measurements. Different answers are reported as not comparable. A slowdown
can be accepted only by an entry in `tools/performance_baseline.json` that names the workload, the ratio and the approver.

## Starter notebooks

`python tools/run_demos.py` runs every demo in a new kernel; `pip install "sansqrit[notebook,ortools,data]"` installs what they need.
The notebooks are in `examples/v2/notebooks`. They use generated data and state the classical reference next to each result.

## Limits

- `while` loops need a maximum number of passes. `break`, `continue` and arithmetic on classical bits are not supported.
- An approved plugin is not sandboxed.
- The Braket cloud path ran against a stand-in only. No cloud service, GPU, cluster or quantum computer was used.
- Reading a benchmark file does not mean solving it to optimality. `solve` refuses constraints its solver cannot respect.
- Service time counts towards the route limit in TSPLIB files, and coordinates of type GEO are truncated to whole degrees. The first
  is our reading of the format; the second reproduces the published optima.

## Sources

[TSPLIB95 format](https://www.or.uni-bonn.de/lectures/ws17/co_exercises/programming/tsp/tsp95.pdf),
[CVRPLIB](https://galgos.inf.puc-rio.br/cvrplib/), [OR-Library job shop](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/jobshop1.txt),
[G-set](https://web.stanford.edu/~yyye/yyye/Gset/), [OpenQASM 3](https://openqasm.com/).
