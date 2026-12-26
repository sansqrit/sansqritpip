# Sansqrit

A quantum SDK for Python: build and compile circuits, run them on many kinds of simulator, export them to other tools, work
with large structured matrices, and solve business problems with classical solvers next to an honest quantum comparison.

Version **2.0.0a47** (alpha, not production certified). Python 3.10 to 3.14. NumPy and SciPy are the only requirements. MIT licence.

- [Install](#install)
- [Five-minute start](#five-minute-start)
- [New in 2.0.0a47](#new-in-200a47)
- [Architecture](#architecture)
- [Large qubit counts](#large-qubit-counts)
- [What is in the SDK](#what-is-in-the-sdk)
- [Examples](#examples)
- [Command line](#command-line)
- [Security](#security)
- [Status, testing and honest limits](#status-testing-and-honest-limits)

## Install

The newest code is in this repository:

```bash
pip install "sansqrit @ git+https://github.com/sansqrit/sansqritpip"
```

PyPI has the release before it, **2.0.0a46**. Ask for it by number, because plain `pip install sansqrit` still gives 0.3.6:

```bash
pip install sansqrit==2.0.0a46
```

Optional parts are installed as extras, for example `pip install "sansqrit[qiskit,qec] @ git+https://github.com/sansqrit/sansqritpip"`:

| Extra | Adds |
|---|---|
| `ortools`, `solvers`, `decision`, `data` | OR-Tools solvers; Excel, Parquet and pandas input |
| `qiskit`, `aer`, `cirq`, `qsim`, `braket`, `pennylane`, `pytket`, `pyzx`, `qsharp`, `cudaq`, `quil`, `qir`, `mlir` | bridges to other quantum tools |
| `devices`, `azure`, `helios` | provider adapters (IBM, Azure Quantum, Helios) |
| `qec`, `smt`, `qcec`, `symbolic` | Stim and PyMatching; proof and equivalence tools |
| `gpu`, `cuquantum`, `cluster`, `mpi`, `dask`, `ray` | GPU and multi-process execution |
| `torch`, `jax`, `tensorflow` | the same circuits inside these frameworks |
| `sign`, `plugins`, `vault` | signed approvals, sandboxed WebAssembly plugins, key storage |
| `streams`, `objects`, `lakehouse`, `graph`, `science` | Kafka, MQTT and SSE; object stores; Delta and Iceberg; graph data; HDF5 |
| `diagrams`, `notebook` | plots and notebook helpers |

## Five-minute start

A circuit:

```python
from sansqrit.quantum import StatevectorSimulator
from sansqrit.quantum.circuit_ir import CircuitIR

bell = CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1])
counts = StatevectorSimulator().run(bell, shots=1000, seed=7)
assert set(counts) == {"00", "11"}
print(counts)
print(bell.to_qasm2())                      # OpenQASM 2; to_qasm3() for OpenQASM 3
```

A symbolic parameter, its expectation value and gradient, and VQE:

```python
from sansqrit.quantum import (CircuitIR, Estimator, Parameter, PauliSum, h2_hamiltonian_sto3g,
                              hardware_efficient_ansatz, parameter_shift_gradient, vqe)

theta = Parameter("theta")
circuit = CircuitIR(2).rx(2 * theta + 0.5, 0).cx(0, 1)
observable = PauliSum(2, {"ZZ": 1.0})
print(Estimator().run(circuit, observable, [0.3]).values)
print(parameter_shift_gradient(circuit, observable, [0.3]).gradient)

result = vqe(h2_hamiltonian_sto3g(), hardware_efficient_ansatz(2, 1))
assert result.converged                     # true only when it matches exact diagonalisation
print(result.energy, result.exact_energy)
```

A business decision, checked against its own constraints:

```python
import sansqrit as sq

sq.search("routing")                                  # ranked list of functions
sq.describe("logistics.vehicle_routing")              # inputs, outputs, solvers, limits
problem = dict(locations=[(0, 0), (2, 1), (1, 3), (4, 2), (3, 4)], demands=[0, 1, 2, 1, 2], vehicles=[3, 3])
print(sq.plan("logistics.vehicle_routing", **problem).explain())   # dry run: solver, size, cost
answer = sq.run("logistics.vehicle_routing", **problem)
print(answer.summary())
print(answer.solution["routes"])
```

## New in 2.0.0a47

**Folded matrices.** Equal blocks of a matrix, up to a common factor, are stored once and each block product is computed once.

```python
import numpy as np
from sansqrit import MatrixEngine

engine = MatrixEngine()
ten = engine.fold(np.ones((10, 10), int))                  # any shape; whole numbers stay exact
assert engine.multiply(ten, ten).entry(9, 9) == 10

huge = engine.folds(exact=True).uniform(100)               # 2**100 rows, every entry 1, never expanded
square = engine.multiply(huge, huge)                       # 100 block products
assert square.entry(0, 0) == 2 ** 100
assert square.block(459, 997, 10).node_count == 90         # a view of one block; nothing is computed

later = engine.deferred(ten, ten, ten)                     # a product that is computed only where you ask
assert later.entry(0, 0) == 100
```

Exact numbers for Clifford+T circuits, so a circuit and its inverse give exactly the identity:

```python
from sansqrit import MatrixEngine
from sansqrit.quantum.circuit_ir import CircuitIR

engine = MatrixEngine()
forward = engine.fold_circuit(CircuitIR(2).h(0).t(0).cx(0, 1), exact=True)
back = engine.fold_circuit(CircuitIR(2).cx(0, 1).tdg(0).h(0), exact=True)
assert engine.multiply(back, forward) == engine.folds(exact=True).identity(2)
```

Folding pays for matrices with repeating blocks. It does not pay for general ones: a random 64 x 64 product took 6 seconds and
45 MB folded, under 1 ms and 192 KB with NumPy. `multiply` therefore uses it only when you give it a folded matrix, and
`multiply_adaptive` only for folded operands or where every other method would refuse. Details and measurements:
[Alpha 47](docs/V2_A47_ARCHITECTURE.md).

**Also changed**

- Python plugins load only when the manager is made with `unsandboxed_python=True`; sandboxed WebAssembly plugins are unchanged.
- A matrix token holds only a fingerprint and needs a store to be read: `to_token(matrix, store=...)`.
- Every record of the job store and queue carries its tenant, including in files from earlier versions.
- `ibm_a47` records what an IBM device looked like, the quantum seconds of a job, and a comparison with and without error
  suppression. It has been tested against a local stand-in only, not on IBM hardware.

## Architecture

```mermaid
flowchart TB
  S["Surfaces: Python library, .sq language, command line, notebooks, (visual builder)"]
  W["Workflows: decision functions, studies, experiments, hybrid runs"]
  C["Compiler: passes, routing, translation, verification"]
  P["Planner: chooses a way to calculate and says why not the others"]
  X["Execution: simulators, device emulator, provider adapters"]
  M["Matrix Intelligence Core: lookup, reuse, folding, stores"]
  F["Foundations used by every layer: contracts, tenants, budgets, jobs, audit, secrets, plugins, release review"]
  S --> W --> C --> P --> X
  X --- M
  F -.- S
  F -.- W
  F -.- C
  F -.- X
```

| Layer | Main modules |
|---|---|
| Contracts and registry | `contracts`, `sq.search`, `sq.describe`, `sq.plan`, `sq.run`, `sq.generate_code`, `sq.compare_scenarios` |
| Data and problems | `data_io` (CSV, Excel, JSON, Parquet, DataFrame), `problem` (`ProblemIR`, `QUBO`, Ising) |
| Circuits and compiler | `quantum.circuit_ir`, `compiler`, `stack_a24`, rewrite rules, synthesis, routing, equivalence checks |
| Planner and simulators | `planner_a31` (`plan_execution`, `execute`), `quantum.StatevectorSimulator`, `emulator` |
| Matrices | `matrix_engine`, `weighted_dd`, `smx_a27`, `store_a27`, `reuse_a35` |
| Verify and decide | `evidence` (checks, verdicts, evidence packs, replay) |
| State and service | `jobs` (lifecycle, SQLite store, artifacts, hash-chained audit), `gateway_a39`, `workspace_a45`, `operations_a39` |

In local mode every call runs in your own process, with no server and no network. A service exists only if you start the
gateway or the workspace. Writing results back to a business system is off until a target is named, and then needs an approval
by another person. More: [architecture](docs/ARCHITECTURE.md).

The **visual builder** is a separate project, [sansqrit/sansqritPy](https://github.com/sansqrit/sansqritPy), written in Node.js
and JavaScript with its own simulator.

## Large qubit counts

A general state of n qubits has 2^n complex numbers: 30 qubits need 16 GiB, and each further qubit doubles that. No method here
changes this. Large circuits work when they have **structure**, and each method needs a different one:

| Structure of your circuit | Way to calculate | Note |
|---|---|---|
| small and arbitrary | state vector (`dense`, `gpu`, `sparse`) | the default limit is 26 qubits |
| only Clifford gates | stabilizer tableau | hundreds of qubits |
| few states have weight | sparse, sharded and hierarchical engines | grows with the number of nonzero amplitudes |
| little entanglement | matrix product states and tensor trains | approximate when bonds are cut; the error is reported |
| qubits fall into independent groups | factor engine | each group is simulated alone |
| you need a few amplitudes or expectation values | tensor networks, causal cones | cost follows the network, not 2^n |
| repeating blocks | decision diagrams and folded matrices | exact or rounded |
| can be cut into pieces | circuit cutting and distributed execution | cost grows with the number of cuts |

The planner reads the circuit and picks, and says why the other ways were refused:

```python
from sansqrit.planner_a31 import execute, plan_execution
from sansqrit.quantum.circuit_ir import CircuitIR

ghz = CircuitIR(100, 100).h(0)
for i in range(99):
    ghz.cx(i, i + 1)
ghz.measure(list(range(100)), list(range(100)))
plan = plan_execution(ghz, "counts")
assert plan.engine == "stabilizer" and plan.exact
print(plan.explain())
counts = execute(ghz, "counts", shots=100, seed=1).value
assert set(counts) <= {"0" * 100, "1" * 100}
```

When nothing fits, you get a typed `ResourceLimitExceeded` with the reason, never a silent approximation. More:
[large-qubit guide](docs/LARGE_QUBIT_EXECUTION_GUIDE.md), [hierarchical shards](docs/HIERARCHICAL_TENSOR_SHARDS.md),
[examples](examples/python/large_scale).

## What is in the SDK

Each line links to the release notes that describe the area, with runnable code.

**Circuits, algorithms and compilers**

- Typed circuits with symbolic parameters, OpenQASM 2/3 import and export, and the `.sq` language ([DSL reference](docs/DSL_REFERENCE.md)); editor support for `.sq` files ([A44](docs/V2_A44_ARCHITECTURE.md)).
- Algorithms: Grover, Bernstein-Vazirani, Deutsch-Jozsa, Simon, phase estimation, amplitude estimation, counting, teleportation, superdense coding, BB84, QAOA, VQE and more, with classical answers next to them ([A36](docs/V2_A36_ARCHITECTURE.md)).
- A staged compiler with source maps, synthesis and routing ([A22](docs/V2_A22_ARCHITECTURE.md), [A24](docs/V2_A24_ARCHITECTURE.md)); proven rewrite rules and a browser circuit editor ([A30](docs/V2_A30_ARCHITECTURE.md)).
- Verified compilation: proofs that two circuits are equal, ZX and ZH diagrams, a reversible language, equality saturation and proof-carrying compilation ([A40](docs/V2_A40_ARCHITECTURE.md), [A41](docs/V2_A41_ARCHITECTURE.md)).

**Simulation, devices and hardware**

- Many simulators behind one planner ([A31](docs/V2_A31_ARCHITECTURE.md)); device emulator with noise and published calibrations ([A32](docs/V2_A32_ARCHITECTURE.md), [A45](docs/V2_A45_ARCHITECTURE.md)).
- Beyond ideal qubits: light, neutral atoms, annealers, environments with memory, leakage and crosstalk ([A33](docs/V2_A33_ARCHITECTURE.md)); qudits.
- Bridges to Qiskit, Aer, Cirq, qsim, PennyLane, Braket (local), Stim, QIR, MLIR, Q#, pytket, PyZX and Quil ([A21](docs/V2_A21_ARCHITECTURE.md), [A29](docs/V2_A29_ARCHITECTURE.md), [hardware exports](docs/HARDWARE_EXPORTS_AND_CLOUD.md)).
- Adapters for IBM Quantum, CUDA-Q and Azure Quantum. Save your own IBM key with `sansqrit ibm save`. These adapters have been tested locally; no run on IBM or Azure hardware has been made.

**Errors and physics**

- Error-correcting codes, decoders, fault-tolerant experiments that agree with Stim, surface code instructions ([A36](docs/V2_A36_ARCHITECTURE.md), [QEC](docs/QEC_FRAMEWORK.md)).
- Noise measurement, tomography, learning states and operations from counts, networks and key distribution ([A34](docs/V2_A34_ARCHITECTURE.md)).
- Chemistry from integrals to coupled cluster, fermion mappings, tensor trains and materials models ([A38](docs/V2_A38_ARCHITECTURE.md)).

**Matrices and large data**

- A file format for matrices that keeps every bit and is read in parts, stores and short tokens ([A27](docs/V2_A27_ARCHITECTURE.md)); smaller forms, decision diagrams, forecasts of time and memory and safe reuse ([A35](docs/V2_A35_ARCHITECTURE.md)); folding ([A47](docs/V2_A47_ARCHITECTURE.md)).

**Learning**

- Exact derivatives, quantum kernels and models, comparisons with classical methods, use inside PyTorch, JAX and scikit-learn ([A28](docs/V2_A28_ARCHITECTURE.md), [A37](docs/V2_A37_ARCHITECTURE.md), [measurements](docs/LEARNING_RESULTS.md)).

**Decision functions**

| Function | What it solves | Solvers (default first) |
|---|---|---|
| `optimization.linear_program` | LP / MILP with shadow prices | HiGHS |
| `optimization.knapsack` | 0/1 knapsack | HiGHS, exact enumeration, QAOA (simulator) |
| `optimization.maxcut` | weighted MaxCut | HiGHS MILP, exact enumeration, QAOA (simulator) |
| `optimization.qubo` | QUBO and Ising | exact enumeration, simulated annealing, QAOA |
| `logistics.vehicle_routing` | capacities, time windows, route length | OR-Tools, exact HiGHS MILP, savings with 2-opt |
| `health.staff_rostering` | availability, rest rules, fairness | OR-Tools CP-SAT, HiGHS MILP |
| `manufacturing.job_shop_scheduling` | release times, weighted tardiness | OR-Tools CP-SAT, HiGHS MILP |
| `finance.portfolio_allocation` | mean-variance or MAD with limits | SLSQP with cross-check, enumeration, HiGHS MILP |
| `energy.optimal_power_flow` | DC optimal power flow with prices | HiGHS |

`sq.search("")` and `sansqrit counts` list all registered functions (113). The rules:

- **Classical first.** A quantum path runs only when you ask, and keeps the classical solver as its baseline.
- **No silent fallback.** A missing solver or a size that does not fit raises an error.
- **Independent check.** Answers are rechecked against the constraints, not taken from the solver.
- **Plain verdicts.** "The quantum path did not help" is a normal result.

**Running it for others**

- REST and AI-assistant tools with tenants, budgets, audit, backup, rollback and traces; hybrid runs that survive a crash without paying twice ([A39](docs/V2_A39_ARCHITECTURE.md)).
- Checked downloads, schema changes, triggers, workflows, monitoring and data sets with licence and digest ([A26](docs/V2_A26_ARCHITECTURE.md)); proofs and repair of plans ([A42](docs/V2_A42_ARCHITECTURE.md)).
- MPI, Dask and Ray workers; Delta, Iceberg and graph data; signed packages ([A43](docs/V2_A43_ARCHITECTURE.md)); streams, object and time-series stores, secrets and a workspace ([A45](docs/V2_A45_ARCHITECTURE.md)).
- A pilot gate, model cards with revocation and sandboxed plugins ([pilot playbook](docs/PILOT_PLAYBOOK.md), [runbook](docs/RUNBOOK.md), [plugins](docs/PLUGINS.md), [contributing](CONTRIBUTING.md)).

## Examples

`examples/python` holds 525 Python programs. Each one checks its own result with `assert`, and all of them run as tests.

| Folder | Programs | Topics |
|---|---|---|
| [circuits](examples/python/circuits) | 110 | gates, parameters, simulators, measurement, export, the `.sq` language |
| [algorithms](examples/python/algorithms) | 105 | oracle algorithms, search, estimation, protocols, variational methods |
| [large_scale](examples/python/large_scale) | 105 | folding, stabilizers, tensor trains, decision diagrams, planners, cutting |
| [physics_and_errors](examples/python/physics_and_errors) | 105 | noise, error correction, tomography, Hamiltonians, chemistry |
| [applications_and_platform](examples/python/applications_and_platform) | 100 | decisions, data, jobs, gateway, plugins, governance |

From a copy of this repository:

```bash
python examples/python/circuits/001_bell_state.py       # one program
python tools/run_examples.py                    # all of them
```

`examples/` also holds the earlier `.sq` programs, notebooks and a sample plugin ([external_plugin](examples/external_plugin)).

## Command line

```bash
sansqrit search routing
sansqrit solve optimization.knapsack --set "values=[6,5,4]" --set "weights=[3,2,2]" --set capacity=4
sansqrit run program.sq                  # a .sq program; add --isolated for programs you do not trust
sansqrit estimate 40                     # memory of a dense state and other strategies
sansqrit backends                        # simulators and bridges
sansqrit solvers                         # installed solvers
sansqrit catalog summary                 # status of the roadmap
```

To use your own IBM Quantum key, run `sansqrit ibm save` and type the key when asked; it is kept encrypted.

`sansqrit --help` lists the rest, including `jobs`, `convert`, `compile-ir`, `emulate-ir`, `tariffs` and `doctor`.

## Security

- Workers bind to 127.0.0.1 unless you give a token or explicitly allow an insecure interface.
- `.sq` file helpers reach only paths inside `SANSQRIT_WORKSPACE`; `SANSQRIT_SANDBOX=1` disables file access.
- Releases before 2.0.0a22 let a crafted `.sq` program run commands on the host. Do not use them with programs you do not trust.
- A Python plugin that you turn on is ordinary Python with no sandbox. WebAssembly plugins are sandboxed.

## Status, testing and honest limits

The roadmap register has 1,353 rows: 1,231 available, 15 available from 0.3, 71 partial, 23 not available and 13 outside the
package. "Available" means a scoped implementation with local tests, **not** an independently certified or commercially proven
product. `sq.catalog.search("tomography")` shows each row with its limits, and a row that is not built raises an error instead
of returning a made-up result.

```bash
python -m pytest
```

- Known defect in the older `sansqrit.qec` module: the `shor9` and `steane7` encoders do not produce the code state, and
  syndromes of the `five_qubit` code are wrong. The examples do not rely on them.
- No quantum advantage is shown anywhere in this package.
- No run on quantum hardware, GPU or a multi-node cluster has been made for this release.
- No outside review, customer pilot or legal review has taken place.
- Simulation of an arbitrary circuit is limited by memory, as described under [large qubit counts](#large-qubit-counts).

Older material: [change log](CHANGELOG.md), [full 0.3.6 manual](docs/LEGACY_README_0_3_6.md) (the 0.3 language and API still work).
