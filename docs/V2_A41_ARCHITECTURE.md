# Alpha 41: compilers you can check

This release makes circuits smaller by equality saturation, attaches a checkable list of steps to a compiled circuit, chooses between circuits by a cost model, targets QIR and TKET, checks dynamic circuits against a device description, and puts the error budgets of the approximate modes on one page.

It was tested on one computer (CPU). No hardware, GPU or cloud run was made, and no device or service was asked: a "device" here is a description that you write. The tests were written by the assistant that wrote the code; no person has reviewed them.

| Module | What it does | Checked against |
| --- | --- | --- |
| `egraph_a41` | equality saturation over gate lists | unitary matrices |
| `certificate_a41` | compiled circuit with a list of small steps and a separate checker | unitary matrices, altered certificates |
| `cost_a41` | cost model, fitted to measurements, used to choose | a noisy density-matrix simulation in the tests |
| `qir_a41` | QIR for a target, validators, conformance with a device description | LLVM, Quantinuum's `qir-qis`, Q# programs |
| `dynamic_a41` | dynamic programs against a device description | exact interpreter, OpenQASM 3 and QIR round trips |
| `tket_a41` | TKET places and routes; Sansqrit checks the result | unitary matrices, outcome probabilities |
| `budget_a41` | known and unknown error terms of the approximate modes | exact states and evolutions |

## Smaller circuits

```python
from sansqrit import saturate_optimize, compile_with_proof, check_certificate
from sansqrit.quantum import CircuitIR

c = CircuitIR(3).h(0).t(1).h(0).cx(1, 2).t(1).h(2).h(2).cx(1, 2)
found = saturate_optimize(c)
assert [i.name for i in found.circuit] == ["S"]
assert found.report["max_difference"] < 1e-9

certificate = compile_with_proof(c)
assert check_certificate(certificate, source=c)["valid"]
assert certificate["report"]["after"]["gates"] < certificate["report"]["before"]["gates"]
```

`saturate_optimize` (Willsey et al., [egg](https://arxiv.org/abs/2004.03082)) stops at its limits, so it returns the cheapest circuit it has seen, not the cheapest that exists. It is slow on long circuits: 200 gates on 10 qubits used the whole 30-second limit. `compile_with_proof` is much faster and only cancels, merges and turns gates. Its certificate is checked on windows of at most 6 qubits, so a circuit on 200 qubits can be checked; the matrices are floating point numbers and the certificate is not signed. See proof-carrying code (Necula, POPL 1997) and [VOQC](https://arxiv.org/abs/1912.02250) for a compiler proved in a proof assistant, which this is not.

## A cost model

```python
from sansqrit import CostModel, choose_circuit
from sansqrit.quantum import CircuitIR

model = CostModel(two_qubit_error=0.01)
source = CircuitIR(2).h(0).h(1).cx(0, 1).h(0).h(1)
out = choose_circuit(source, {"as written": source, "turned": CircuitIR(2).cx(1, 0)}, model)
assert out["best"] == "turned" and out["change"]["gates"] == -4
```

`fit_cost_model` finds the one-qubit error, two-qubit error and idle rate from circuits whose success was measured ([Nishio et al.](https://arxiv.org/abs/1903.10963)). The test measures with a simulation; no hardware calibration was used. The model knows no crosstalk and no coherent errors.

## QIR

```python
from sansqrit import QirDevice, qir_adapt, qir_round_trip
from sansqrit.quantum import CircuitIR

bell = CircuitIR(2, 2).h(0).cx(0, 1).measure(0, 0).measure(1, 1)
build = qir_adapt(bell, target="helios")
assert build.checks["sansqrit"] == "passed"      # "llvm" and "qir-qis" run when their packages are there
line = QirDevice("line", 3, coupling=((0, 1), (1, 2)))
assert qir_round_trip(bell, line)["distance"] < 1e-9
```

Targets are the base and adaptive profiles of the [QIR specification](https://github.com/qir-alliance/qir-spec) and `helios`, the instructions that Quantinuum's validator accepts. `pip install "sansqrit[qir,helios]"` adds LLVM's verifier and that validator. A program that waits in a loop for a measurement is in neither profile and is refused.

## Dynamic circuits

```python
from sansqrit import DynamicDevice, validate_dynamic
from sansqrit.quantum import CircuitIR

c = CircuitIR(2, 2).h(0).measure(0, 0)
c.append("X", [1], condition=(0, 1))
c.measure(1, 1)
report = validate_dynamic(c, DynamicDevice("d", 2))
assert report["conforms"] and report["round_trip"] == {"openqasm3": "equal", "qir": "equal"}
assert not validate_dynamic(c, DynamicDevice("no-feed-forward", 2, conditional=False))["conforms"]
```

The features follow [OpenQASM 3](https://arxiv.org/abs/2104.14722). The exact round-trip comparison is limited to 6 qubits.

## TKET

```python
from sansqrit import tket_compile
from sansqrit.quantum import CircuitIR

c = CircuitIR(3).h(0).cx(0, 2).t(2).cx(0, 2)
out = tket_compile(c, [(0, 1), (1, 2)])
assert out["connected"] and out["equivalent"]
```

Needs `pip install "sansqrit[pytket]"` ([TKET](https://arxiv.org/abs/2003.10611)). Routing on a sparse graph and the rewriting to CNOT, Rz, SX and X often give more gates than the source had; `before` and `after` show it.

## Error budgets

```python
from sansqrit import error_budget, error_dashboard
from sansqrit.planner_a31 import execute
from sansqrit.quantum import CircuitIR, PauliSum

c = CircuitIR(3, 3).h(0).cx(0, 1).cx(1, 2).measure(0, 0).measure(1, 1).measure(2, 2)
sampled = error_budget(execute(c, "counts", shots=1000, seed=1, engine="train", allow_approximate=True))
h = PauliSum.from_list([("ZZ", 1.0), ("XI", 0.5)])
trotter = error_budget("trotter", hamiltonian=h, time=1.0, steps=20)
mitigated = error_budget("extrapolation", {"standard_error": 0.01})
assert trotter.complete and not mitigated.complete
assert "UNKNOWN" in error_dashboard([sampled, trotter, mitigated])
```

Modes with a rule: results of the planner, sampling, tensor trains, the two engines of version 0.3 that cut, noise simulation, product formulas ([Childs et al.](https://arxiv.org/abs/1912.08854)), gate approximation, extrapolation, error cancellation, circuit cutting and the low-rank forms. Tree and grid tensor networks, sampled stabilizer sums and the photon-number cutoff have no rule: their budget says that the error is unknown.

## Not in this release

Noise-aware routing (roadmap GL-104) stays partial: it needs calibration of a real device.
