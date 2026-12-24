# Alpha 40: verified compilation

This release adds ways to check that two circuits do the same, to make circuits smaller through diagrams, to prove statements about programs, and to write oracles as formulas. Every method works for every input or says that it cannot decide. None of them guesses.

It was tested on one computer (CPU). No hardware, GPU or cloud run was made. The tests were written by the assistant that wrote the code; no person has reviewed them.

| Module | What it does | Checked against |
| --- | --- | --- |
| `pathsum_a40` | circuits as sums over paths; equality for all inputs and named angles | unitary matrices |
| `smt_a40` | equality by satisfiability, with proofs that other code checks | unitary matrices, Z3 |
| `zx_a40` | ZX diagrams: simplify, extract a circuit again | unitary matrices |
| `zh_a40` | ZH diagrams: exact amplitudes | unitary matrices, state vectors |
| `stabilizer_train_a40` | states as a Clifford circuit applied to a tensor train | state vectors |
| `hoare_a40` | Hoare logic for programs with measurements and loops | the program interpreter |
| `reversible_lang_a40` | a reversible language that runs both ways and compiles | every input of the circuit |
| `oracle_a40` | circuits from formulas, with clean helper wires | truth tables, matrices |

## Are two circuits equal?

```python
from sansqrit import prove_equal, smt_equal
from sansqrit.quantum import CircuitIR

a = CircuitIR(3).ccx(0, 1, 2)
b = CircuitIR(3).h(2).ccz(0, 1, 2).h(2)
assert prove_equal(a, b).status == "equal"

x = CircuitIR(3).cx(0, 1).ccx(0, 1, 2)
result = smt_equal(x, x.copy())
assert result.status == "equal" and result.proof.check(x, x.copy())
assert smt_equal(x, CircuitIR(3).cx(0, 1)).status == "different"
```

`prove_equal` takes all gates and keeps named angles. It may answer `unknown`. `smt_equal` takes gates that map bit patterns to bit patterns with a phase, and is better at long carries. `run_smtlib` needs Z3: `pip install "sansqrit[smt]"`.

## Smaller circuits through diagrams

```python
from sansqrit import zx_optimize
from sansqrit.quantum import CircuitIR

c = CircuitIR(3).ccx(0, 1, 2).ccx(0, 1, 2)
r = zx_optimize(c)
assert r.proof.status == "equal"
assert r.found["non_clifford"] <= r.before["non_clifford"]
```

The result of `zx_optimize` is never worse than the given circuit by the chosen goal (`non_clifford`, `two_qubit`, `gates` or `depth`). The other counts can become much worse.

```python
from sansqrit import ZHDiagram, StabilizerTrain
from sansqrit.quantum import CircuitIR

c = CircuitIR(60)
for q in range(60):
    c.h(q)
c.ccz(0, 1, 2)
assert abs(ZHDiagram.of(c).amplitude(0) - 2**-30) < 1e-18

state = StabilizerTrain.from_circuit(CircuitIR(200).h(0).cx(0, 199).t(0))
assert abs(state.expectation("Z0 Z199") - 1) < 1e-9
```

## Statements about programs

```python
from sansqrit import verify_triple
from sansqrit.hoare_a40 import Assertion
from sansqrit.quantum import CircuitIR

bell = CircuitIR(2).h(0).cx(0, 1)
before = Assertion.stabilizer(2, 0, ["Z0", "Z1"])
after = Assertion.stabilizer(2, 0, ["X0 X1", "Z0 Z1"])
assert verify_triple(before, bell, after)
```

## Reversible programs and oracles

```python
from sansqrit import Oracle, ReversibleProgram

p = ReversibleProgram("""
var a:8, b:8
procedure main
    repeat 5
        a += b
        a <=> b
    end
end
""")
assert p.run(a=0, b=1) == {"a": 5, "b": 8}
assert p.run(a=5, b=8, backwards=True) == {"a": 0, "b": 1}
assert p.check(p.compile())["correct"]

o = Oracle("a + b = 9 && a < b", a=3, b=3)
assert o.check()["correct"]
assert o.search().probabilities()["success"] > 0.99
```

## Measured

One computer with 4 cores and 16 GB, Python 3.14, NumPy 2.5. Times differ from run to run.

| Case | Result |
| --- | --- |
| ZX, 16-bit adder (34 qubits) | T count 224 to 128 in 1.2 s; two-qubit gates 257 to 530, depth 82 to 631 |
| ZX, random circuit (20 qubits, 600 gates) | T count 139 to 81 in 0.8 s; two-qubit gates 278 to 979 |
| ZH, one amplitude, 60 qubits, 100 gates | 393 cases, 0.06 s, under 1 MiB (shallow circuits only) |
| ZH against state vector, 20 qubits | 0.03 s and 0.3 MiB against 1.5 s and 48 MiB |
| Stabilizer train, 300 qubits, 32 T gates | bond 1, 56 KB, 0.1 s |
| Equality of two 32-bit adders | proved in 11 s, proof checked in 17 s |
| The same by path sums, 16 bits | `unknown` after 0.7 s |
| Reversible language, 8-bit multiplication | 368 qubits, 2012 gates, 0.03 s to compile |

## Limits

- `prove_equal` does not decide every pair; some pairs with Toffoli gates on many qubits stay `unknown` or take tens of seconds.
- The ZX method often raises the number of two-qubit gates and the depth. Choose the goal that you care about.
- `zh_a40` gives amplitudes, not circuits. Deep circuits make the number of cases grow exponentially, as does any exact simulator.
- A stabilizer train is cheap only if the Clifford part or the train stays small. With a small `max_bond` the result is approximate; `error` bounds the distance.
- `verify_triple` works with floating point numbers, a tolerance of 1e-9, at most 6 qubits and 8 classical bits.
- `from` loops and recursion run but have no circuit. A compiled circuit cannot report a broken condition; `check` counts such inputs.
- Formulas and programs may be nested at most 40 deep, and one chain may have at most 200 operations.

## References

- [Amy: verification of universal quantum circuits](https://arxiv.org/abs/1805.06908)
- [Cruz-Filipe and others: checking clausal proofs](https://arxiv.org/abs/1612.02353), [SMT-LIB](https://smt-lib.org)
- [Duncan and others: simplification with the ZX-calculus](https://arxiv.org/abs/1902.03178), [reducing T count](https://arxiv.org/abs/1903.10477), [circuit extraction](https://arxiv.org/abs/2003.01664)
- [Backens and Kissinger: the ZH-calculus](https://arxiv.org/abs/1805.02175)
- [Masot-Llima and Garcia-Saez: stabilizer tensor networks](https://arxiv.org/abs/2403.08724), [Liu and Clark: Clifford-augmented matrix product states](https://arxiv.org/abs/2412.17209)
- [Ying: Hoare logic for quantum programs](https://arxiv.org/abs/0906.4586), [Liu and others: expected runtimes](https://arxiv.org/abs/1911.12557)
- [Janus playground](https://topps.diku.dk/pirc/janus-playground/), [Cuccaro and others: ripple-carry adder](https://arxiv.org/abs/quant-ph/0410184)
