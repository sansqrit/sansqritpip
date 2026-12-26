# Alpha 36: fault-tolerant experiments, logical programs, anyons and matrix algorithms

This release simulates what a fault-tolerant quantum computer does: patches of the surface code that remember, grow, join and compute, and the way from a circuit to instructions for them. It also adds anyons and eleven algorithms, each next to its classical answer.

Everything here is a simulation with a stated noise model. No quantum computer was used, and real devices also have leakage, crosstalk and drift, which are not in these models.

| Module | What it does | Checked against |
| --- | --- | --- |
| `faults_a36` | experiments from gates, joint measurements and noise; finds which results must agree | Stim, and a second simulation that follows the state |
| `patches_a36` | surface code memory, growing, moving, joining, CNOT, injected states, honeycomb code | Stim's own surface code, PyMatching |
| `codes_a36` | gauge fixing, T states that check themselves, exact and learned decoders, code library | full states, sums over all checks |
| `logical_a36` | circuits as patch instructions, places, T state factories, error budget | full states of the circuits |
| `anyons_a36` | fusion, F and R tables, braids as gates, knots | consistency equations, knot sums |
| `algorithms_a36` | walks, thermal states, equations, singular values, optimisation, kernels | exact classical results |

```mermaid
flowchart LR
  A[Clifford+T circuit] --> B[compile_logical]
  B --> C[joint measurements, prepared states, readings]
  C --> D[place_qubits]
  C --> E[plan_factories]
  C --> F[measured_rates of patches]
  D --> G[error_budget]
  F --> G
```

## Experiments with error correction

```python
from sansqrit.faults_a36 import Noise, failure_rate, fewest_faults
from sansqrit.patches_a36 import joint_measurement, resize, surface_memory, surgery_cnot

noise = Noise.same(0.003)                          # gates, waiting, reading, starting
memory = surface_memory(3, noise=noise)
model = memory.model()
print(memory.n, fewest_faults(model))              # 17 qubits, three faults for a logical error
r = failure_rate(model, shots=2000)
print(r["rate"], r["interval95"], r["median_latency_seconds"], r["decoder"])
print(fewest_faults(resize((0, 0, 3, 3), (4, 0, 3, 3), noise).model()))
print(fewest_faults(joint_measurement(3, "ZZ", noise).model()), fewest_faults(surgery_cnot(3, noise).model()))
```

You write gates, measurements and noise. The package follows the stabilizers of the state and finds the relations between results by itself. A relation that does not hold cannot appear, and a schedule that destroys a logical value is an error.

Failure of `surface_memory` over `d` rounds, with the same chance `p` for every kind of fault:

| p | distance 3 | distance 5 | distance 7 |
| ---: | ---: | ---: | ---: |
| 0.002 | 0.0026 | 0.0006 | 0.0003 |
| 0.004 | 0.0083 | 0.0072 | 0.0040 |
| 0.008 | 0.031 | 0.044 | 0.048 |
| 0.012 | 0.062 | 0.114 | 0.165 |

Below about 0.006 larger patches help, above they hurt. The decoder here is union-find in Python: median 7 µs to 0.5 ms per run at p = 0.002, up to 6 ms for distance 7 at p = 0.012. A device needs an answer about every microsecond, so this decoder is for studies and not for control.

Only `surface_memory` has helper qubits and four CNOT gates per check. All other experiments measure each check in one step that can read a wrong value. They show how the logical operations behave, and their rates are lower than those of full circuits. Rates at `p = 0.003`:

| Experiment | distance 3 | distance 5 |
| --- | ---: | ---: |
| joint measurement, result | 0.0008 | 0 of 1,500 |
| joint measurement, the other value | 0.0023 | 0.0007 |
| CNOT, Z values | 0.0070 | 0.0007 |
| CNOT, X values | 0.0105 | 0.0007 |
| growing by two columns | 0.0018 | 0 of 1,500 |
| moving to the side | 0.0050 | 0.0013 |

The honeycomb code measures only pairs of qubits, and its two logical qubits change their form in every round:

```python
from sansqrit.patches_a36 import honeycomb_memory

pair = Noise(0.002, read=0.002)
for size in (1, 2):
    m = honeycomb_memory(size, rounds=9, noise=pair).model()
    print(18 * size**2, "qubits:", fewest_faults(m), failure_rate(m, shots=1000)["rate"])
```

It needs three faults with 18 qubits and six with 72. The larger one is twelve times better at p = 0.002 and no longer better at p = 0.01.

## T states

A T state cannot be made with protected gates of a surface code. Three ways are here:

```python
from sansqrit.codes_a36 import Cultivation, reed_muller_15
from sansqrit.patches_a36 import injected_error

print(injected_error(3, 0.001, shots=4000)["Y"])   # one qubit grown to a patch
one = Cultivation(checks=1, helpers=1)             # seven data qubits, one helper
print(one.first_order, one.rate(0.001, samples=200, most=2)["logical_error"])
code = reed_muller_15()                            # T in one gauge, H in the other
state, results = code.fix(code.encode([0.6, 0.8]), "X", seed=1)
print(results)
```

| Way, p = 0.001 | error | runs kept |
| --- | ---: | ---: |
| plain circuit on seven qubits | 2.0e-3 | 98.8% |
| injected into a patch, broken relations thrown away | up to 3.0e-3 | 96% |
| one check, one helper | 2.7e-5 | 96.3% |
| one check, seven helpers | 1.3e-5 ± 0.4e-5 | 94.5% |
| two checks, seven helpers | about 1e-6 ± 1e-6 | 90.6% |

With one helper a single fault can still pass (0.017 p). With seven helpers all single faults are found, counted one by one. The last line has another uncertainty of up to 7e-6 from sets of four and more faults that were not drawn. The final check of the code is assumed to be free of errors, so real rates are higher.

## Decoders

```python
from sansqrit.codes_a36 import BestTable, CosetDecoder, NeuralDecoder, code_library
from sansqrit.qec_a22 import rotated_surface

exact = CosetDecoder(rotated_surface(5), 0.1)      # adds up all errors with the same effect
print(exact.width)
small = surface_memory(3, rounds=1, noise=Noise.same(0.01)).model()
net = NeuralDecoder(small, hidden=32)
print(net.train(20_000)[-1], BestTable(small).failure)
print([(r["family"], r["n"], r["k"], r["distance"]) for r in code_library()])
```

* `CosetDecoder` is a network with one index per check that is summed exactly. At 10% errors its rate could not be told apart from belief propagation with ordered statistics (0.107 and 0.108 at distance 3, 0.075 and 0.073 at distance 5), and it took 1.6 to 2.8 times as long. Its use is to know the best possible answer. It needs perfect syndromes and refuses codes that are too wide.
* `NeuralDecoder` learned one round of distance 3 from a million simulated runs in 6 seconds: 0.0031, union-find 0.0037, the best possible 0.0020. For three rounds it was not better than union-find (0.0197 and 0.0187). It knows only the noise and the number of rounds it was trained with.

## From a circuit to patches

```python
from sansqrit.logical_a36 import Factory, compile_logical, error_budget, measured_rates, place_qubits, plan_factories
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(3)
c.h(0).cx(0, 1).t(1).cx(1, 2).tdg(2)
p = compile_logical(c)
print(p.text().splitlines()[3:7], p.counts())
print(abs(p.run(seed=4).state())**2)               # equal to the circuit for every course of results
where = place_qubits(p, rows=1, columns=3)
print(where["places"], where["steps"], where["lower_bound"])
print(plan_factories(p, Factory(steps=11))["best"])
rates = {k: v["rate"] for k, v in measured_rates(3, Noise.same(0.002), shots=500).items()}
print(error_budget(p, rates, t_error=1e-5, steps=where["steps"]))
```

Only three kinds of instructions remain: prepare a patch, measure two patches together, read a patch. H, SWAP and Pauli gates take no time, as they only change the meaning of later results. The program is played with full states and equals the circuit.

Limits: other angles must first be written with Clifford+T gates. Prepared Y states are taken as given. X Z words are taken to be as good as Z Z words, which holds for this noise model. Ways between patches and factories are planned separately, and the budget is a sum of failure rates, so it is an upper limit within the model.

## Anyons

```python
import numpy as np
from sansqrit.anyons_a36 import Braids, braid_group_size, fibonacci, find_braid, ising, jones_value

fib = fibonacci()
print(fib.table(), fib.check())
b = Braids(fib, ["tau"] * 3, "tau")
hadamard = np.array([[1, 1], [1, -1]]) / 2**0.5
for length in (4, 12):
    print(find_braid(b, hadamard, length=length)["distance"])
print(braid_group_size(Braids(ising(), ["sigma"] * 4, "1")))   # 24: Clifford gates only
print(jones_value([1, 1, 1], 2), jones_value([1, 1, 1], 2, method="sum"))
```

The pentagon and hexagon equations hold to 1e-15 for Fibonacci, Ising, toric code and SU(2) up to level 5; `check()` finds changed tables. A Hadamard gate from Fibonacci braids has distance 0.084 with 3 exchanges, 0.047 with 12 and 0.021 with 15. This is ideal algebra. No material is simulated.

## Algorithms with their price

```python
from sansqrit.algorithms_a36 import fast_forward, gibbs_state, multilevel_poisson, solve_ode, solve_sdp

ring = np.eye(8) / 2 + (np.roll(np.eye(8), 1, 0) + np.roll(np.eye(8), -1, 0)) / 4
walk = fast_forward(ring, 40, np.eye(8)[0])
print(walk["uses"], walk["error"], walk["success_probability"])
h = np.diag([1.0, -1, -1, 1]) + 0.5 * np.fliplr(np.eye(4))
print(gibbs_state(h, 1.0)["error"])
print(solve_ode([[-1, 0.5], [0, -0.5]], [1, 0], [0, 1], time=1, steps=3)["final"].real)
print(multilevel_poisson(2)["condition"])
s = solve_sdp([[0, 1], [1, 0]], [([[1, 0], [0, -1]], -0.6)], rounds=300)
print(s["value"], s["limit"])                      # the exact answer, 0.8, lies between
```

| Function | Result | Price |
| --- | --- | --- |
| `fast_forward` | 160 steps of a walk, error 0.0002 | 44 uses of the walk, success chance 12% before amplification |
| `rejection_sampling` | target reached exactly up to rounding | 3 uses, classically 4.9 draws on average |
| `gibbs_state` | error 0.0001 at beta 0.5 | 6 uses, success chance 51% |
| `quantum_metropolis` | energy within the statistical error | about 150 uses of the evolution per move with 5 bits |
| `solve_ode` | error 0.006, all from the time steps | 77 uses for 3 steps |
| `multilevel_poisson` | condition 3.5 in place of 103 | 57 uses in place of 2,625; a classical solver needs 3 short cycles |
| `principal_components` | error 0.003 | 6 million copies for the full precision |
| `SingularValues`, `recommend` | within the stated limit in over 78% of the shots | classical sampling has the same kind of guarantee |
| `solve_sdp` | value and proven limit 1.5% apart after 600 rounds | many copies of thermal states |
| `kernel_estimation` | error about 1/(2 sqrt(shots)) | one circuit per pair of points |

None of these was faster than the classical answer at these sizes, and no speed-up is claimed. Loading a general table into a circuit costs more than solving the problem; the counts of uses are what carries over to large structured problems.

## Sources

[Lattice surgery](https://arxiv.org/abs/1111.4022), [honeycomb code](https://arxiv.org/abs/2107.02194), [cultivation](https://arxiv.org/abs/2409.17595), [injection](https://arxiv.org/abs/1410.7808), [gauge fixing](https://arxiv.org/abs/1304.3709), [maximum likelihood decoding](https://arxiv.org/abs/1405.4883), [anyons](https://arxiv.org/abs/quant-ph/9707021), [fast-forwarding](https://arxiv.org/abs/1804.02321), [rejection sampling](https://arxiv.org/abs/1103.2774), [Metropolis](https://arxiv.org/abs/0911.3635), [differential equations](https://arxiv.org/abs/1701.03684), [semidefinite programs](https://arxiv.org/abs/1609.05537), [principal components](https://arxiv.org/abs/1307.0401), [recommendations](https://arxiv.org/abs/1603.08675). The code was written from the methods, not copied.

## Status

28 roadmap rows are closed by this release. 265 rows of the A20 backlog remain: 124 partial, 113 not available, 28 outside the package.
