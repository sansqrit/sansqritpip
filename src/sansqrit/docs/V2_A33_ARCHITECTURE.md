# Alpha 33: beyond ideal qubits

This release adds models for machines and errors that a list of gates on qubits does not describe: light, oscillators, atoms, annealers, environments with memory, leakage and crosstalk. It also adds three ways to calculate more: circuits with few T gates, error cancellation, and tensor networks on grids.

Everything runs on your computer. No machine is contacted, and no number here is a calibration of a real device. Each module says what its model leaves out.

| Module | What it does | Checked against |
| --- | --- | --- |
| `light_a33` | modes of light, photon counting, boson sampling, fusion | two separate calculations of the same program, known formulas |
| `oscillator_codes_a33` | binomial, cat and GKP codes | conditions for correction, exact error rates |
| `atoms_a33` | neutral atoms under light, and gates by moving atoms | known energies, the simulator of Amazon Braket, full states |
| `annealing_a33` | quantum annealing, chains, chain strength | Landau-Zener formula, complete enumeration, tools of D-Wave |
| `open_a33` | environments with and without memory, control pulses | exact solutions, QuTiP |
| `leakage_a33` | extra levels, neighbours, crosstalk, systematic rotations | another solver, full states, complete enumeration |
| `magic_a33` | Clifford circuits with a few T gates or rotations | full states, Cirq |
| `cancel_a33` | error cancellation, policy for error mitigation | density matrices |
| `lattice_a33` | ground states on square grids | full states, a solved chain, each other |

## Light

A mode is not a qubit: it holds any number of photons. `GaussianState` is exact for squeezing, displacement, beam splitters, phases and loss. `fock_state` counts photons up to a cutoff and also takes gates that are not Gaussian. `cutoff_study` shows how the second approaches the first.

```python
from sansqrit.light_a33 import GaussianState, LightCircuit, cutoff_study, gaussian_boson_sampling

c = LightCircuit(2).squeeze(0, 0.6).squeeze(1, -0.6).beamsplitter(0, 1, 0.785398).loss(0, 0.9)
print(GaussianState.of(c).photons())
for row in cutoff_study(c, (4, 8, 12)):
    print(row)
print(gaussian_boson_sampling(c, shots=1000, seed=1))
```

`LightDevice.problems(circuit)` lists every gate that a chip with given limits cannot do. `oscillator_codes_a33.compare_codes()` compares an unprotected qubit with the codes for the same loss. The codes do not always win.

## Atoms

An `AtomProgram` has positions in micrometres and light that changes on straight lines. It has no gates. `problems(limits)` lists what a machine would refuse, and `to_json` keeps the program.

```python
import numpy as np
from sansqrit.atoms_a33 import AtomModel, arrangement, independent_set_program, largest_set

p = independent_set_program(arrangement("chain", 7, 5.5), duration=6.0)
print(p.problems())
m = AtomModel(p)
counts = m.sample(m.run(steps=400), 1000, seed=1)
print(max(counts, key=counts.get), largest_set(p, 6.0))
```

Three limits to know:

- The model has no loss of atoms, no decay and no errors of detection. Up to 30 atoms are accepted if a blockade distance removes enough states.
- Excited atoms repel each other beyond the blockade distance too. A chain bent around corners does *not* end in its largest independent set; a test shows it.
- `to_braket()` writes the program for the Amazon Braket SDK. Amazon's [description of the device](https://docs.aws.amazon.com/braket/latest/developerguide/braket-quera-submitting-analog-program-aquila.html) and their local simulator (1.128) use opposite signs for the phase. Sansqrit follows the description. It makes a difference only if the phase changes during the program.

Gates between atoms are separate. `compile_moves` takes one-qubit gates, CZ and CNOT, and moves atoms next to each other. It refuses other gates, analog programs, and any `MoveProfile` without `validated=True`. `check_moves` replays the positions and returns the circuit that was really run.

## Annealing

```python
from sansqrit.annealing_a33 import (Ising, Schedule, chimera, find_chains, place, quantum_anneal, read_out,
                                    classical_samples, safe_strength, smallest_gap)

p = Ising([0.2, -0.1, 0.3], {(0, 1): 1.0, (1, 2): 1.0, (0, 2): 1.0})
gap = smallest_gap(p, Schedule(1.0))["gap"]
print(quantum_anneal(p, Schedule(20 / gap**2), steps=4000)["success"])

machine = chimera(2)
chains = find_chains(p.J, p.n, machine)
placed = place(p, chains, machine, strength=1.01 * safe_strength(p))
own, qubits = placed.to_ising()
answers = read_out(placed, classical_samples(own, 100), qubits)
print(chains, placed.problems(machine), answers["broken_chains"], p.energy(answers["samples"]).min() == p.ground()[0])
```

`quantum_anneal` solves the equation of motion of a closed system for up to 14 variables: no temperature, no noise. `classical_samples` is ordinary simulated annealing and stands in for a machine. With a coupling above `safe_strength` the lowest state never has a broken chain. That value is often too large in practice, because everything must be scaled down to fit: `strength_study` shows both sides. The chain search is a heuristic. In the tests it needs less than 1.6 times the qubits of D-Wave's `minorminer`, which is better optimised.

## Environments that remember

```python
import numpy as np
from sansqrit.open_a33 import converged_hierarchy, dimer, redfield

h, baths = dimer(1.0, 0.5, (0.3, 1.0, 1.5))
times = np.linspace(0, 6, 7)
start = np.diag([1.0, 0.0])
full = converged_hierarchy(start, h, baths, times, tolerance=1e-3)
quick = redfield(start, h, baths, times)
print(np.abs(full["states"][:, 0, 0] - quick["states"][:, 0, 0]).max())
```

`redfield` is the usual approximation for weak contact. It can give matrices that are not valid states, and then it says so. `ProcessTensor` predicts the answer to any sequence of operations, memory included. `crab` finds a pulse from a few random waves without gradients.

## Leakage, neighbours and crosstalk

`Transmons.zz` gives the unwanted coupling from all levels; `zz_formula` is the textbook approximation and is off by 2% already when the coupling is a sixth of the frequency difference. `leakage_run` repeats a pulse and follows the population that leaves the qubit. Three levels are not enough for that: in one test they are wrong by more than a factor of two.

`coherent_memory`, `leaky_memory` and `crosstalk_memory` put these errors into error correction. Each reports rates with 95% intervals and the time the decoder took. Decoders that know about leaked qubits or about pairs of errors do clearly better than those that do not.

## Circuits with few T gates

`amplitudes` writes the state as a sum of states that are cheap to follow: 2 for every two T gates, whatever the number of qubits. `quasi_expectation` gives the mean of a Pauli observable from random branches, with an interval that always holds.

```python
from sansqrit.magic_a33 import amplitudes, quasi_expectation, rank_terms
from sansqrit.quantum import CircuitIR

c = CircuitIR(50).append("H", [0]).append("T", [0])
for q in range(49):
    c.append("CNOT", [q, q + 1])
print(rank_terms(c), amplitudes(c, ["0" * 50, "1" * 50]).amplitudes)
print(quasi_expectation(c, "X" * 50)["mean"])
```

Measured on one laptop core, circuits of 100 random gates (seeded, best of three; three amplitudes against one full state):

| Qubits | T gates | Terms | Sum | Memory | Full state | Memory | Growth of samples |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 12 | 64 | 22 ms | 0.1 MB | 4 ms | 0.07 MB | 4,096 |
| 16 | 12 | 64 | 27 ms | 0.2 MB | 93 ms | 1 MB | 4,096 |
| 20 | 12 | 64 | 27 ms | 0.2 MB | 1.4 s | 17 MB | 4,096 |
| 20 | 20 | 1,024 | 0.6 s | 5 MB | 1.8 s | 17 MB | 1,048,576 |
| 22 | 8 | 16 | 18 ms | 0.05 MB | 6.5 s | 67 MB | 256 |

The last column is the worst case for `quasi_expectation`. The full state is Sansqrit's own reference simulator, not the fastest one there is, and it gives all amplitudes at once. For few qubits it wins. `MagicPlanner` measures your computer and names the faster way. Its `check` reports how far off it was on circuits that it had not seen.

## Cancelling known errors

```python
from sansqrit.cancel_a33 import MitigationPolicy, cancel_errors, depolarizing
from sansqrit.quantum import CircuitIR
from sansqrit.quantum.observables import PauliSum

c = CircuitIR(2).h(0).cx(0, 1)
noise = depolarizing(c, 0.01, 0.05)
r = cancel_errors(c, PauliSum(2, {"ZZ": 1.0}), noise, samples=20000)
print(r["raw"], r["cancelled"], r["ideal"], r["variance_growth"])
policy = MitigationPolicy(max_growth=10, max_age_hours=12)
print(policy.decide(c, noise, shots=20000, target=0.02, age_hours=3)["use"])
print(policy.decide(c, noise, shots=20000, target=0.02, age_hours=30)["reason"])
```

The cancelled mean has no bias only if the noise is known exactly. Pass `true=` to see the bias that wrong noise data leave. The price is always reported as `variance_growth`.

## Grids of spins

```python
from sansqrit.lattice_a33 import Grid, Peps, exact_ground_energy, tree_ground_state

g = Grid(3, 3, zz=-1, hx=-2.5)
exact = exact_ground_energy(g)
for bond in (2, 4, 8):
    print(bond, tree_ground_state(g, bond=bond)["energy"] - exact)
p = Peps(g, start=(1, 0.9))
p.cool(bond=2, steps=((0.1, 25), (0.03, 30)))
print(p.energy(boundary=8))
```

The tree gives an upper bound of the energy. The grid of tensors (PEPS) needs fewer numbers for wide grids, but its energy is no bound, and both `bond` and `boundary` must be raised until nothing moves. Every result carries a label `approximation` with its limits. For the antiferromagnet on 3 by 4 sites a bond of 2 is not enough: the energy is 6% too high, and 4% with a bond of 3. On a large grid nothing tells you such a number.

## Status

This release closes 43 roadmap rows. 389 rows of the A20 backlog remain open: 149 partial, 212 not available and 28 outside the package.
