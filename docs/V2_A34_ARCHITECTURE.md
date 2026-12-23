# Alpha 34: networks, protocols and measuring noise

This release has two halves. The first simulates machines that share entangled pairs: repeaters, routes, circuits split over machines, key distribution, and computing on a server that must not learn anything. The second learns from counts: states, operations, noise, and calibrations of devices.

Everything runs on your computer. No network, no key-distribution hardware and no quantum computer was used. Nothing here certifies the security of a network.

| Module | What it does | Checked against |
| --- | --- | --- |
| `links_a34` | pairs, purification, memories, repeaters, routes, requests | density matrices, exact mean times, all paths |
| `remote_a34` | one circuit on several machines, times, a code across a cut | full states, complete enumeration |
| `qkd_a34` | E91, decoy pulses, untrusted relay, shared secrets, a complete BB84 | textbook formulas, attacks that must be noticed |
| `blind_a34` | computing by measurements, hidden and checked computing, sealed states | full states, exact counting |
| `tomography_a34` | states, operations and gate sets from counts | the true state or operation |
| `noise_lab_a34` | experiments for T1, T2, reading errors and gate errors, with saved inputs | models with known noise |
| `calibration_a34` | reads, stores, compares and refuses calibrations, tests a device model | over 40 calibrations of real IBM machines, the schema of Amazon Braket |
| `resources_a34` | contextuality, discord, capacities of a channel | known values, independent bounds |
| `mlkem_a34` | the key exchange ML-KEM (FIPS 203) | all 225 test cases of NIST |

## Networks

A pair is described by the chances of its Pauli errors. You state how often a link succeeds, how long an attempt takes and how long a memory keeps a qubit. Every result says what it assumed.

```python
from sansqrit.links_a34 import Link, LinkMap, Memory, best_route, purify, repeater, repeater_study, werner

better, chance = purify(werner(0.8), werner(0.8))
print(better[0], chance)
r = repeater([Link(0.1, pair=tuple(werner(0.97)))] * 4, memory=Memory(t1=2000, t2=1000), trials=500)
print(r["mean_time"], r["fidelity"], r["link_pairs"], r["assumptions"])
net = LinkMap({("a", "b"): Link(0.5), ("b", "c"): Link(0.5), ("a", "c"): Link(0.1)})
print(best_route(net, "a", "c")["path"])
for row in repeater_study([100, 600], [1, 16], efficiency=0.5, memory=Memory(t1=10, t2=1), swap_error=0.005, trials=200):
    print(row["kilometres"], row["links"], row["key_per_second"], row["gain"])
```

`repeater_study` compares repeaters with the best that any method can do without one, which is a harder test than a comparison with a real system. With the numbers above and 1,000 trials:

| Distance | Links | Secret bits per second | Best without a repeater | Ratio |
| ---: | ---: | ---: | ---: | ---: |
| 100 km | 16 | 303 | 14,500,000 | 0.00002 |
| 300 km | 16 | 66 | 1,440 | 0.05 |
| 600 km | 4 | 0 | 0.0014 | 0 |
| 600 km | 16 | 9.4 | 0.0014 | 6,500 |
| 1,000 km | 16 | 0 | 1.4e-11 | 0 |

So repeaters lose on short distances, win at 600 km if there are enough of them, and fail again at 1,000 km because the pairs wait too long in the memories.

## One circuit on several machines

```python
from sansqrit.links_a34 import Link
from sansqrit.quantum import CircuitIR
from sansqrit.remote_a34 import compare_split, distribute, place, schedule

c = CircuitIR(4).h(0).cx(0, 1).cx(0, 2).cx(0, 3).cz(1, 2)
where = place(c, [2, 2])
split = distribute(c, where["where"])
print(where, len(split.loans), compare_split(c, split))
print(schedule(split, Link(0.2))["time"])
```

`distribute` needs the fewest pairs possible for a placement and this way of sharing. Tests prove it by trying everything on small cases. `seam_study` puts one error-correcting code on two machines. In that model a pair fidelity of 0.8 is too low: a larger code no longer gives fewer errors.

## Keys and secrets

```python
from sansqrit.links_a34 import werner
from sansqrit.qkd_a34 import bb84_session, decoy_bb84, e91, fibre, intercepted

print(e91(werner(0.98), 20000)["chsh"])
print(e91(intercepted(werner(1.0), 1.0), 20000)["chsh"])
print(decoy_bb84(fibre(0.01))["secret_rate"])
print(bb84_session(20000, werner(0.98))["secret_bits"])
```

An attacker who measures every pair pushes the CHSH value below 2, and the test fails. These are models. Real devices leak in ways that no model here contains, and the random numbers come from a seed. **Do not protect real data with them.**

`mlkem_a34` is the classical alternative: a key exchange that needs no quantum channel. It follows the standard and passes all official test cases, but its running time depends on secrets. Use a reviewed library for real data.

```python
from sansqrit.mlkem_a34 import decapsulate, encapsulate, exchange, keygen

keys = keygen()
shared, message = encapsulate(keys.public)
print(decapsulate(keys.secret, message) == shared, exchange(0.01, 1e6))
```

## Computing without being watched

```python
from sansqrit.blind_a34 import Server, checked_run, to_pattern
from sansqrit.quantum import CircuitIR

pattern = to_pattern(CircuitIR(2).x(0).cx(0, 1))
print(checked_run(pattern, Server(), computations=5, tests=5))
```

The server sees random directions and random results. It learns the shape of the graph, and nothing else. Tests with known results show whether it follows the instructions; `cheating_chance` gives the exact chance that a wrong answer passes.

## Learning from counts

```python
from sansqrit.links_a34 import density, werner
from sansqrit.quantum.information import amplitude_damping
from sansqrit.resources_a34 import classical_capacity, discord, quantum_capacity
from sansqrit.tomography_a34 import direct_fidelity, process_tomography, with_bootstrap

r = process_tomography(amplitude_damping(0.1), shots=20000, repeats=20)
print({k: v for k, v in r.items() if k != "choi"})
r = with_bootstrap(lambda s: discord(s)["discord"], density(werner(0.9)), 20000, repeats=20)
print(r["value"], r["interval"], r["exact"])
print(classical_capacity(amplitude_damping(0.1))["value"], quantum_capacity(amplitude_damping(0.1)))
```

`shots` always counts single measurements, so you can compare methods at equal cost. `quantum_capacity` says whether its value is exact or only a lower limit.

## Measuring noise

A `NoiseLab` is a folder. It keeps the circuits and the counts of every measurement and computes results from them, so anyone can check them later. A file that was changed is refused.

```python
import tempfile
import numpy as np
from sansqrit.device_a24 import DeviceRecord, emulate_device
from sansqrit.device_profile import DeviceProfile
from sansqrit.noise_lab_a34 import NoiseLab, decay_experiment

model = DeviceProfile("model", 1, ("I", "X", "SX", "Rz"), (), {"I": 1e-6, "X": 4e-8, "SX": 4e-8, "Rz": 1e-9}, (90e-6,), (60e-6,))
record = DeviceRecord("example", "1", model, ((0.02, 0.05),))
rng = np.random.default_rng(1)

def run(circuits, shots):
    out = []
    for c in circuits:
        p = emulate_device(c, record, compile=False)["probabilities"]
        out.append(dict(zip(p, rng.multinomial(shots, np.array(list(p.values())) / sum(p.values())).tolist())))
    return out

lab = NoiseLab(tempfile.mkdtemp())
print(lab.measure("t1", decay_experiment("t1", range(0, 240, 30), gate_time=1e-6), run, shots=2000)["t1"])
```

A 95% range is right only if the model fits. `misfit` is near 1 then. Far above 1 it says that the range means nothing, for example because two processes with different times act at once.

## Calibrations

`from_ibm` reads the properties of IBM Quantum, `from_braket` the standardized properties of Amazon Braket, `from_rows` any table. Each returns the values and a list of warnings: missing values, broken gates, qubits whose result says nothing. Nothing is filled in silently.

```python
import tempfile
from datetime import datetime, timezone
from sansqrit.calibration_a34 import CalibrationBook, from_rows, negotiate_native
from sansqrit.quantum import CircuitIR

now = datetime.now(timezone.utc).isoformat()
rows = [{"quantity": n, "qubits": q, "value": v, "unit": u, "at": now} for q in ("0", "1") for n, v, u in (
    ("t1", 120, "us"), ("t2", 90, "us"), ("reads_1_for_0", 0.01, ""), ("reads_0_for_1", 0.02, ""),
    ("gate_error:U3", 0.0003, ""), ("gate_time:U3", 40, "ns"))]
rows += [{"quantity": n, "qubits": "0-1", "value": v, "unit": u, "at": now} for n, v, u in (("gate_error:CZ", 0.004, ""), ("gate_time:CZ", 60, "ns"))]
cal, warnings = from_rows(rows, "my device")
bell = CircuitIR(2).h(0).cx(0, 1)
answer = negotiate_native(bell, {"mine": (cal, [0, 1])}, limits={"": 86400})["mine"]
print(answer["answer"], answer["changes"], answer["estimated_error"])
book = CalibrationBook(tempfile.mkdtemp())
run = book.run(bell, book.add(cal), [0, 1], shots=1000, seed=1)
print(book.replay(run)["same"])
```

Four things to know:

- `limits` are seconds. An expired value stops the negotiation. `drift_a32.recalibrate_after` helps to choose a limit.
- `book.change` separates drift from counting errors, but only if the calibration gives standard errors. The files of IBM do not, and then it says so.
- `to_record` makes one model from many values: one error per kind of gate, the mean over the chosen qubits. The list it returns names every such step.
- `twin_report` compares a model with measured counts of circuits that were not used to build it. If it finds no difference, these shots do not show one. That does not make the model equal to the device.

## Status

This release closes 40 roadmap rows. 349 rows of the A20 backlog remain open: 149 partial, 172 not available and 28 outside the package.
