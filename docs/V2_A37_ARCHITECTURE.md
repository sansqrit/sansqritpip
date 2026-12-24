# Alpha 37: learning with circuits, from one call to honest numbers

This release is about trained circuits: one call that trains and tests, circuits that are grown, made smaller or searched for, attention from overlaps, derivatives through tensor trains, a circuit designer, a page for training runs, and a Keras layer.

Every study keeps rows apart that no method has seen, uses several seeds, gives classical methods as many trials, and reports losses. All circuits here are simulated. **No circuit in this release was clearly better than the best classical method**, and the tables say so.

| Module | What it does | Checked against |
| --- | --- | --- |
| `automl_a37` | one call to train and test, loading of rows, kernel errors, benchmark, four frameworks | states written by hand, NumPy, PyTorch, JAX, PennyLane |
| `quality_a37` | expressibility, entanglement, search for vanishing slopes | states and laws with a known answer |
| `design_a37` | growing, making smaller, searching | random choice, layered circuits, classical networks |
| `attention_a37` | attention from overlaps of states | two kinds of classical attention |
| `traingrad_a37` | derivatives of circuits with many qubits | full states, exact energies |
| `pages_a37` | circuit designer and page of training runs | Python's simulator, the events of the log |
| `keras_a37` | circuit as a TensorFlow function and Keras layer | the simulator, finite differences |

```mermaid
flowchart LR
  A[rows] --> B[embed]
  B --> C[circuits, kernels, classical methods]
  C --> D[equal trials on validation rows]
  D --> E[one choice]
  E --> F[score on rows kept back]
  G[designer page] --> C
  C --> H[page of the training run]
```

## One call

```python
from sansqrit.automl_a37 import AutoQML
from sansqrit.study_a28 import dataset

x, y = dataset("moons", 100, seed=2)
model = AutoQML(max_qubits=2, trials=1, steps=30, seeds=(0, 1)).fit(x, y)
print(model.summary())
print(model.predict(x[:3]), model.report["score"]["accuracy"])
```

It tries trained circuits, quantum kernels and three classical methods. If two are equally good within the spread over seeds, the simpler one wins, so the answer is often a classical method. The score comes from rows that were set aside first; `report` holds every trial.

`benchmark` compares each quantum method with the best classical one. Three data sets with 160 rows, 3 trials and 3 seeds each: 0 wins, 0 losses, 6 times no clear difference. Fewer than three seeds are refused.

## Loading rows

```python
from sansqrit.automl_a37 import embed

print(embed([[3.0, 0, 4]], "amplitude").lost)                    # 5: the state does not know the length of the row
print(embed([[0.2, 0.9]], "basis", bits=3).lost)                 # what rounding took away
print(embed([[0.2, 0.9]], "reupload", layers=2).report)
```

Which way is best depends on the data. Area under the curve on held-out rows, 3 seeds:

| Data | angles | angles, repeated | bits | amplitudes | RBF kernel |
| --- | ---: | ---: | ---: | ---: | ---: |
| two moons | 0.93 | 1.00 | 0.87 | 0.39 | 1.00 |
| two rings | 1.00 | 1.00 | 0.53 | 0.51 | 1.00 |

Amplitudes forget the length of a row, and these data need it. `encoding_study` also lets validation rows choose the way.

## Kernels that are measured

A device measures a kernel with noise. The matrix then has negative eigenvalues, and a small ridge makes predictions useless although every entry is nearly right. Two moons, 84 rows for training, mean over three seeds:

| Kernel | ridge 0.01: test error | ridge 1: test error | largest error of an entry |
| --- | ---: | ---: | ---: |
| exact | 0.18 | 0.23 | 0 |
| 1,000 shots | 6.8 | 0.23 | 0.055 |
| 1,000 shots, repaired | 0.37 | 0.23 | 0.058 |
| 10,000 shots | 2.5 | 0.23 | 0.016 |
| 10 landmarks, exact entries | 0.18 | 0.23 | 0.011 |

So use a large ridge or `RepairedKernel`; more shots alone do not help much. `kernel_errors` gives this table for your data.

## Quality before training

```python
from sansqrit.learn_a24 import reuploading
from sansqrit.quality_a37 import diagnose, entangling, expressibility

model = reuploading(2, qubits=2, layers=2)
e = expressibility(model, pairs=500)
print(e["divergence"], e["floor"], entangling(model, draws=100)["mean"])
print(diagnose(lambda n: reuploading(2, qubits=n, layers=1), (2, 3, 4), draws=60)["verdict"])
```

A finite sample never gives 0, so compare `divergence` with `floor`. Does it predict learning? Seven circuits on two rings, 3 seeds: the rank correlation with the test error is 0.25 for expressibility, -0.89 for entanglement and -0.96 for the plain number of weights. Seven circuits prove little, but expressibility alone is no reason to choose a circuit.

`diagnose` measures how slopes shrink with the number of qubits and says `plateau`, `trainable`, `unclear` or `no slope at all`, with the interval of the exponent.

## Circuits built for a task

```python
from sansqrit.design_a37 import grow, prune, rebuild, search_circuits
from sansqrit.study_a28 import dataset

x, y = dataset("moons", 60, seed=1)
grown = grow(x, 2 * y - 1, qubits=2, max_gates=4, steps=10, candidates=60)
small = prune(grown["model"], grown["weights"], x, 2 * y - 1, allowed=0.02, steps=5)
print(small["gates"], small["error"], grown["circuits"])
found = search_circuits(x, 2 * y - 1, qubits=2, trials=6, steps=10)
model, weights = rebuild(found["best"], features=2, qubits=2)     # refuses a changed record
```

Mean squared error on held-out rows, 3 seeds, targets -1 and 1:

| | two moons | two rings |
| --- | ---: | ---: |
| grown circuit | 0.147 | 0.227 |
| layered circuit, as many circuit runs | 0.201 | 0.372 |
| random growth | 0.818 | 0.597 |
| RBF kernel, classical | **0.013** | **0.133** |

Making a trained circuit smaller took it from 17 to 13 gates with the error going from 0.035 to 0.040; removing as many random gates gave 0.226. A search over 24 circuits with evolution reached 0.201, random circuits 0.227, a search over classical networks with the same budget 0.097. Every trial is recorded with its parent, change, seed and weights.

## Attention from overlaps

`attention_net` compares tokens by the overlap of their states. On a lookup task (find the token with the same key) with about the same number of trained numbers:

| Block | accuracy |
| --- | ---: |
| overlaps of states, exact | 97.3% |
| overlaps of states, 1,000 shots, 7 circuits per row | 98.0% |
| classical attention | 98.7% |
| Gaussian attention, classical | 94.7% |
| network without attention | 72% |

The difference to classical attention is not clear. With two keys only, the network without attention solves the task as well.

## Derivatives through tensor trains

```python
from sansqrit.traingrad_a37 import ising_energy, ising_model, minimise_energy, train_gradient
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(20)
for q in range(20):
    c.append("Ry", [q], ["a"])
for q in range(19):
    c.append("RZZ", [q, q + 1], ["b"])
r = train_gradient(c, ising_model(20, 1.0), [0.4, 0.1])
print(r.value, r.gradient, r.gradient_error, r.report["bytes"])
print(minimise_energy(c, ising_model(20, 1.0), [0.4, 0.1], steps=5)["energies"][-1], ising_energy(20, 1.0))
```

Every derivative has a proven limit of its error. `keep=True` stores all states: more memory, a smaller error. Three layers, 40 steps, against the exact energy and the best state without entanglement:

| Qubits | trained | exact | without entanglement |
| ---: | ---: | ---: | ---: |
| 6 | -7.172 | -7.296 | -6.80 |
| 10 | -12.119 | -12.381 | -11.778 |
| 14 | -17.068 | -17.471 | -16.769 |
| 30 | -36.866 | -37.838 | -36.759 |

With 6 to 10 qubits a full state is 7 to 12 times faster (0.012 and 0.023 s against 0.079 and 0.29 s). With 30 qubits one gradient took 1.15 s and 251 kB, where a full state needs 17 GB. Circuits with much entanglement do not fit; the limit grows, or `exact=True` raises an error.

## The designer

```python
from pathlib import Path
from sansqrit.learn_a24 import reuploading
from sansqrit.pages_a37 import design_model, designer_page, model_circuit, read_design

Path("designer.html").write_text(designer_page(model_circuit(reuploading(2, layers=1))), encoding="utf-8")
```

Open the file in a browser. Place gates, write angles such as `w0`, `pi/4` or `2*w0 + x1`, and move the values; the result changes at once. The page works without a network. It saves `design.json`:

```text
design = read_design(open("design.json", encoding="utf-8").read())
model, weights = design_model(design)      # names such as x0 are features, all others weights
```

`read_design` calculates the result again and refuses a file whose numbers do not fit its circuit. The page has up to 10 qubits; `design_model` needs angles of the form weight + weight * feature + number.

## The page of a training run

```python
from pathlib import Path
import numpy as np
from sansqrit.learn_a24 import reuploading
from sansqrit.metrics_a30 import MetricLog
from sansqrit.pages_a37 import train_logged, training_page

log = MetricLog("runs.db")
x = np.linspace(-1, 1, 20)[:, None]
train_logged(reuploading(1, qubits=1, layers=1), x, np.cos(2 * x[:, 0]), log, "team", "job-1", steps=20)
Path("run.html").write_text(training_page(log, "team", ["job-1"]), encoding="utf-8")
log.close()
```

The page draws the recorded events and nothing else. A failed run shows its reason, a run that vanished says that no end was recorded, and readings that were repeated after a restart or left out are counted. Put your own training in `with watched(log, tenant, job) as writer:` to get the same. The reason is the text of the error, so do not put secrets in error messages.

## Frameworks

```text
import keras                                   # pip install sansqrit[tensorflow]
from sansqrit.keras_a37 import CircuitLayer
net = keras.Sequential([keras.Input((2,)), CircuitLayer(reuploading(2, qubits=2)), keras.layers.Dense(1)])
```

The layer uses TensorFlow's own operations: `tf.function`, second derivatives and saving as `.keras` work. TensorFlow has no package for Python 3.14 yet; it was tested with TensorFlow 2.22, Keras 3.16 and Python 3.12, on the processor only.

`same_in_all_frameworks` trains one circuit in NumPy, PyTorch, JAX and PennyLane from the same start. The weights agree to 5e-16 after five steps.

## Limits

- Simulation without noise unless shots are named. No quantum computer was used, no graphics card was tested.
- The data sets are small and made up. Results on them say nothing about other data.
- `AutoQML` takes up to 10 features and 2,000 rows.
- The designer does not draw measurements, matrices or conditions.

29 rows of the backlog are closed here. 236 remain: 121 partial, 87 missing and 28 that need people or companies outside this package.

Sources: [expressibility and entangling capability](https://arxiv.org/abs/1905.10876), [global entanglement](https://arxiv.org/abs/quant-ph/0108104), [barren plateaus](https://arxiv.org/abs/1803.11173), [adaptive growth of circuits](https://arxiv.org/abs/1812.11173), [data re-uploading](https://arxiv.org/abs/1907.02085), [quantum natural gradient](https://arxiv.org/abs/1909.02108), [embeddings](https://arxiv.org/abs/2001.03622), [quantum kernels](https://arxiv.org/abs/1804.11326).
