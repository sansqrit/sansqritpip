# Alpha 28: gradients and quantum machine learning

This release closes 67 roadmap rows (10 partial, 57 not available before). 508 rows of the A20 backlog remain open: 181 partial, 299 not available and 28 outside the package.

Everything runs on this computer as a simulation. The [measured results](LEARNING_RESULTS.md) list every comparison, also those that a classical method wins. Nothing here is evidence of a quantum advantage.

| module | what it does |
|---|---|
| `autodiff_a28` | reverse derivatives through arrays and circuits, shift rule |
| `study_a28` | small models, classical methods, fair comparison on held-out rows |
| `kernels_a28` | quantum kernels: trained, projected, repaired, with landmarks, kept in blocks |
| `train_a28` | shots, noise, starting points, ensembles, transfer, unlabelled rows, generators, decisions |
| `learned_a28` | learned choice of simulator, contraction order and cache; shorter circuits; parameter sweeps |
| `families_a28` | images, series, graphs, tensor networks; exchange with Qiskit and PennyLane |
| `torch_a28`, `jax_a28`, `sklearn_a28` | the same circuits inside PyTorch, JAX and scikit-learn |
| `modelops_a28` | task contract, data quality, experiments, releases, drift, privacy |

## Train and compare

`compare` gives every family the same number of trials, chooses on validation rows and tests once per split.

```python
from sansqrit.learn_a24 import reuploading
from sansqrit.study_a28 import circuit_net, compare, dataset, logistic

x, y = dataset("moons", 60)
net = circuit_net(reuploading(2, layers=1))
r = compare({"circuit": [("rate 0.1", net.fit(task="classification", steps=30, rate=0.1))], "logistic": [("0.01", logistic(0.01))]}, x, y, seeds=(0, 1))
print(r["verdict"], round(r["table"]["circuit"]["auc"], 2), round(r["table"]["logistic"]["auc"], 2))
```

## Derivatives

`quantum` is a function like any other: it can stand between classical layers. `check_gradient` compares with differences.

```python
import numpy as np
from sansqrit.autodiff_a28 import check_gradient, quantum, tanh
from sansqrit.learn_a24 import reuploading

m = reuploading(2, layers=1)
rows = np.random.default_rng(0).normal(size=(5, 2))
f = lambda a, w: (quantum(m, tanh(rows @ a), w) ** 2).sum()
print(check_gradient(f, np.eye(2), np.ones(m.n_weights)) < 1e-6)
```

A circuit with shared parameters is prepared once and evaluated for many settings together:

```python
from sansqrit.learned_a28 import ParameterSweep
from sansqrit.quantum import CircuitIR, Parameter

a, b = Parameter("a"), Parameter("b")
c = CircuitIR(2)
c.ry(a, 0).cx(0, 1).rz(2 * a + b, 1).ry(b, 1)
sweep = ParameterSweep(c, readout=(1,))
values, slopes = sweep.gradients([[0.1, 0.2], [0.3, 0.4]])
print(values.shape, slopes.shape, sweep.evaluations())
```

## PyTorch, JAX and scikit-learn

These packages are optional. Without them the import raises an error that names the command to install them.

- `torch_a28.QuantumLayer(model)` is a layer with exact first derivatives. It calculates on the CPU. Tensors on a GPU and second derivatives are refused, because otherwise work would move or derivatives would be lost without notice. The GPU part of row QML-046 is open.
- `jax_a28.jax_model(model)` is written in JAX and supports every transformation. `jax_callback` uses Sansqrit's simulator with a custom rule; `transformations` reports what each of the two supports.
- `sklearn_a28.QuantumClassifier` and `QuantumRegressor` pass scikit-learn's estimator checks.
- `families_a28.to_qiskit`, `from_qiskit`, `to_pennylane` and `from_pennylane` exchange trainable circuits. Unsupported parts are listed together in one error.

## Learned choices stay inside fixed limits

`SimulatorChooser` predicts times only. Memory and the kind of circuit are checked by formulas first, so a wrong prediction can cost time but not memory.

```python
from sansqrit.learned_a28 import OrderLearner, greedy_order, random_network

learner = OrderLearner()
learner.learn([random_network(6, seed=k) for k in range(8)], steps=60)
net = random_network(9, seed=100)
cost = lambda order: net.cost(order)["multiplications"]
print(cost(learner.order(net)) <= cost(greedy_order(net)), cost(learner.order(net)) >= net.best()[1])
```

## From data to release

```python
from sansqrit.learn_a24 import reuploading
from sansqrit.modelops_a28 import Predictor
from sansqrit.study_a28 import dataset

x, y = dataset("moons", 40)
p = Predictor.train(reuploading(2, layers=1), x, y, steps=20)
again = Predictor.from_json(p.to_json())
print(abs(again.predict(x) - p.predict(x)).max() < 1e-12)
```

`MLTask` refuses columns that give the answer away. `PilotGate` takes its conditions in writing before the measurement. `ModelRegistry` runs a new version in the shadow of the active one, lets a second person release it and goes back to the earlier version exactly. It covers models, not versions of solvers, so row GL-090 is open.

## Limits

- Trainable circuits have up to 10 qubits, 5 with noise.
- Most data sets are made by formula. The real ones are 160 rows of scikit-learn's tumour and diabetes data with 4 features.
- Kernels calculated exactly here can be faster without kept blocks; blocks pay off when entries are measured.
- Error rates in the noise study are invented. No device was calibrated or used.
- TensorFlow (row QML-049) has no package for Python 3.14 and was not tried.
