"""Exchange of trainable circuits with Qiskit and PennyLane, and matched studies for images, series, graphs and tensor networks.

Each study gives a circuit and its classical counterparts the same rows, the same number of trials and one test.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Callable, Sequence

import numpy as np

from . import study_a28 as st
from .errors import FeatureNotAvailableError, ValidationError
from .generative_a24 import _echo_state, reservoir_features
from .learn_a24 import _GATES, Model, Turn, convolutional, graph_network, recurrent
from .train_a28 import gradient_spread, stack

_QISKIT = {"rx": "Rx", "ry": "Ry", "rz": "Rz", "rxx": "RXX", "ryy": "RYY", "rzz": "RZZ", "crx": "CRx", "cry": "CRy", "crz": "CRz", "cz": "CZ", "cx": "CNOT"}
_PENNYLANE = {"RX": "Rx", "RY": "Ry", "RZ": "Rz", "IsingXX": "RXX", "IsingYY": "RYY", "IsingZZ": "RZZ", "CRX": "CRx", "CRY": "CRy", "CRZ": "CRz", "CZ": "CZ", "CNOT": "CNOT"}


# ------------------------------------------------------------------ Qiskit
def to_qiskit(model: Model) -> dict[str, Any]:
    """A Qiskit circuit with named parameters and the measured operator. ``values(weights, row)`` gives the numbers in the circuit's own order."""
    try:
        from qiskit.circuit import ParameterVector, QuantumCircuit
        from qiskit.quantum_info import SparsePauliOp
    except ImportError as exc:
        raise FeatureNotAvailableError("needs Qiskit. Install with: pip install sansqrit[qiskit]") from exc
    w, x = ParameterVector("w", model.n_weights), ParameterVector("x", model.n_features)
    c, names = QuantumCircuit(model.n_qubits), {v: k for k, v in _QISKIT.items()}
    for t in model.turns:
        if t.gate not in _GATES:
            getattr(c, names[t.gate])(*t.qubits)
            continue
        a = t.offset + (w[t.bias] if t.bias is not None else 0)
        if t.feature is not None:
            a = a + (x[t.feature] if t.scale is None else w[t.scale] * x[t.feature])
        getattr(c, names[t.gate])(a, *t.qubits)
    z = SparsePauliOp.from_sparse_list([("Z", [q], 1 / len(model.readout)) for q in model.readout], model.n_qubits)

    def values(weights, row):
        known = {**dict(zip(w, map(float, weights))), **dict(zip(x, map(float, row)))}
        return [known[p] for p in c.parameters]
    return {"circuit": c, "weights": w, "features": x, "observable": z, "values": values}


def _angle_form(value, weights, features):
    """Offset, bias, scale and feature of an angle ``offset + w[i] + w[j] * x[k]``, or None if it has another form."""
    free = getattr(value, "parameters", set())
    if not free:
        return float(value), None, None, None
    ws, xs = [p for p in free if p in weights], [p for p in free if p in features]
    if len(ws) + len(xs) != len(free) or len(xs) > 1 or len(ws) > 2:
        return None
    at = lambda known: float(value.bind({p: known.get(p, 0.0) for p in free}))
    offset = at({})
    bias = [p for p in ws if abs(at({p: 1.0}) - offset - 1) < 1e-12]
    scale = [p for p in ws if xs and p not in bias and abs(at({p: 1.0, xs[0]: 1.0}) - offset - 1) < 1e-12]
    if len(bias) > 1 or len(bias) + len(scale) != len(ws) or xs and not scale and abs(at({xs[0]: 1.0}) - offset - 1) > 1e-12:
        return None
    rng = np.random.default_rng(0)
    for _ in range(3):  # the form was read off at 0 and 1; it must also hold elsewhere
        known = {p: float(rng.normal()) for p in free}
        want = offset + sum(known[p] for p in bias) + (known[xs[0]] * (known[scale[0]] if scale else 1.0) if xs else 0.0)
        if abs(at(known) - want) > 1e-9:
            return None
    pick = lambda found, table: table[found[0]] if found else None
    return offset, pick(bias, weights), pick(scale, weights), pick(xs, features)


def from_qiskit(circuit, weights: Sequence, features: Sequence, readout: Sequence[int]) -> Model:
    """A model from a Qiskit circuit. Everything that has no exact counterpart is listed in one error; nothing is dropped or approximated."""
    ws, xs = {p: k for k, p in enumerate(weights)}, {p: k for k, p in enumerate(features)}
    turns, problems = [], []
    for k, item in enumerate(circuit.data):
        name, q = item.operation.name, tuple(circuit.find_bit(b).index for b in item.qubits)
        if name == "barrier":
            continue
        if name not in _QISKIT or item.clbits or getattr(item.operation, "ctrl_state", None) not in (None, 1):
            problems.append(f"operation {k}: {name} on {q} is not supported")
        elif _QISKIT[name] not in _GATES:
            turns.append(Turn(_QISKIT[name], q))
        else:
            form = _angle_form(item.operation.params[0], ws, xs)
            if form is None:
                problems.append(f"operation {k}: the angle {item.operation.params[0]} of {name} is not offset + weight + weight * feature")
            else:
                offset, bias, scale, feature = form
                turns.append(Turn(_QISKIT[name], q, bias, scale, feature, offset))
    if problems:
        raise ValidationError(f"{len(problems)} unsupported parts: " + "; ".join(problems))
    return Model(circuit.name or "from Qiskit", circuit.num_qubits, len(ws), len(xs), tuple(turns), tuple(readout))


# ------------------------------------------------------------------ PennyLane
def to_pennylane(model: Model, *, device: str = "default.qubit", diff_method: str = "best") -> Callable:
    """A PennyLane QNode f(weights, row) with the mean <Z> of the readout qubits."""
    try:
        import pennylane as qml
    except ImportError as exc:
        raise FeatureNotAvailableError("needs PennyLane. Install with: pip install sansqrit[pennylane]") from exc
    names = {v: k for k, v in _PENNYLANE.items()}

    @qml.qnode(qml.device(device, wires=model.n_qubits), diff_method=diff_method)
    def f(weights, row):
        for t in model.turns:
            gate = getattr(qml, names[t.gate])
            if t.gate not in _GATES:
                gate(wires=list(t.qubits))
                continue
            a = t.offset + (weights[t.bias] if t.bias is not None else 0.0)
            if t.feature is not None:
                a = a + (1.0 if t.scale is None else weights[t.scale]) * row[t.feature]
            gate(a, wires=list(t.qubits))
        return qml.expval(qml.dot([1 / len(model.readout)] * len(model.readout), [qml.Z(q) for q in model.readout]))
    return f


def from_pennylane(script) -> tuple[Model, np.ndarray]:
    """A model and its weights from a PennyLane tape: each angle becomes one weight. Measurements must be <Z> or a mean of <Z>.

    A tape holds numbers, not names, so weights that were shared are separate here. Unsupported parts are listed in one error.
    """
    wires = {w: k for k, w in enumerate(script.wires)}
    turns, values, problems = [], [], []
    for k, op in enumerate(script.operations):
        q = tuple(wires[w] for w in op.wires)
        if op.name not in _PENNYLANE:
            problems.append(f"operation {k}: {op.name} on {q} is not supported")
        elif _PENNYLANE[op.name] not in _GATES:
            turns.append(Turn(_PENNYLANE[op.name], q))
        elif np.ndim(op.parameters[0]):
            problems.append(f"operation {k}: {op.name} has a list of angles")
        else:
            turns.append(Turn(_PENNYLANE[op.name], q, len(values)))
            values.append(float(op.parameters[0]))
    readout = []
    for m in script.measurements:
        terms = getattr(getattr(m, "obs", None), "pauli_rep", None)
        found = [(float(np.real(c)), list(word.items())) for word, c in terms.items()] if terms is not None else []
        if type(m).__name__ != "ExpectationMP" or not found or len(script.measurements) != 1 or any(len(word) != 1 or word[0][1] != "Z" for _, word in found) or any(abs(c - 1 / len(found)) > 1e-12 for c, _ in found):
            problems.append(f"measurement {m} is not the mean of <Z> over some qubits")
        else:
            readout = [wires[word[0][0]] for _, word in found]
    if problems or not readout:
        raise ValidationError(f"{len(problems)} unsupported parts: " + "; ".join(problems or ["there is no measurement"]))
    return Model("from PennyLane", len(wires), len(values), 0, tuple(turns), tuple(readout)), np.array(values)


# ------------------------------------------------------------------ methods for the studies
def reservoir(qubits: int = 4, *, ridge: float = 1e-4) -> st.Fit:
    """A fixed quantum system reads each row as a series; only a linear readout is trained. Rows never share a state."""
    return _readout(lambda u, seed: reservoir_features(u, qubits=qubits, seed=seed)[-1], ridge)


def echo_state(size: int = 10, *, ridge: float = 1e-4) -> st.Fit:
    """The classical counterpart with the same number of readouts."""
    return _readout(lambda u, seed: _echo_state(u, size, seed)[-1], ridge)


def _readout(features, ridge):
    def run(x, y, seed):
        low, high = x.min(), x.max()
        inside = lambda z: np.clip((z - low) / (high - low if high > low else 1.0), 0, 1)  # the range comes from the training rows
        table = lambda z: np.array([features(row, seed) for row in inside(z)])
        g = st.linear(ridge)(table(x), y, seed)
        return lambda z: g(table(z))
    return run


def weisfeiler_lehman(nodes: int, *, rounds: int = 2) -> Callable:
    """Graph kernel: counts of the neighbourhood patterns two graphs share, scaled to 1 for equal graphs. Edges are entries above 0.5."""
    _, where = st._edges(nodes)
    off = ~np.eye(nodes, dtype=bool)

    def patterns(row):
        a = (row[nodes:][where] > 0.5) & off
        names, count = ["o"] * nodes, Counter()
        for _ in range(rounds + 1):
            count.update(names)
            names = [f"({names[k]}{''.join(sorted(names[j] for j in np.flatnonzero(a[k])))})" for k in range(nodes)]
        return count

    def kernel(x, y):
        p, q = ([patterns(r) for r in np.asarray(v)] for v in (x, y))
        dot = lambda a, b: float(sum(n * b[k] for k, n in a.items()))
        size = lambda c: math.sqrt(dot(c, c))
        return np.array([[dot(a, b) / (size(a) * size(b)) for b in q] for a in p])
    return kernel


# ------------------------------------------------------------------ studies
def _rates(net, task, steps, rates=(0.03, 0.1)):
    return [(f"{net.name}, rate {r}", net.fit(task=task, steps=steps, rate=r)) for r in rates]


def image_study(x, y, *, steps: int = 60, seeds: Sequence[int] = (0, 1, 2), draws: int = 60) -> dict[str, Any]:
    """Quantum convolutional network next to a classical one on the same rows, and how its derivatives shrink with size."""
    n = np.shape(x)[1]
    q, c = st.circuit_net(convolutional(n)), st.conv_net(n)
    out = st.compare({"quantum convolutional network": _rates(q, "classification", steps), "convolutional network": _rates(c, "classification", steps), "logistic regression": [("decay 0.01", st.logistic(0.01)), ("decay 0.1", st.logistic(0.1))]}, x, y, seeds=seeds)
    sizes = (2, 4, 8)
    out["parameters"] = {"quantum convolutional network": q.size, "convolutional network": c.size}
    out["trainability"] = {"convolutional": gradient_spread(convolutional, sizes, draws=draws), "layers on all qubits, as deep as wide": gradient_spread(lambda k: stack(k, k), sizes, draws=draws)}
    return out


def sequence_study(x, y, *, steps: int = 60, seeds: Sequence[int] = (0, 1, 2)) -> dict[str, Any]:
    """Forecasts: each row holds the last values and ``y`` the next one. Training is always earlier than validation, and validation earlier than the test."""
    n = np.shape(x)[1]
    q, c = st.circuit_net(recurrent(n)), st.recurrent_net(n)
    families = {"quantum recurrent network": _rates(q, "regression", steps), "quantum reservoir": [(f"{k} qubits", reservoir(k)) for k in (3, 4)], "recurrent network": _rates(c, "regression", steps),
                "echo-state network": [(f"{k} units", echo_state(k)) for k in (6, 10)], "linear": [(f"ridge {r}", st.linear(r)) for r in (1e-3, 1e-1)]}
    out = st.compare(families, x, y, task="regression", time_order=True, seeds=seeds)
    out["parameters"] = {"quantum recurrent network": q.size, "recurrent network": c.size}
    out["last_value_rmse"] = float(np.sqrt(np.mean((np.asarray(x)[:, -1] - np.asarray(y)) ** 2)))
    return out


def graph_study(x, y, nodes: int, *, steps: int = 60, seeds: Sequence[int] = (0, 1, 2)) -> dict[str, Any]:
    """Graph classification against message passing and the Weisfeiler-Lehman kernel on the same splits. Edges are not rescaled."""
    q, c = st.circuit_net(graph_network(nodes)), st.graph_net(nodes)
    out = st.compare({"quantum graph network": _rates(q, "classification", steps), "graph neural network": _rates(c, "classification", steps), "Weisfeiler-Lehman kernel": [(f"{r} rounds", st.kernel_ridge(weisfeiler_lehman(nodes, rounds=r), 1e-2)) for r in (1, 2)]}, x, y, seeds=seeds, scale=False)
    out["parameters"] = {"quantum graph network": q.size, "graph neural network": c.size}
    return out


def tensor_study(x, y, *, task: str = "classification", bonds: Sequence[int] = (2, 4), steps: int = 60, seeds: Sequence[int] = (0, 1, 2)) -> dict[str, Any]:
    """Tensor network (a classical calculation) next to a network with about as many parameters and two standard methods."""
    n = np.shape(x)[1]
    nets = [st.tensor_net(n, bond=b) for b in bonds]
    rivals = [st.mlp(n, max(2, round((t.size - 1) / (n + 2)))) for t in nets]
    simple = st.logistic if task == "classification" else st.linear
    out = st.compare({"tensor network": [(t.name, t.fit(task=task, steps=steps, rate=0.03)) for t in nets], "neural network": [(m.name, m.fit(task=task, steps=steps, rate=0.03)) for m in rivals],
                      "RBF kernel": [(f"width {w}", st.kernel_ridge(st.rbf(w), 1e-2)) for w in np.linspace(1, 2, len(nets))], "linear": [(f"{d}", simple(d)) for d in np.geomspace(1e-3, 1e-1, len(nets))]}, x, y, task=task, seeds=seeds)
    out["parameters"] = {t.name: t.size for t in nets + rivals}
    out["calculation"] = "classical; no circuit is run or simulated"
    return out


__all__ = ["to_qiskit", "from_qiskit", "to_pennylane", "from_pennylane", "reservoir", "echo_state", "weisfeiler_lehman", "image_study", "sequence_study", "graph_study", "tensor_study"]
