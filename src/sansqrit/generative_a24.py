"""Autoencoder, Boltzmann machine, reservoir, adversarial generator, policy learning and metric estimates from shots.

Each function returns its result together with a reference: the best possible value, or a classical method given the same data.
Simulation only.
"""
from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .learn_a24 import Model, Turn, _Weights, adam


def brick(qubits: int, layers: int, *, features: int = 0) -> Model:
    """Ry and Rz on every qubit, then a ring of CZ, repeated; features turn the qubits first."""
    w, turns = _Weights(), [Turn("Ry", (f % qubits,), feature=f) for f in range(features)]
    for _ in range(layers):
        turns += [Turn(g, (q,), w()) for q in range(qubits) for g in ("Ry", "Rz")]
        turns += [Turn("CZ", (q, (q + 1) % qubits)) for q in range(qubits if qubits > 2 else qubits - 1)]
    turns += [Turn("Ry", (q,), w()) for q in range(qubits)]
    return Model("brick", qubits, w.n, features, tuple(turns), (0,))


# ------------------------------------------------------------------ autoencoder
def autoencoder(states, latent: int, *, layers: int = 3, steps: int = 200, rate: float = 0.05, seed: int = 0, shots: int = 2000, test_fraction: float = 0.3) -> dict[str, Any]:
    """Train a circuit that moves given pure states onto ``latent`` qubits.

    ``kept`` is the mean probability that all other qubits end in zero. No unitary can keep more than the sum of the
    2**latent largest eigenvalues of the mean state; that bound on the training part is reported, as is the classical
    counterpart on the held-out states: projection on the leading principal components.
    """
    s = np.asarray(states, dtype=complex)
    if s.ndim != 2 or len(s) < 4 or not np.isfinite(s).all() or np.abs(np.linalg.norm(s, axis=1) - 1).max() > 1e-8:
        raise ValidationError("need at least four normalised state vectors")
    n = round(math.log2(s.shape[1]))
    if 1 << n != s.shape[1] or not 1 <= latent < n or n > 8:
        raise ValidationError("states need 2 to 8 qubits and the latent part must be smaller")
    order = np.random.default_rng(seed).permutation(len(s))
    cut = max(1, round(len(s) * test_fraction))
    test, train = s[order[:cut]], s[order[cut:]]
    m = brick(n, layers)
    index = np.arange(1 << n)
    trash = range(latent, n)
    local = np.mean([(index >> q & 1).astype(float) for q in trash], axis=0)  # easier to train than the product of all zeros
    empty = (index >> latent) == 0
    start = time.perf_counter()

    def slope(w):
        out = _apply(m, train, w)
        return float(np.mean(np.abs(out) ** 2 @ local)), _slope(m, out, w, np.broadcast_to(local / len(train), out.shape))
    w, losses = adam(slope, np.random.default_rng(seed + 1).normal(0, 0.3, m.n_weights), steps=steps, rate=rate)

    def kept(part):
        out = _apply(m, part, w)
        p = (np.abs(out) ** 2)[:, empty].sum(1)
        a = out.reshape(len(part), 1 << (n - latent), 1 << latent)
        fidelity = (np.abs(np.einsum("ij,itj->it", a[:, 0].conj(), a)) ** 2).sum(1)  # trash qubits replaced by fresh zeros, then decoded
        return p, fidelity
    mean = np.einsum("ij,ik->jk", train, train.conj()) / len(train)
    values, vectors = np.linalg.eigh(mean)
    top = vectors[:, -(1 << latent):]
    p_train, p_test = kept(train)[0], kept(test)[0]
    sampled = np.random.default_rng(seed + 2).binomial(shots, np.clip(p_test, 0, 1)) / shots
    return {"weights": w, "model": m, "losses": losses, "kept": {"train": float(p_train.mean()), "test": float(p_test.mean()), "test_from_shots": float(sampled.mean())},
            "fidelity": {"train": float(kept(train)[1].mean()), "test": float(kept(test)[1].mean())}, "best_possible_train": float(values[-(1 << latent):].sum()),
            "classical_projection_test": float((np.abs(test.conj() @ top) ** 2).sum(1).mean()), "rows": [len(train), len(test)], "shots": shots, "seed": seed, "steps": steps, "seconds": time.perf_counter() - start}


def _apply(m: Model, start, w):
    from .learn_a24 import _GATES, _turn
    x = np.zeros((len(start), 0))
    s = start
    for t, act in zip(m.turns, m._acts):
        s = _turn(s, act, m._angle(t, x, w) if t.gate in _GATES else None)
    return s


def _slope(m: Model, out, w, diagonal):
    """As Model.gradient, for a batch that did not start in the zero state."""
    from .learn_a24 import _GATES, _turn
    x, s, back, g = np.zeros((len(out), 0)), out, diagonal * out, np.zeros(m.n_weights)
    for t, act in zip(reversed(m.turns), reversed(m._acts)):
        if t.gate not in _GATES:
            s, back = _turn(s, act, None), _turn(back, act, None)
            continue
        g[t.bias] += np.einsum("ij,ij->", back.conj(), act[1] * s[:, act[0]]).imag
        a = -m._angle(t, x, w)
        s, back = _turn(s, act, a), _turn(back, act, a)
    return g


# ------------------------------------------------------------------ Boltzmann machine
def _counts(samples, n):
    k = np.asarray(samples)
    if k.ndim != 1 or not len(k) or not np.issubdtype(k.dtype, np.integer) or k.min() < 0 or k.max() >= 1 << n:
        raise ValidationError(f"samples must be integers from 0 to {(1 << n) - 1}")
    return np.bincount(k, minlength=1 << n) / len(k)


class BoltzmannMachine:
    """p(x) = <x| exp(-H) |x> / Z with H = -sum b_i Z_i - sum w_ij Z_i Z_j - sum g_i X_i, all units visible.

    Without the fields ``g`` this is the classical Boltzmann machine, which is the baseline.
    """

    def __init__(self, units: int, *, quantum: bool = True):
        if not 2 <= units <= 7:
            raise ResourceLimitExceeded("2 to 7 units")
        self.units, self.quantum = units, quantum
        k = np.arange(1 << units)
        z = [1.0 - 2 * (k >> q & 1) for q in range(units)]
        self.terms = [np.diag(v) for v in z] + [np.diag(z[a] * z[b]) for a in range(units) for b in range(a + 1, units)]
        if quantum:
            self.terms += [np.eye(1 << units)[k ^ 1 << q] for q in range(units)]

    def probabilities(self, w) -> np.ndarray:
        e, v = np.linalg.eigh(np.tensordot(w, self.terms, 1))
        p = np.exp(e - e.max())
        return (v ** 2 @ p) / p.sum()

    def loss_and_gradient(self, w, target) -> tuple[float, np.ndarray]:
        """Cross entropy with the target distribution and its exact gradient (divided differences of the exponential)."""
        e, v = np.linalg.eigh(np.tensordot(w, self.terms, 1))
        e = e - e.max()
        x = np.exp(e)
        z = x.sum()
        gap = e[:, None] - e[None]
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(np.abs(gap) > 1e-9, (x[:, None] - x[None]) / gap, (x[:, None] + x[None]) / 2)
        p = np.maximum(v ** 2 @ x / z, 1e-300)
        # d p(k) = [v (f * v' T v) v']_kk / Z - p(k) tr(exp T) / Z, summed with weights -target / p.
        r = v.T @ (-(target / p)[:, None] * v)
        back = v @ (f * r) @ v.T / z
        mean = (v * x) @ v.T / z
        g = np.array([np.sum(back * t) + np.sum(mean * t) for t in self.terms])
        return float(-(target * np.log(p)).sum()), g


def boltzmann(samples, held_out, units: int, *, steps: int = 300, rate: float = 0.05, shots: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Fit the quantum and the classical machine to the same samples; compare the mean negative log-likelihood of new samples.

    ``distance_from_shots`` is the total variation distance between ``shots`` samples drawn from the machine and the held-out ones.
    """
    train, test = _counts(samples, units), _counts(held_out, units)
    out = {}
    for name in ("quantum", "classical"):
        m, start = BoltzmannMachine(units, quantum=name == "quantum"), time.perf_counter()
        w, losses = adam(lambda v: m.loss_and_gradient(v, train), np.random.default_rng(seed).normal(0, 0.1, len(m.terms)), steps=steps, rate=rate)
        p = m.probabilities(w)
        drawn = np.random.default_rng(seed + 1).multinomial(shots, p / p.sum()) / shots
        out[name] = {"weights": w, "parameters": len(w), "train": losses[-1], "test": m.loss_and_gradient(w, test)[0], "probabilities": p, "distance_from_shots": float(np.abs(drawn - test).sum() / 2),
                     "seconds": time.perf_counter() - start}
    entropy = lambda p: float(-(p[p > 0] * np.log(p[p > 0])).sum())
    return {**out, "lowest_possible": {"train": entropy(train), "test": entropy(test)}, "steps": steps, "shots": shots, "seed": seed, "samples": [len(samples), len(held_out)],
            "scope": "exact thermal states of a simulated machine; preparing them on hardware is not covered"}


# ------------------------------------------------------------------ reservoir
def reservoir_features(inputs, *, qubits: int = 4, seed: int = 0, evolution: float = 2.0, shots: int | None = None) -> np.ndarray:
    """Each input in [0, 1] replaces qubit 0, then a fixed random Ising model acts; returns <Z_i> and <Z_i Z_j> per step."""
    u = np.asarray(inputs, dtype=float)
    if u.ndim != 1 or not len(u) or not np.isfinite(u).all() or u.min() < 0 or u.max() > 1 or not 2 <= qubits <= 6:
        raise ValidationError("need inputs from 0 to 1 and 2 to 6 qubits")
    rng, d = np.random.default_rng(seed), 1 << qubits
    k = np.arange(d)
    z = [1.0 - 2 * (k >> q & 1) for q in range(qubits)]
    h = sum(rng.uniform(-1, 1) * np.diag(z[a] * z[b]) for a in range(qubits) for b in range(a + 1, qubits)) + sum((1 + 0.2 * rng.uniform(-1, 1)) * np.eye(d)[k ^ 1 << q] for q in range(qubits))
    e, v = np.linalg.eigh(h)
    step = (v * np.exp(-1j * evolution * e)) @ v.T
    seen = np.array(z + [z[a] * z[b] for a in range(qubits) for b in range(a + 1, qubits)])
    rho, out = np.eye(d, dtype=complex) / d, np.zeros((len(u), len(seen)))
    for t, x in enumerate(u):
        rest = np.einsum("aibi->ab", rho.reshape(d // 2, 2, d // 2, 2))
        a = np.array([math.sqrt(1 - x), math.sqrt(x)])
        rho = step @ np.kron(rest, np.outer(a, a)) @ step.conj().T
        p = np.clip(np.diag(rho).real, 0, None)
        out[t] = seen @ (p if shots is None else rng.multinomial(shots, p / p.sum()) / shots)
    return out


def _echo_state(u, size, seed):
    """Classical echo-state network with as many readouts as the quantum reservoir."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(size, size))
    a *= 0.9 / np.abs(np.linalg.eigvals(a)).max()
    b, bias, x, out = rng.uniform(-1, 1, size), rng.uniform(-0.5, 0.5, size), np.zeros(size), []
    for v in u:
        x = np.tanh(a @ x + b * (2 * v - 1) + bias)
        out.append(x)
    return np.array(out)


def reservoir_benchmark(inputs, targets, *, qubits: int = 4, shots: int = 10_000, seeds: Sequence[int] = (0, 1, 2), washout: int = 20, test_fraction: float = 0.3, ridge: float = 1e-6) -> dict[str, Any]:
    """Squared correlation with the target on later, unseen steps; only a linear readout is trained."""
    u, y = np.asarray(inputs, dtype=float), np.asarray(targets, dtype=float)
    if u.shape != y.shape or len(u) < washout + 50 or np.ptp(y) == 0:
        raise ValidationError("need one target per input, at least 50 steps after the washout, and a target that varies")
    cut = int(len(u) * (1 - test_fraction))
    size = qubits * (qubits + 1) // 2

    def score(f):
        f = np.column_stack([np.ones(len(f)), f])
        a, b = f[washout:cut], y[washout:cut]
        p = f[cut:] @ np.linalg.solve(a.T @ a + ridge * len(a) * np.eye(a.shape[1]), a.T @ b)
        return float(np.corrcoef(p, y[cut:])[0, 1] ** 2) if np.ptp(p) > 1e-12 else 0.0
    lags = np.column_stack([np.concatenate([np.zeros(k), u[:len(u) - k]]) for k in range(size)])
    start = time.perf_counter()
    rows = [{"seed": s, "exact": score(reservoir_features(u, qubits=qubits, seed=s)), "with_shots": score(reservoir_features(u, qubits=qubits, seed=s, shots=shots)), "echo_state_network": score(_echo_state(u, size, s))} for s in seeds]
    mean = {k: float(np.mean([r[k] for r in rows])) for k in ("exact", "with_shots", "echo_state_network")}
    return {**mean, "linear_on_past_inputs": score(lags), "runs": rows, "readouts": size, "shots": shots, "steps": [cut - washout, len(u) - cut], "seconds": time.perf_counter() - start}


# ------------------------------------------------------------------ adversarial generator
def adversarial_generator(samples, qubits: int, *, layers: int = 3, steps: int = 300, rate: float = 0.05, judge_rate: float = 0.2, batch: int = 500, seed: int = 0) -> dict[str, Any]:
    """A circuit learns to draw bit strings that a classical judge cannot tell from the data.

    The judge is a logistic score per bit string. Both sides see samples only. ``distance`` is the total variation distance to the data;
    the baseline draws each bit independently, and ``data_noise`` is the distance between two halves of the data.
    """
    if not 2 <= qubits <= 8 or batch < 10:
        raise ValidationError("2 to 8 qubits and a batch of at least 10")
    k, target = np.asarray(samples), _counts(samples, qubits)
    rng, m = np.random.default_rng(seed), brick(qubits, layers)
    w, judge = rng.normal(0, 0.3, m.n_weights), np.zeros(1 << qubits)
    first = second = 0.0
    x, history, start = np.zeros((1, 0)), [], time.perf_counter()
    distance = lambda a, b: float(np.abs(a - b).sum() / 2)
    average = np.zeros(1 << qubits)
    sigmoid = lambda v: 1 / (1 + np.exp(-v))
    for t in range(1, steps + 1):
        p = np.abs(m.states(x, w)[0]) ** 2
        fake = np.bincount(rng.choice(len(p), batch, p=p / p.sum()), minlength=len(p)) / batch
        real = np.bincount(rng.choice(k, batch), minlength=len(p)) / batch
        judge = 0.98 * judge + judge_rate * len(p) * (real * (1 - sigmoid(judge)) - fake * sigmoid(judge))  # ascent on log D(real) + log(1 - D(fake)), with decay
        g = m.gradient(x, w, np.log1p(np.exp(-judge))[None])  # descent on -log D(fake)
        first, second = 0.5 * first + 0.5 * g, 0.99 * second + 0.01 * g * g
        w = w - rate * (first / (1 - 0.5 ** t)) / (np.sqrt(second / (1 - 0.99 ** t)) + 1e-8)
        history.append(distance(p, target))
        if t > steps // 2:
            average += w_probability(m, w) / (steps - steps // 2)
    ones = [(k >> q & 1).mean() for q in range(qubits)]
    index = np.arange(1 << qubits)
    independent = np.prod([np.where(index >> q & 1, ones[q], 1 - ones[q]) for q in range(qubits)], axis=0)
    mixed = rng.permutation(k)
    final = w_probability(m, w)
    return {"weights": w, "model": m, "distance": {"start": history[0], "end": distance(final, target), "average_of_second_half": distance(average, target)}, "independent_bits": distance(independent, target),
            "data_noise": distance(_counts(mixed[::2], qubits), _counts(mixed[1::2], qubits)), "history": history, "steps": steps, "shots": steps * batch, "seed": seed, "seconds": time.perf_counter() - start}


def w_probability(m: Model, w) -> np.ndarray:
    """Outcome probabilities of a model without features."""
    return np.abs(m.states(np.zeros((1, 0)), w)[0]) ** 2


# ------------------------------------------------------------------ policy learning
class Task:
    """A finite decision process: ``move[s, a, s']`` probabilities, ``reward[s, a]``, discount; states without rewards that lead to themselves end it."""

    def __init__(self, move, reward, *, discount: float = 0.9, start: int = 0):
        self.move, self.reward, self.discount, self.start = np.asarray(move, dtype=float), np.asarray(reward, dtype=float), discount, start
        s, a = self.reward.shape
        if self.move.shape != (s, a, s) or not np.allclose(self.move.sum(2), 1) or self.move.min() < 0 or not 0 <= discount < 1 or not 0 <= start < s:
            raise ValidationError("move must be probabilities of shape (states, actions, states), reward (states, actions), and the discount from 0 to below 1")

    def value(self, policy) -> float:
        """Exact expected discounted reward of a policy given as probabilities per state."""
        p = np.einsum("sa,sat->st", policy, self.move)
        return float(np.linalg.solve(np.eye(len(p)) - self.discount * p, (policy * self.reward).sum(1))[self.start])

    def best(self) -> float:
        """Optimal value, by value iteration."""
        v = np.zeros(len(self.reward))
        for _ in range(100_000):
            new = (self.reward + self.discount * self.move @ v).max(1)
            if np.abs(new - v).max() < 1e-12:
                break
            v = new
        return float(new[self.start])


def learn_policy(task: Task, *, layers: int = 2, episodes: int = 20, length: int = 20, steps: int = 80, rate: float = 0.1, seeds: Sequence[int] = (0, 1, 2)) -> dict[str, Any]:
    """REINFORCE with a circuit that gets the state's number in binary and answers with action probabilities.

    The table policy (one free number per state and action) learns from as many episodes with the same rule. The two actions
    are the outcomes of one measured qubit, so one shot is one decision.
    """
    n_states, n_actions = task.reward.shape
    if n_actions != 2 or n_states > 32:
        raise ValidationError("two actions and at most 32 states")
    bits = max(1, math.ceil(math.log2(n_states)))
    m = brick(max(bits, 2), layers, features=max(bits, 2))
    x = np.array([[math.pi * (s >> q & 1) for q in range(m.n_features)] for s in range(n_states)])
    chance = lambda w: np.clip((1 + m.predict(x, w)) / 2, 1e-6, 1 - 1e-6)

    def run(kind, seed):
        rng = np.random.default_rng(seed)
        w = rng.normal(0, 0.1, m.n_weights if kind == "quantum" else n_states)
        first = second = 0.0
        for t in range(1, steps + 1):
            p = chance(w) if kind == "quantum" else 1 / (1 + np.exp(-w))
            score, returns, visits = [], [], []
            for _ in range(episodes):
                s, path, gains = task.start, [], []
                for _ in range(length):
                    a = int(rng.random() >= p[s])
                    path.append((s, a)); gains.append(task.reward[s, a])
                    s = int(rng.choice(n_states, p=task.move[s, a]))
                total = 0.0
                for k in range(length - 1, -1, -1):
                    total = gains[k] + task.discount * total
                    gains[k] = total
                visits += path; returns += gains; score += [task.discount ** k for k in range(length)]
            returns, score = np.array(returns), np.array(score)
            where = np.array(visits)
            base = np.zeros(n_states)
            np.add.at(base, where[:, 0], returns)
            base /= np.maximum(np.bincount(where[:, 0], minlength=n_states), 1)
            push = np.zeros(n_states)  # derivative of the expected reward by the chance of action 0 in each state
            np.add.at(push, where[:, 0], score * (returns - base[where[:, 0]]) * np.where(where[:, 1] == 0, 1 / p[where[:, 0]], -1 / (1 - p[where[:, 0]])))
            push /= episodes
            g = m.gradient(x, w, push[:, None] * m._z / 2) if kind == "quantum" else push * p * (1 - p)
            first, second = 0.9 * first + 0.1 * g, 0.999 * second + 0.001 * g * g
            w = w + rate * (first / (1 - 0.9 ** t)) / (np.sqrt(second / (1 - 0.999 ** t)) + 1e-9)
        p = chance(w) if kind == "quantum" else 1 / (1 + np.exp(-w))
        return task.value(np.column_stack([p, 1 - p]))
    start = time.perf_counter()
    values = {k: [run(k, s) for s in seeds] for k in ("quantum", "table")}
    return {"quantum": float(np.mean(values["quantum"])), "table": float(np.mean(values["table"])), "values": values, "optimal": task.best(), "random": task.value(np.full((n_states, 2), 0.5)), "weights": {"quantum": m.n_weights, "table": n_states},
            "shots": steps * episodes * length, "episodes": steps * episodes, "seeds": list(seeds), "seconds": time.perf_counter() - start}


# ------------------------------------------------------------------ metric from shots, natural gradient, tangent kernel
def metric_from_shots(model: Model, row, w, *, shots: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Quantum metric estimated from the overlaps of shifted circuits, with standard errors; the Fisher information is 4 times it.

    Uses g_ij = -[F(+,+) - F(+,-) - F(-,+) + F(-,-)] / 8 with F the overlap probability after shifts by pi/2. Every weight must be used
    once, in a gate without control and without a trained scale.
    """
    used = [t.bias for t in model.turns if t.bias is not None]
    if sorted(used) != list(range(model.n_weights)) or any(t.scale is not None or t.gate.startswith("CR") for t in model.turns):
        raise ValidationError("every weight must turn exactly one uncontrolled gate")
    if type(shots) is not int or shots < 1:
        raise ValidationError("shots must be a positive integer")
    w, rng, n = np.asarray(w, dtype=float), np.random.default_rng(seed), model.n_weights
    base, e = model.states([row], w)[0], np.eye(n) * math.pi / 2
    g, error, circuits = np.zeros((n, n)), np.zeros((n, n)), 0
    for i in range(n):
        for j in range(i, n):
            total = variance = 0.0
            for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                f = min(1.0, abs(np.vdot(base, model.states([row], w + a * e[i] + b * e[j])[0])) ** 2)
                if np.any(a * e[i] + b * e[j]):  # the overlap of a state with itself is 1 and needs no shots
                    circuits += 1
                    f = rng.binomial(shots, f) / shots
                    variance += max(f * (1 - f), 1 / shots) / shots
                total += a * b * f
            g[i, j] = g[j, i] = -total / 8
            error[i, j] = error[j, i] = math.sqrt(variance) / 8
    return {"metric": g, "standard_error": error, "fisher": 4 * g, "circuits": circuits, "shots": circuits * shots, "seed": seed}


def jacobian(model: Model, x, w) -> np.ndarray:
    """Derivative of every output by every weight."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    return np.array([model.gradient(row[None], w, model._z[None]) for row in x])


def descend(model: Model, row, w, diagonal, *, natural: bool, steps: int = 50, rate: float = 0.1, shots: int | None = None, regularization: float = 1e-2, seed: int = 0) -> dict[str, Any]:
    """Minimise <diagonal>, by the plain or the natural gradient (metric from shots if given, otherwise exact).

    ``classical_optimum`` is the smallest value of ``diagonal``, found by looking at every basis state: no state can go below it.
    """
    d, w, losses, used, start = np.asarray(diagonal, dtype=float), np.array(w, dtype=float), [], 0, time.perf_counter()
    for k in range(steps):
        losses.append(float(np.abs(model.states([row], w)[0]) ** 2 @ d))
        g = model.gradient([row], w, d[None])
        if natural:
            if shots:
                r = metric_from_shots(model, row, w, shots=shots, seed=seed + k)
                m, used = r["metric"], used + r["shots"]
            else:
                m = exact_metric(model, row, w)
            m = m + regularization * np.eye(len(w))
            values, vectors = np.linalg.eigh(m)
            g = vectors @ ((vectors.T @ g) / np.maximum(values, regularization))
        w = w - rate * g
    losses.append(float(np.abs(model.states([row], w)[0]) ** 2 @ d))
    return {"weights": w, "losses": losses, "metric_shots": used, "seed": seed, "classical_optimum": float(d.min()), "seconds": time.perf_counter() - start, "steps": steps}


def exact_metric(model: Model, row, w) -> np.ndarray:
    """Real part of the quantum geometric tensor, from exact derivatives of the state."""
    w, h = np.asarray(w, dtype=float), math.pi
    s = model.states([row], w)[0]
    d = np.array([(model.states([row], w + h * e)[0]) / 2 for e in np.eye(len(w))])  # exp(-i(a+pi)G/2) = 2 d/da exp(-iaG/2) for G^2 = 1
    a = d @ s.conj()
    return (d.conj() @ d.T - np.outer(a.conj(), a)).real


def tangent_kernel_prediction(model: Model, x, y, held_out, truth, *, seed: int = 0, ridge: float = 1e-3) -> dict[str, Any]:
    """Regression with the kernel J J^T at random weights: what training would give if the model stayed linear in its weights."""
    from .learn_a24 import BASELINES
    x, y, z, t = (np.asarray(v, dtype=float) for v in (x, y, held_out, truth))
    start = time.perf_counter()
    w = np.random.default_rng(seed).normal(0, 0.5, model.n_weights)
    a, b = jacobian(model, x, w), jacobian(model, z, w)
    kernel, rest = a @ a.T, y - model.predict(x, w)
    p = model.predict(z, w) + b @ a.T @ np.linalg.solve(kernel + ridge * np.trace(kernel) / len(x) * np.eye(len(x)), rest)
    error = lambda v: float(np.mean((v - t) ** 2))
    return {"kernel": kernel, "prediction": p, "error": error(p), "classical": {k: error(f(x, y, z)) for k, f in BASELINES.items()}, "mean_only": error(np.full(len(z), y.mean())), "seed": seed, "seconds": time.perf_counter() - start}


__all__ = ["brick", "autoencoder", "BoltzmannMachine", "boltzmann", "reservoir_features", "reservoir_benchmark", "adversarial_generator", "Task", "learn_policy", "metric_from_shots", "exact_metric", "jacobian", "descend",
           "tangent_kernel_prediction"]
