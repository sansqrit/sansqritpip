"""Systems in contact with an environment, also when the environment remembers.

* ``lindblad_study``  damping without memory: a step method against the exact exponential
* ``DrudeBath``, ``hierarchy``  an environment of oscillators with memory, solved with the hierarchical equations of motion (HEOM)
* ``redfield``  the usual approximation for weak contact; it says when its result is not a valid state
* ``telegraph``  noise that jumps between two values, with its exact solution and a measure of memory
* ``ProcessTensor``  predicts what a sequence of operations gives, memory included
* ``crab``  finds a control pulse from a few random waves

hbar = 1 everywhere: energies are angular frequencies, temperatures are energies. Matrices are in the usual order (row, column).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

from .errors import ResourceLimitExceeded, ValidationError


def _hermitian(h: Any, what: str, limit: int = 32) -> np.ndarray:
    h = np.asarray(h, complex)
    if h.ndim != 2 or h.shape[0] != h.shape[1] or not np.isfinite(h).all() or not np.allclose(h, h.conj().T, atol=1e-10):
        raise ValidationError(f"{what} must be a Hermitian matrix")
    if len(h) > limit:
        raise ResourceLimitExceeded(f"{what} has more than {limit} levels")
    return h


def _state(rho: Any, size: int) -> np.ndarray:
    rho = np.asarray(rho, complex)
    if rho.shape == (size,):
        rho = np.outer(rho, rho.conj())
    if rho.shape != (size, size) or abs(np.trace(rho) - 1) > 1e-8 or not np.allclose(rho, rho.conj().T, atol=1e-9) or np.linalg.eigvalsh(rho).min() < -1e-8:
        raise ValidationError(f"give a state with {size} levels")
    return rho


def _times(times: Sequence[float]) -> np.ndarray:
    t = np.asarray(times, float)
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or t[0] < 0 or (np.diff(t) <= 0).any():
        raise ValidationError("times must grow and start at 0 or later")
    return t


def checks(states: np.ndarray) -> dict[str, float]:
    """How far a list of density matrices is from valid states."""
    states = np.asarray(states)
    return {"trace_error": float(np.abs(np.trace(states, axis1=1, axis2=2) - 1).max()), "smallest_eigenvalue": float(np.linalg.eigvalsh((states + states.conj().transpose(0, 2, 1)) / 2).min()),
            "not_hermitian": float(np.abs(states - states.conj().transpose(0, 2, 1)).max())}


# ------------------------------------------------------------------ without memory
def _generator(h: np.ndarray, jumps: Sequence[np.ndarray]) -> np.ndarray:
    n = len(h)
    one = np.eye(n)
    out = -1j * (np.kron(h, one) - np.kron(one, h.T))
    for j in jumps:
        j = np.asarray(j, complex)
        if j.shape != h.shape:
            raise ValidationError("a jump operator has the size of the Hamiltonian")
        jj = j.conj().T @ j
        out += np.kron(j, j.conj()) - 0.5 * (np.kron(jj, one) + np.kron(one, jj.T))
    return out


def lindblad_study(rho: Any, h: Any, jumps: Sequence[Any], time: float, *, steps: Sequence[int] = (8, 16, 32, 64)) -> dict[str, Any]:
    """Final state from the exact exponential, and the error of a split-step method at each number of steps with its observed order (2 is expected)."""
    h = _hermitian(h, "the Hamiltonian")
    rho = _state(rho, len(h))
    n, start = len(h), rho.reshape(-1)
    exact = (expm(_generator(h, jumps) * time) @ start).reshape(n, n)
    rows = []
    for k in steps:
        dt = time / k
        half, full = expm(_generator(h, ()) * dt / 2), expm(_generator(0 * h, jumps) * dt)
        one, v = half @ full @ half, start
        for _ in range(k):
            v = one @ v
        rows.append({"steps": k, "error": float(np.linalg.norm(v.reshape(n, n) - exact))})
    orders = [math.log(a["error"] / b["error"]) / math.log(b["steps"] / a["steps"]) for a, b in zip(rows, rows[1:]) if a["error"] > 1e-13 and b["error"] > 1e-13]
    return {"state": exact, "rows": rows, "orders": orders, **checks(exact[None])}


# ------------------------------------------------------------------ an environment with memory
@dataclass(frozen=True)
class DrudeBath:
    """Oscillators with the spectral density J(w) = 2 strength cutoff w / (w^2 + cutoff^2), coupled through the matrix ``coupling``.

    ``strength`` is the reorganisation energy, 1/``cutoff`` the time the environment remembers."""

    coupling: Any
    strength: float
    cutoff: float
    temperature: float

    def __post_init__(self):
        object.__setattr__(self, "coupling", _hermitian(self.coupling, "the coupling"))
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in (self.strength, self.cutoff, self.temperature)):
            raise ValidationError("strength, cutoff and temperature must be positive")
        if abs(math.sin(self.cutoff / (2 * self.temperature))) < 1e-9 or min(abs(2 * math.pi * k * self.temperature / self.cutoff - 1) for k in range(1, 200)) < 1e-9:
            raise ValidationError("this cutoff is a multiple of 2 pi temperature; change one of them slightly")

    def terms(self, extra: int) -> tuple[np.ndarray, np.ndarray]:
        """The memory as sum of c exp(-rate t): factors c and rates; ``extra`` counts the purely thermal terms."""
        lam, g, t = self.strength, self.cutoff, self.temperature
        nu = 2 * math.pi * t * np.arange(1, extra + 1)
        return np.concatenate([[lam * g * (1 / math.tan(g / (2 * t)) - 1j)], 4 * lam * g * t * nu / (nu**2 - g**2)]), np.concatenate([[g], nu])

    def rest(self, extra: int) -> float:
        """Integral over the thermal terms that are left out. They are so fast that they act without memory."""
        c, rate = self.terms(extra)
        return float(2 * self.strength * self.temperature / self.cutoff - (c / rate).real.sum())

    def one_sided(self, w: float, extra: int = 20_000) -> complex:
        """Integral of memory(t) exp(iwt) over t from 0. Twice its real part is the rate of a jump that gives the energy w to the environment."""
        c, rate = self.terms(extra)
        return complex((c / (rate - 1j * w)).sum() + self.rest(extra))

    def line_shape(self, t: float, extra: int = 20_000) -> float:
        """Real part of the double time integral of the memory: the exponent of pure loss of phase."""
        c, rate = self.terms(extra)
        return float((c.real * (np.exp(-rate * t) + rate * t - 1) / rate**2).sum() + self.rest(extra) * t)


def _same_size(h: np.ndarray, baths: Sequence[DrudeBath]) -> None:
    if not baths or any(b.coupling.shape != h.shape for b in baths):
        raise ValidationError("give at least one bath with a coupling of the size of the Hamiltonian")


def hierarchy(rho: Any, h: Any, baths: Sequence[DrudeBath], times: Sequence[float], *, depth: int = 6, extra: int = 1, max_numbers: int = 400_000) -> dict[str, Any]:
    """States at ``times`` with all memory effects. Exact when ``depth`` (how deep the memory is followed) and ``extra`` (thermal terms) are large enough."""
    h = _hermitian(h, "the Hamiltonian")
    _same_size(h, baths)
    rho, times, n = _state(rho, len(h)), _times(times), len(h)
    if type(depth) is not int or type(extra) is not int or not 1 <= depth <= 40 or not 0 <= extra <= 10:
        raise ValidationError("depth is 1 to 40 and extra 0 to 10")
    channels = [(b.coupling, c, rate) for b in baths for c, rate in zip(*b.terms(extra))]
    size = math.comb(depth + len(channels), depth)
    if size * n * n > max_numbers:
        raise ResourceLimitExceeded(f"this hierarchy has {size} matrices with {size * n * n} numbers; the limit is {max_numbers}")
    nodes: list[tuple[int, ...]] = [(0,) * len(channels)]
    place = {nodes[0]: 0}
    for node in nodes:  # the list grows while it is read
        if sum(node) < depth:
            for k in range(len(channels)):
                up = node[:k] + (node[k] + 1,) + node[k + 1:]
                if up not in place:
                    place[up] = len(nodes)
                    nodes.append(up)
    one = np.eye(n)
    left, right = (lambda a: np.kron(a, one)), (lambda a: np.kron(one, a.T))
    free = -1j * (left(h) - right(h))
    for b in baths:
        both = left(b.coupling) - right(b.coupling)
        free = free - b.rest(extra) * both @ both
    decay = np.array([sum(m * rate for m, (_, _, rate) in zip(node, channels)) for node in nodes])
    total = sp.kron(sp.identity(size), sp.csr_matrix(free)) - sp.kron(sp.diags(decay), sp.identity(n * n))
    for k, (q, c, _) in enumerate(channels):
        rows, cols, weights = [], [], []
        for node, i in place.items():
            up = place.get(node[:k] + (node[k] + 1,) + node[k + 1:])
            if up is not None:
                rows.append(i)
                cols.append(up)
                weights.append(math.sqrt((node[k] + 1) * abs(c)))  # scaled so that all matrices have a similar size
        upward = sp.coo_matrix((weights, (rows, cols)), (size, size))
        total = total - 1j * sp.kron(upward, sp.csr_matrix(left(q) - right(q)))
        total = total - 1j * sp.kron(upward.T, sp.csr_matrix((c * left(q) - np.conj(c) * right(q)) / abs(c)))
    v, out, now, total = np.zeros(size * n * n, complex), [], 0.0, total.tocsr()
    v[:n * n] = rho.reshape(-1)
    for t in times:
        if t > now:
            v, now = expm_multiply(total * (t - now), v), t
        out.append(v[:n * n].reshape(n, n))
    states = np.array(out)
    return {"times": times, "states": states, "matrices": size, "depth": depth, "extra": extra, **checks(states)}


def converged_hierarchy(rho: Any, h: Any, baths: Sequence[DrudeBath], times: Sequence[float], *, tolerance: float = 1e-4, max_depth: int = 20, **options: Any) -> dict[str, Any]:
    """Raise ``depth`` and ``extra`` until neither changes any state by more than ``tolerance``. ``changes`` shows the way there."""
    depth, extra, rows = 2, 0, []
    old = hierarchy(rho, h, baths, times, depth=depth, extra=extra, **options)
    while depth < max_depth:
        moved = {}
        for name, more in (("depth", (depth + 2, extra)), ("extra", (depth, extra + 1))):
            new = hierarchy(rho, h, baths, times, depth=more[0], extra=more[1], **options)
            moved[name] = (float(np.abs(new["states"] - old["states"]).max()), new)
        rows.append({"depth": depth, "extra": extra, "change_with_depth": moved["depth"][0], "change_with_extra": moved["extra"][0]})
        if max(m[0] for m in moved.values()) <= tolerance:
            return {**moved["depth"][1], "changes": rows, "converged": True}
        if moved["depth"][0] > tolerance:
            depth += 2
        if moved["extra"][0] > tolerance:
            extra += 1
        old = hierarchy(rho, h, baths, times, depth=depth, extra=extra, **options)
    return {**old, "changes": rows, "converged": False}


def redfield(rho: Any, h: Any, baths: Sequence[DrudeBath], times: Sequence[float], *, secular: bool = False) -> dict[str, Any]:
    """Weak contact, short memory. ``secular=True`` drops fast terms and always gives valid states; without it a state can get a negative eigenvalue, which is reported."""
    h = _hermitian(h, "the Hamiltonian")
    _same_size(h, baths)
    rho, times, n = _state(rho, len(h)), _times(times), len(h)
    e, v = np.linalg.eigh(h)
    one, gaps = np.eye(n), e[:, None] - e[None, :]
    total = np.diag(-1j * gaps.reshape(-1)).astype(complex)
    for b in baths:
        q = v.conj().T @ b.coupling @ v
        gamma = np.array([[b.one_sided(-gaps[i, j]) if abs(q[i, j]) > 1e-15 else 0 for j in range(n)] for i in range(n)])
        m = q * gamma
        md = m.conj().T
        total += -np.kron(q @ m, one) + np.kron(m, q.T) + np.kron(q, md.T) - np.kron(one, (md @ q).T)
    if secular:
        w = gaps.reshape(-1)
        total[np.abs(w[:, None] - w[None, :]) > 1e-9 * max(1.0, np.abs(w).max())] = 0
    start = (v.conj().T @ rho @ v).reshape(-1)
    states = np.array([v @ (expm(total * t) @ start).reshape(n, n) @ v.conj().T for t in times])
    return {"times": times, "states": states, "secular": secular, **checks(states)}


def dimer(coupling: float, difference: float, bath: tuple[float, float, float]) -> tuple[np.ndarray, list[DrudeBath]]:
    """Two molecules that share one excitation, each with its own environment (strength, cutoff, temperature)."""
    h = np.array([[difference / 2, coupling], [coupling, -difference / 2]], complex)
    return h, [DrudeBath(np.diag([1.0, 0.0]), *bath), DrudeBath(np.diag([0.0, 1.0]), *bath)]


# ------------------------------------------------------------------ noise that jumps
def telegraph(size: float, rate: float, times: Sequence[float], *, samples: int = 20_000, seed: int = 0) -> dict[str, Any]:
    """Loss of phase when the frequency of a qubit jumps between +size and -size, ``rate`` times per unit of time.

    ``exact`` is the known solution, ``mean`` and ``error`` come from random paths. ``memory`` adds up all times at which two states become easier to
    tell apart again; it is 0 without memory and appears when size is larger than rate."""
    t = _times(times)
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in (size, rate)) or type(samples) is not int or not 2 <= samples <= 1_000_000:
        raise ValidationError("size and rate are positive, samples 2 to 1,000,000")

    def exact(t):
        root = np.sqrt(complex(size**2 - rate**2))
        return (np.exp(-rate * t) * (np.cos(root * t) + rate * (t if abs(root) < 1e-9 else np.sin(root * t) / root))).real
    rng = np.random.default_rng(seed)
    phase, sign = np.zeros(samples), rng.choice([-1.0, 1.0], samples)
    wait, now, mean, error = rng.exponential(1 / rate, samples), 0.0, [], []
    for stop in t:
        left = np.full(samples, stop - now)
        while (left > 0).any():
            step = np.minimum(left, wait)
            phase += sign * size * step
            left -= step
            wait -= step
            jump = (wait <= 0) & (left > 0)
            sign[jump] *= -1
            wait[jump] = rng.exponential(1 / rate, int(jump.sum()))
        now = stop
        c = np.cos(phase)
        mean.append(c.mean())
        error.append(c.std(ddof=1) / math.sqrt(samples))
    fine = np.abs(exact(np.linspace(0, t[-1], 20_001)))
    return {"times": t, "exact": exact(t), "mean": np.array(mean), "error": np.array(error), "memory": float(np.clip(np.diff(fine), 0, None).sum()), "samples": samples}


# ------------------------------------------------------------------ process tensors
class ProcessTensor:
    """Everything a system and its hidden environment can answer to ``steps`` operations on the system.

    Stored as one matrix over (input 1, output 1, input 2, ..., final state). ``predict`` gives the final state for any operations."""

    def __init__(self, matrix: np.ndarray, size: int, steps: int):
        self.matrix, self.size, self.steps = np.asarray(matrix, complex), size, steps

    @classmethod
    def from_model(cls, unitaries: Sequence[Any], joint: Any, size: int) -> "ProcessTensor":
        """Between the operations the system and the environment evolve together with these unitaries. The last one acts after the last operation."""
        joint = np.asarray(joint, complex)
        us = [np.asarray(u, complex) for u in unitaries]
        total, k = len(joint), len(us)
        if size < 2 or total % size or joint.shape != (total, total) or any(u.shape != (total, total) or not np.allclose(u.conj().T @ u, np.eye(total), atol=1e-9) for u in us) or not us:
            raise ValidationError("give unitaries and a joint state of system and environment")
        _state(joint, total)
        if size ** (4 * k + 2) > 1 << 22:
            raise ResourceLimitExceeded("this process tensor has more than 4 million numbers")
        env = total // size
        # for every step the system is swapped with a fresh pair: what comes out is kept, a new basis state goes in
        states = {((), ()): joint.reshape(size, env, size, env)}
        for u in us:
            u = u.reshape(size, env, size, env)
            new = {}
            for (row, col), r in states.items():
                for a, b, c, d in product(range(size), repeat=4):  # outputs a (row), b (column); inputs c, d
                    e = r[a, :, b, :]
                    if np.abs(e).max() > 1e-16:
                        new[(row + (a, c), col + (b, d))] = np.einsum("imx,xy,kly->imkl", u[:, :, c], e, u.conj()[:, :, d], optimize=True)
            states = new
        dims = (size,) * (2 * k + 1)
        m = np.zeros((size ** (2 * k + 1),) * 2, complex)
        for (row, col), r in states.items():
            left = np.einsum("iaka->ik", r)
            for i, j in product(range(size), repeat=2):
                m[np.ravel_multi_index(row + (i,), dims), np.ravel_multi_index(col + (j,), dims)] += left[i, j]
        return cls(m, size, k)

    @classmethod
    def from_answers(cls, answer: Callable[[Sequence[Sequence[np.ndarray]]], np.ndarray], size: int, steps: int) -> "ProcessTensor":
        """Rebuild the process from final states only. ``answer(operations)`` returns the unnormalised final state for one Kraus operator per step."""
        if size ** (4 * steps + 2) > 1 << 22:
            raise ResourceLimitExceeded("this process tensor has more than 4 million numbers")
        states = [np.eye(size)[k].astype(complex) for k in range(size)]
        for a in range(size):
            for b in range(a + 1, size):
                states += [(np.eye(size)[a] + np.eye(size)[b]) / math.sqrt(2) + 0j, (np.eye(size)[a] + 1j * np.eye(size)[b]) / math.sqrt(2)]
        projectors = np.array([np.outer(s, s.conj()).reshape(-1) for s in states])  # size^2 independent ones
        dual = np.linalg.inv(projectors).T  # sum over i of dual[i] (x) projector[i] is the identity
        tests = [(i, j) for i in range(len(states)) for j in range(len(states))]  # measure i, send j
        d = size
        whole = np.zeros((d,) * (2 * (2 * steps + 1)), complex)  # row and column of each leg side by side
        for chosen in product(tests, repeat=steps):
            final = answer([[np.outer(states[j], states[i].conj())] for i, j in chosen])
            piece = np.ones(())
            for i, j in chosen:
                piece = np.multiply.outer(np.multiply.outer(piece, dual[i].reshape(d, d).conj()), dual[j].reshape(d, d))
            whole += np.multiply.outer(piece, final)
        legs = 2 * steps + 1
        m = whole.transpose([2 * k for k in range(legs)] + [2 * k + 1 for k in range(legs)]).reshape(d**legs, d**legs)
        return cls(m, size, steps)

    def predict(self, operations: Sequence[Sequence[Any]]) -> np.ndarray:
        """Final state for one operation per step, each a list of Kraus matrices. Its trace is the chance of the measured results."""
        if len(operations) != self.steps:
            raise ValidationError(f"give {self.steps} operations")
        d, t = self.size, self.matrix.reshape((self.size,) * (2 * (2 * self.steps + 1)))
        for op in operations:
            legs = t.ndim // 2
            ks = [np.asarray(k, complex) for k in op]
            if not ks or any(k.shape != (d, d) for k in ks):
                raise ValidationError("an operation is a list of Kraus matrices of the system")
            # K takes row index a (output of the process) to c (next input)
            t = sum(np.tensordot(np.multiply.outer(k, k.conj()), t, ([1, 0, 3, 2], [0, 1, legs, legs + 1])) for k in ks)
        return t

    def checks(self) -> dict[str, float]:
        """0 for a physical process: negative part, norm, and influence of a later operation on earlier results."""
        d, m, causal = self.size, self.matrix, 0.0
        for _ in range(self.steps):
            m = np.trace(m.reshape(len(m) // d, d, len(m) // d, d), axis1=1, axis2=3)  # forget the final state: the last input must not matter
            rest = np.trace(m.reshape(len(m) // d, d, len(m) // d, d), axis1=1, axis2=3) / d
            causal = max(causal, float(np.abs(m - np.kron(rest, np.eye(d))).max()))
            m = rest
        return {"negative": float(max(0.0, -np.linalg.eigvalsh((self.matrix + self.matrix.conj().T) / 2).min())), "norm_error": float(abs(np.trace(self.matrix) - d**self.steps)), "causal_error": causal}

    def memory(self) -> float:
        """Distance (relative entropy in bits) to the process without memory that has the same steps. 0 means that the environment forgets everything."""
        d, k = self.size, self.steps
        legs = 2 * k + 1
        t = (self.matrix / d**k).reshape((d,) * (2 * legs))
        groups = [(0,)] + [(2 * j - 1, 2 * j) for j in range(1, k + 1)]
        parts = []
        for g in groups:
            letters = list(range(2 * legs))
            for leg in range(legs):
                if leg not in g:
                    letters[legs + leg] = letters[leg]
            parts.append(np.einsum(t, letters, [*g, *(legs + x for x in g)]).reshape(d ** len(g), -1))

        def entropy(r):
            e = np.linalg.eigvalsh((r + r.conj().T) / 2)
            e = e[e > 1e-15]
            return float(-(e * np.log2(e)).sum())
        return max(0.0, sum(map(entropy, parts)) - entropy(self.matrix / d**k))


# ------------------------------------------------------------------ control
def crab(drift: Any, control: Any, start: Any, goal: Any, time: float, *, waves: int = 3, restarts: int = 4, steps: int = 100, guess: float = 0.0, seed: int = 0) -> dict[str, Any]:
    """Pulse f(t) in H = drift + f(t) control that brings ``start`` to ``goal``: a sum of a few waves with random frequencies (CRAB), found without gradients."""
    from scipy.optimize import minimize
    drift, control = _hermitian(drift, "the drift"), _hermitian(control, "the control")
    a, b = (np.asarray(x, complex) / np.linalg.norm(x) for x in (start, goal))
    if drift.shape != control.shape or a.shape != (len(drift),) or b.shape != a.shape or not time > 0 or not 1 <= waves <= 20 or not 1 <= restarts <= 100 or not 10 <= steps <= 5000:
        raise ValidationError("give matrices and states of one size, a positive time, 1 to 20 waves, 1 to 100 restarts and 10 to 5000 steps")
    t, dt = (np.arange(steps) + 0.5) * time / steps, time / steps
    envelope, rng = np.sin(np.pi * t / time), np.random.default_rng(seed)

    def fidelity(pulse):
        e, v = np.linalg.eigh(drift[None] + pulse[:, None, None] * control[None])
        us, x = (v * np.exp(-1j * e * dt)[:, None, :]) @ v.conj().transpose(0, 2, 1), a
        for u in us:
            x = u @ x
        return float(abs(np.vdot(b, x)) ** 2)
    best = {"fidelity": fidelity(np.full(steps, guess)), "pulse": np.full(steps, guess), "frequencies": np.zeros(0)}
    calls, tried = 1, []
    for _ in range(restarts):
        w = 2 * np.pi * (np.arange(1, waves + 1) + rng.uniform(-0.5, 0.5, waves)) / time
        basis = np.concatenate([np.cos(np.outer(w, t)), np.sin(np.outer(w, t))]) * envelope
        scale = np.linalg.norm(drift, 2) + 1 / time
        r = minimize(lambda x: 1 - fidelity(guess + scale * (x @ basis)), rng.normal(0, 0.5, 2 * waves), method="Nelder-Mead", options={"maxfev": 250 * waves, "xatol": 1e-6, "fatol": 1e-10})
        calls += r.nfev
        tried.append(1 - float(r.fun))
        if tried[-1] > best["fidelity"]:
            best = {"fidelity": tried[-1], "pulse": guess + scale * (r.x @ basis), "frequencies": w}
    return {**best, "times": t, "tried": tried, "calls": calls, "check": fidelity(best["pulse"])}


__all__ = ["checks", "lindblad_study", "DrudeBath", "hierarchy", "converged_hierarchy", "redfield", "dimer", "telegraph", "ProcessTensor", "crab"]
