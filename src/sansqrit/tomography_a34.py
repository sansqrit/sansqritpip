"""Learning states, operations and whole gate sets from measured counts, with fewer measurements where that is possible.

Every function takes the true state or operation, draws counts from it and returns what somebody who sees only the counts would conclude.
``shots`` always counts single measurements, so methods can be compared at equal cost. Qubit 0 is the last letter of a Pauli word and the least
significant bit of a state. All methods are for a few qubits.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from itertools import product
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.information import density, kraus_to_choi

_P = {"I": np.eye(2, dtype=complex), "X": np.array([[0, 1], [1, 0]], complex), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0 + 0j, -1])}


@lru_cache(maxsize=4096)
def word_matrix(word: str) -> np.ndarray:
    if not word or len(word) > 6 or set(word) - set("IXYZ"):
        raise ValidationError("a word has 1 to 6 letters I, X, Y, Z")
    m = np.eye(1)
    for a in word:
        m = np.kron(m, _P[a])
    return m


def _words(n: int) -> list[str]:
    return ["".join(w) for w in product("IXYZ", repeat=n)]


def _qubits(d: int, limit: int) -> int:
    n = d.bit_length() - 1
    if 1 << n != d or not 1 <= n <= limit:
        raise ResourceLimitExceeded(f"1 to {limit} qubits are possible here")
    return n


def _means(rho: np.ndarray, words: Sequence[str], shots: int, rng) -> np.ndarray:
    """Mean of every word from its own ``shots`` results."""
    true = np.array([np.sum(word_matrix(w).T * rho).real for w in words])
    return 2 * rng.binomial(shots, np.clip((1 + true) / 2, 0, 1)) / shots - 1


def nearest_state(m: np.ndarray) -> np.ndarray:
    """The density matrix with the smallest distance to a Hermitian matrix."""
    w, v = np.linalg.eigh((m + m.conj().T) / 2)
    u = np.sort(w)[::-1]
    c = np.cumsum(u) - 1
    k = np.nonzero(u - c / np.arange(1, len(u) + 1) > 0)[0][-1]
    w = np.maximum(w - c[k] / (k + 1), 0)
    return (v * w) @ v.conj().T


def _fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    w, v = np.linalg.eigh(rho)
    r = (v * np.sqrt(np.maximum(w, 0))) @ v.conj().T
    return float(min(1.0, np.sqrt(np.maximum(np.linalg.eigvalsh(r @ sigma @ r), 0)).sum() ** 2))


# ------------------------------------------------------------------ states
def few_settings(state: Any, settings: int, shots: int, *, steps: int = 400, seed: int = 0) -> dict[str, Any]:
    """Learn a state of low rank from the means of a random selection of Pauli words (compressed sensing).

    Finds the density matrix that fits best; that it must be a state fills the gaps. ``plain`` sets the missing means to zero instead."""
    rho = density(state)
    n, d = _qubits(len(rho), 5), len(rho)
    if not 1 <= settings < 4**n or shots < settings:
        raise ValidationError("fewer settings than Pauli words and at least one shot per setting are needed")
    rng = np.random.default_rng(seed)
    words = [_words(n)[k] for k in 1 + rng.choice(4**n - 1, settings, replace=False)]
    y = _means(rho, words, shots // settings, rng)
    p = np.array([word_matrix(w) for w in words]).reshape(settings, -1)
    plain = nearest_state((np.eye(d) + (y @ p).reshape(d, d)) / d)
    x = old = plain
    t = 1.0
    for _ in range(steps):  # fast gradient steps, each followed by the nearest state
        r = (p.conj() @ x.reshape(-1)).real - y
        new = nearest_state(x - (r @ p).reshape(d, d) / d)
        s = (1 + math.sqrt(1 + 4 * t * t)) / 2
        x, change = new + (t - 1) / s * (new - old), np.linalg.norm(new - old)
        old, t = new, s
        if change < 1e-9:
            break
    return {"state": old, "plain": plain, "fidelity": _fidelity(rho, old), "plain_fidelity": _fidelity(rho, plain), "settings": settings, "all_settings": 4**n - 1, "shots": shots // settings * settings}


def _most_likely(effects: np.ndarray, counts: np.ndarray, d: int, steps: int = 5000) -> np.ndarray:
    """State that makes the counts most likely, by accelerated projected gradients.

    Stops when no state can raise the logarithm of the likelihood by more than 0.001: by convexity the possible gain is at most the number
    of counts times the largest eigenvalue of the sum of f/p times the effects, minus 1."""
    f = counts / counts.sum()
    flat = effects.reshape(len(effects), -1)
    use = f > 0

    def value(r):
        p = (flat.conj() @ r.reshape(-1)).real
        return np.inf if (p[use] <= 0).any() else -float(f[use] @ np.log(p[use]))
    x = old = np.eye(d, dtype=complex) / d
    best, step, t = value(x), 1.0, 1.0
    for k in range(steps):
        if k % 10 == 9:
            p = np.maximum((flat.conj() @ old.reshape(-1)).real, 1e-15)
            if counts.sum() * (np.linalg.eigvalsh(((f / p) @ flat).reshape(d, d))[-1] - 1) < 1e-3:
                break
        p = np.maximum((flat.conj() @ x.reshape(-1)).real, 1e-15)
        g = -((f / p) @ flat).reshape(d, d)
        now = value(x)
        while True:
            new = nearest_state(x - step * g)
            move = new - x
            if value(new) <= now + np.sum(g.conj() * move).real + np.sum(abs(move) ** 2) / (2 * step) + 1e-15:
                break
            step /= 2
            if step < 1e-14:
                return old
        v = value(new)
        if v > best + 1e-14:  # restart the acceleration
            x, t = old, 1.0
            if step < 1e-12:
                break
            step /= 2
            continue
        change = np.linalg.norm(new - old)
        s = (1 + math.sqrt(1 + 4 * t * t)) / 2
        x = new + (t - 1) / s * (new - old)
        if value(x) == np.inf:
            x = new
        old, best, t, step = new, min(best, v), s, step * 1.3
        if change < 1e-10:
            break
    return old


def _bases(n: int, turn: np.ndarray) -> np.ndarray:
    """Projectors of all 3^n product directions, turned by a unitary."""
    ways = {a: np.linalg.eigh(_P[a])[1][:, ::-1] for a in "XYZ"}
    out = []
    for w in product("XYZ", repeat=n):
        u = np.eye(1)
        for a in w:
            u = np.kron(u, ways[a])
        u = turn @ u
        out.append([np.outer(u[:, k], u[:, k].conj()) for k in range(1 << n)])
    return np.array(out)


def adaptive_tomography(state: Any, shots: int, *, first: float = 0.5, seed: int = 0) -> dict[str, Any]:
    """Half of the shots give a first estimate; the rest are measured in directions turned to its eigenvectors. ``fixed`` spends all shots in the usual directions.

    For almost pure states the error then falls like 1/shots instead of 1/sqrt(shots)."""
    rho = density(state)
    n, d = _qubits(len(rho), 2), len(rho)
    ways = 3**n
    if shots < 20 * ways or not 0 < first < 1:
        raise ValidationError(f"at least {20 * ways} shots are needed")
    rng = np.random.default_rng(seed)

    def draw(e, total):
        p = np.maximum(np.einsum("abij,ji->ab", e, rho).real, 0)
        return np.array([rng.multinomial(total // ways, q / q.sum()) for q in p])
    plain = _bases(n, np.eye(d))
    a = draw(plain, int(shots * first))
    one = _most_likely(plain.reshape(-1, d, d), a.ravel(), d)
    turned = _bases(n, np.linalg.eigh(one)[1][:, ::-1])
    b = draw(turned, shots - int(shots * first))
    two = _most_likely(np.concatenate([plain, turned]).reshape(-1, d, d), np.concatenate([a.ravel(), b.ravel()]), d)
    fixed = _most_likely(plain.reshape(-1, d, d), draw(plain, shots).ravel(), d)
    return {"state": two, "fixed": fixed, "infidelity": 1 - _fidelity(rho, two), "fixed_infidelity": 1 - _fidelity(rho, fixed), "shots": shots, "settings": 2 * ways, "fixed_settings": ways}


def direct_fidelity(target: Any, state: Any, *, error: float = 0.05, risk: float = 0.1, seed: int = 0) -> dict[str, Any]:
    """Fidelity with a pure target without learning the state: a few Pauli words are drawn, the more important for the target the more often.

    The result is further than ``2 error`` from the truth with a chance of at most ``2 risk``, for every state (Flammia and Liu 2011)."""
    v = np.asarray(target, complex)
    rho, goal = density(state), density(v)
    n, d = _qubits(len(rho), 6), len(rho)
    if v.ndim != 1 or goal.shape != rho.shape or not 0 < error < 1 or not 0 < risk < 1:
        raise ValidationError("a pure target of the same size and error and risk between 0 and 1 are needed")
    rng, words = np.random.default_rng(seed), _words(n)
    chi = np.array([np.sum(word_matrix(w).T * goal).real for w in words])
    p = chi**2 / d
    draws = math.ceil(1 / (error**2 * risk))
    picked, times = np.unique(rng.choice(len(words), draws, p=p / p.sum()), return_counts=True)
    total, used = 0.0, 0
    for k, m in zip(picked, times):
        each = math.ceil(2 / (chi[k] ** 2 * draws * error**2) * math.log(2 / risk))
        used += each * int(m)
        mean = np.sum(word_matrix(words[k]).T * rho).real
        total += np.sum(2 * rng.binomial(each, min(1.0, max(0.0, (1 + mean) / 2)), size=m) / each - 1) / chi[k]
    return {"fidelity": float(total / draws), "within": 2 * error, "risk": 2 * risk, "shots": used, "settings": len(picked), "all_settings": 4**n - 1, "exact": float(np.vdot(v, rho @ v).real)}


# ------------------------------------------------------------------ many averages at once
def random_settings(n: int, count: int, *, seed: int = 0) -> list[str]:
    return ["".join(w) for w in np.random.default_rng(seed).choice(list("XYZ"), (count, n))]


def _hits(setting: str, word: str) -> bool:
    return all(b in ("I", a) for a, b in zip(setting, word))


def chosen_settings(words: Sequence[str], count: int, *, eta: float = 0.9) -> list[str]:
    """Measurement directions chosen one letter at a time so that all wanted words are seen often (derandomized classical shadows).

    Every choice keeps the bound on the largest error at least as small as the average over random directions."""
    if not words or count < 1 or len({len(w) for w in words}) != 1 or any(set(w) - set("IXYZ") for w in words) or not 0 < eta < 2:
        raise ValidationError("words of equal length and a positive number of settings are needed")
    letters = np.array([[" XYZ".index(c) if c != "I" else 0 for c in w] for w in words])
    n, nu = letters.shape[1], 1 - math.exp(-eta / 2)
    seen, out = np.zeros(len(words)), []
    for _ in range(count):
        alive, left, setting = np.ones(len(words), bool), (letters > 0).sum(axis=1), ""
        base = np.exp(-eta / 2 * (seen - seen.min()))
        for q in range(n):
            cost = []
            for a in (1, 2, 3):
                ok = alive & ((letters[:, q] == 0) | (letters[:, q] == a))
                cost.append(float(base @ (1 - nu * ok * 3.0 ** -(left - (letters[:, q] > 0)))))
            a = int(np.argmin(cost)) + 1
            alive &= (letters[:, q] == 0) | (letters[:, q] == a)
            left -= letters[:, q] > 0
            setting += " XYZ"[a]
        seen += alive
        out.append(setting)
    return out


def averages_from_settings(state: Any, words: Sequence[str], settings: Sequence[str], *, seed: int = 0) -> dict[str, Any]:
    """Every setting is measured once; the mean of a word uses all settings that contain it. A word that never occurs has no value (``None``). ``errors`` are standard errors; they are never 0, even if all results agree."""
    v = np.asarray(state, complex)
    n = _qubits(len(v), 12)
    if v.ndim != 1 or abs(np.linalg.norm(v) - 1) > 1e-9 or any(len(w) != n for w in [*words, *settings]):
        raise ValidationError("a normalized vector and words of its size are needed")
    rng, turns = np.random.default_rng(seed), {"X": np.array([[1, 1], [1, -1]]) / math.sqrt(2), "Y": np.array([[1, -1j], [1, 1j]]) / math.sqrt(2), "Z": np.eye(2)}
    total, times = np.zeros(len(words)), np.zeros(len(words), int)
    masks = [sum(1 << (n - 1 - q) for q, c in enumerate(w) if c != "I") for w in words]
    for s in sorted(set(settings)):
        t = v.reshape((2,) * n)
        for q, a in enumerate(s):
            t = np.moveaxis(np.tensordot(turns[a], t, axes=(1, q)), 0, q)
        p = abs(t.ravel()) ** 2
        got = rng.choice(1 << n, settings.count(s), p=p / p.sum())
        for k, w in enumerate(words):
            if _hits(s, w):
                total[k] += sum(1 - 2 * ((int(g) & masks[k]).bit_count() & 1) for g in got)
                times[k] += len(got)
    return {"means": [float(a / b) if b else None for a, b in zip(total, times)], "errors": [2 * math.sqrt((h := (b + a) / 2 + 1) * (b + 2 - h) / b) / (b + 2) if b else None for a, b in zip(total.tolist(), times.tolist())], "times": times.tolist(), "shots": len(settings)}


# ------------------------------------------------------------------ operations
def _transfer(kraus: Sequence[np.ndarray], n: int) -> np.ndarray:
    """Pauli transfer matrix."""
    ps = [word_matrix(w) for w in _words(n)]
    images = [sum(k @ b @ k.conj().T for k in kraus) for b in ps]
    return np.array([[np.sum(a.T * m).real / 2**n for m in images] for a in ps])


def _choi(r: np.ndarray, n: int) -> np.ndarray:
    """Choi matrix (output index fastest) from a transfer matrix."""
    ps = [word_matrix(w) for w in _words(n)]
    return sum(r[a, b] * np.kron(ps[b].T, ps[a]) for a in range(4**n) for b in range(4**n) if r[a, b]) / 2**n


def nearest_channel(choi: np.ndarray, *, steps: int = 2000) -> np.ndarray:
    """The closest completely positive map that keeps the trace, by Dykstra's alternating projections."""
    d = int(round(math.sqrt(len(choi))))
    x, p = np.array(choi, complex), np.zeros_like(choi, dtype=complex)

    def keeps_trace(m):
        t = np.trace(m.reshape(d, d, d, d), axis1=1, axis2=3)
        return m + np.kron(np.eye(d) - t, np.eye(d)) / d
    for _ in range(steps):
        w, v = np.linalg.eigh((x + p + (x + p).conj().T) / 2)
        y = (v * np.maximum(w, 0)) @ v.conj().T
        p = x + p - y
        new = keeps_trace(y)
        if np.linalg.norm(new - x) < 1e-10:
            x = new
            break
        x = new
    # end inside the valid set: mix with the channel that forgets everything
    low = np.linalg.eigvalsh(x)[0]
    return x if low >= 0 else (x - low * d * np.eye(d * d) / d) / (1 - low * d)


def process_tomography(kraus: Sequence[Any], *, target: Any = None, shots: int = 100_000, repeats: int = 100, seed: int = 0) -> dict[str, Any]:
    """Learn an operation on one or two qubits from 4^n prepared states and 3^n directions. Preparation and measurement are assumed to be perfect.

    ``interval`` is a 95% range of the process fidelity with ``target`` from repeating the experiment with the estimate."""
    ks = [np.asarray(k, complex) for k in kraus]
    true = kraus_to_choi(ks)
    n = _qubits(len(ks[0]), 2)
    d, words = 2**n, _words(n)
    singles = [np.array([1, 0]), np.array([0, 1]), np.array([1, 1]) / math.sqrt(2), np.array([1, 1j]) / math.sqrt(2)]
    states = []
    for pick in product(singles, repeat=n):
        v = np.eye(1)
        for s in pick:
            v = np.kron(v, s.reshape(-1, 1))
        states.append(v @ v.conj().T)
    prepared = np.array([[np.sum(word_matrix(w).T * s).real for s in states] for w in words])
    each = shots // (4**n * 3**n)
    if each < 1:
        raise ValidationError(f"at least {4**n * 3**n} shots are needed")
    bases, rng, back = _bases(n, np.eye(d)), np.random.default_rng(seed), np.linalg.inv(prepared)
    ways = ["".join(w) for w in product("XYZ", repeat=n)]
    signs = np.array([[[np.sum(word_matrix(w).T * e).real if _hits(s, w) else 0.0 for e in b] for b, s in zip(bases, ways)] for w in words])
    share = np.array([sum(_hits(s, w) for s in ways) for w in words])

    def experiment(choi):
        c = choi.reshape(d, d, d, d)
        out = np.array([np.einsum("ij,iajb->ab", s, c) for s in states])
        p = np.maximum(np.einsum("sab,kmba->skm", out, bases).real, 0)
        f = np.array([[rng.multinomial(each, q / q.sum()) / each for q in row] for row in p])
        means = np.einsum("wkm,skm->ws", signs, f) / share[:, None]
        return nearest_channel(_choi(means @ back, n), steps=300)
    got = experiment(true)
    goal = None if target is None else kraus_to_choi([np.asarray(target, complex)])
    out: dict[str, Any] = {"choi": got, "distance": float(np.abs(np.linalg.eigvalsh(got - true)).sum() / (2 * d)), "shots": each * 4**n * 3**n, "settings": 4**n * 3**n}
    if goal is not None:
        f = lambda c: float(np.sum(goal.conj() * c).real / d**2)
        again = np.array([f(experiment(got)) for _ in range(repeats)])
        out |= {"process_fidelity": f(got), "exact": f(true), "interval": (max(0.0, 2 * f(got) - float(np.quantile(again, 0.975))), min(1.0, 2 * f(got) - float(np.quantile(again, 0.025))))}
    return out


class GateSet:
    """One-qubit gates as 4x4 Pauli transfer matrices, a start state and the effect "1"."""

    def __init__(self, gates: Mapping[str, Any], start: Any, effect: Any):
        self.gates = {k: np.asarray(g, float) for k, g in gates.items()}
        self.start, self.effect = np.asarray(start, float), np.asarray(effect, float)
        if any(g.shape != (4, 4) or not np.allclose(g[0], [1, 0, 0, 0]) for g in self.gates.values()) or self.start.shape != (4,) or self.effect.shape != (4,) or abs(self.start[0] - 1) > 1e-12:
            raise ValidationError("gates are 4x4 matrices that keep the trace, start and effect have four numbers")

    @classmethod
    def of(cls, kraus: Mapping[str, Sequence[Any]], *, wrong_start: float = 0.0, reads_1_for_0: float = 0.0, reads_0_for_1: float = 0.0) -> "GateSet":
        """From Kraus operators, a start state that is |1> with a chance, and reading errors."""
        return cls({k: _transfer([np.asarray(x, complex) for x in v], 1) for k, v in kraus.items()}, [1, 0, 0, 1 - 2 * wrong_start], [(1 + reads_1_for_0 - reads_0_for_1) / 2, 0, 0, -(1 - reads_1_for_0 - reads_0_for_1) / 2])

    def chance(self, sequence: Sequence[str]) -> float:
        """Chance to read 1 after the gates, first one first."""
        v = self.start
        for g in sequence:
            v = self.gates[g] @ v
        return float(self.effect @ v)

    def changed(self, m: np.ndarray) -> "GateSet":
        """Another description of the same experiment."""
        i = np.linalg.inv(m)
        return GateSet({k: m @ g @ i for k, g in self.gates.items()}, m @ self.start, self.effect @ i)


def gate_set_tomography(device: GateSet, ideal: GateSet, *, fiducials: Sequence[Sequence[str]] | None = None, germs: Sequence[Sequence[str]] | None = None, depths: Sequence[int] = (1, 2, 4, 8, 16), shots: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Learn gates, start state and reading together, so that no part has to be trusted. For one qubit.

    The defaults need gates named "X" and "Y" near quarter turns. ``ideal`` only chooses among descriptions that no experiment can tell apart.
    ``shots`` are per sequence. ``fit`` near 1 means that the model explains the counts."""
    names = list(ideal.gates)
    if set(names) != set(device.gates) or not depths or shots < 10:
        raise ValidationError("the same gate names, at least one depth and 10 shots are needed")
    if fiducials is None or germs is None:
        if not {"X", "Y"} <= set(names):
            raise ValidationError("give fiducials and germs, or gates X and Y")
        fiducials = fiducials or [(), ("X",), ("Y",), ("X", "X"), ("X", "X", "X"), ("Y", "Y", "Y")]
        germs = germs or [(g,) for g in names] + [("X", "Y"), ("X", "X", "Y")]
    sequences = dict.fromkeys((*a, *b) for a in fiducials for b in fiducials)
    sequences |= dict.fromkeys((*a, g, *b) for a in fiducials for b in fiducials for g in names)
    sequences |= dict.fromkeys((*a, *(tuple(g) * k), *b) for a in fiducials for b in fiducials for g in germs for k in depths)
    seqs, rng = list(sequences), np.random.default_rng(seed)
    counts = np.array([rng.binomial(shots, min(1.0, max(0.0, device.chance(s)))) for s in seqs])
    freq = {s: c / shots for s, c in zip(seqs, counts)}
    # linear start: gates seen through the prepared and measured sequences, truncated to four dimensions
    look = lambda mid: np.array([[freq[(*b, *mid, *a)] for b in fiducials] for a in fiducials])
    u, s, vt = np.linalg.svd(look(()))
    if s[3] < 1e-3:
        raise ValidationError("the fiducial sequences do not tell four directions apart")
    left, right = u[:, :4].T, vt[:4].T
    inv = np.linalg.inv(left @ look(()) @ right)
    raw = {g: inv @ left @ look((g,)) @ right for g in names}
    first = inv @ left @ look(())[:, 0]  # the first fiducial is empty
    last = look(())[0] @ right
    if tuple(fiducials[0]) != ():
        raise ValidationError("the first fiducial has to be empty")
    # move to the description next to the ideal one
    prep = np.array([np.linalg.multi_dot([np.eye(4), np.eye(4), *[ideal.gates[g] for g in reversed(f)], ideal.start.reshape(4, 1)]).ravel() for f in fiducials]).T
    m = prep @ right
    i = np.linalg.inv(m)
    raw, first, last = {g: m @ x @ i for g, x in raw.items()}, m @ first, last @ i

    def unpack(x):
        gates = {g: np.vstack([[1, 0, 0, 0], x[12 * k:12 * k + 12].reshape(3, 4)]) for k, g in enumerate(names)}
        o = 12 * len(names)
        return gates, np.r_[1, x[o:o + 3]], x[o + 3:o + 7]
    x0 = np.concatenate([*(raw[g][1:].ravel() for g in names), first[1:], last])
    y = counts / shots

    def chances(x, some):
        gates, start, effect = unpack(x)
        cache: dict = {(): start}
        out = np.empty(len(some))
        for j, seq in enumerate(some):
            k = len(seq)
            while seq[:k] not in cache:
                k -= 1
            v = cache[seq[:k]]
            for t in range(k, len(seq)):
                v = gates[seq[t]] @ v
                cache[seq[:t + 1]] = v
            out[j] = effect @ v
        return out
    longest = max(map(len, seqs))
    for limit in sorted({min(2 + 2 * max(map(len, fiducials)) + 3 * k, longest) for k in depths}):  # longer and longer, so that every turn is counted right
        some = [k for k, q in enumerate(seqs) if len(q) <= limit]
        part, z = [seqs[k] for k in some], y[some]
        width = np.sqrt(np.maximum(z * (1 - z), 0.5 / shots) / shots)
        fit = least_squares(lambda x: np.r_[(chances(x, part) - z) / width, 1e-4 * (x - x0)], x0, method="trf", x_scale=1.0, max_nfev=60)
        x0 = fit.x
    p = np.clip(chances(x0, seqs), 1e-6, 1 - 1e-6)
    jac = fit.jac[:len(part)]
    cov = np.linalg.pinv(jac.T @ jac, rcond=1e-10)
    free = np.linalg.matrix_rank(jac, tol=np.linalg.svd(jac, compute_uv=False)[0] * 1e-6)
    gates, start, effect = unpack(x0)
    found = GateSet(gates, start, effect)

    def distance(q):
        m = np.vstack([[1, 0, 0, 0], np.asarray(q).reshape(3, 4)])
        if abs(np.linalg.det(m)) < 1e-3:
            return np.full(16 * len(names) + 8, 1e3)
        c = found.changed(m)
        return np.concatenate([*((c.gates[g] - ideal.gates[g]).ravel() for g in names), 0.1 * (c.start - ideal.start), 0.1 * (c.effect - ideal.effect)])
    best = least_squares(distance, np.eye(4)[1:].ravel())
    found = found.changed(np.vstack([[1, 0, 0, 0], best.x.reshape(3, 4)]))

    def predict(sequence: Sequence[str]) -> tuple[float, float]:
        """Chance to read 1 and its standard error, for any sequence. Independent of the description."""
        q = tuple(sequence)
        base = chances(x0, [q])[0]
        grad = np.array([(chances(x0 + 1e-6 * e, [q])[0] - base) / 1e-6 for e in np.eye(len(x0))])
        return float(base), float(math.sqrt(max(grad @ cov @ grad, 0)))
    return {"gates": found.gates, "gate_set": found, "predict": predict, "fit": float(np.sum((y - p) ** 2 / (p * (1 - p) / shots)) / max(len(seqs) - free, 1)), "sequences": len(seqs), "shots": shots * len(seqs),
            "fidelity": {g: float(np.trace(ideal.gates[g].T @ found.gates[g]) / 4) for g in names}, "longest": longest}


def with_bootstrap(function: Callable[[np.ndarray], float], state: Any, shots: int, *, repeats: int = 200, seed: int = 0) -> dict[str, Any]:
    """Any number that depends on a state of one or two qubits, estimated from counts: most likely state, then repetitions with that state for the 95% range."""
    rho = density(state)
    n, d = _qubits(len(rho), 2), len(rho)
    e, ways, rng = _bases(n, np.eye(d)), 3**n, np.random.default_rng(seed)
    if shots < 20 * ways:
        raise ValidationError(f"at least {20 * ways} shots are needed")

    def once(r):
        p = np.maximum(np.einsum("abij,ji->ab", e, r).real, 0)
        c = np.array([rng.multinomial(shots // ways, q / q.sum()) for q in p])
        return _most_likely(e.reshape(-1, d, d), c.ravel(), d, steps=300)
    got = once(rho)
    value = float(function(got))
    again = np.array([float(function(once(got))) for _ in range(repeats)])
    low, high = np.quantile(again, [0.025, 0.975])
    return {"value": value, "interval": (float(2 * value - high), float(2 * value - low)), "exact": float(function(rho)), "shift": float(again.mean() - value), "shots": shots // ways * ways, "state": got}



def error_radius(method: Callable[[np.ndarray, int], np.ndarray], estimate: Any, *, repeats: int = 40, seed: int = 0) -> dict[str, float]:
    """Uncertainty of any method that learns a state: it is applied again to its own estimate, with new counts. ``method(state, seed)`` returns the estimated state,
    for example ``lambda s, k: few_settings(s, 40, 10000, seed=k)["state"]``. In 95% of the repetitions the trace distance was at most ``radius``. Errors that the method makes for every state of this kind are included, wrong assumptions are not."""
    if repeats < 20:
        raise ValidationError("at least 20 repetitions")
    rho = np.asarray(estimate, complex)
    far = [float(np.abs(np.linalg.eigvalsh(np.asarray(method(rho, seed + 1 + k)) - rho)).sum() / 2) for k in range(repeats)]
    return {"radius": float(np.quantile(far, 0.95)), "mean": float(np.mean(far)), "repeats": repeats}


__all__ = ["word_matrix", "nearest_state", "few_settings", "adaptive_tomography", "direct_fidelity", "random_settings", "chosen_settings", "averages_from_settings", "nearest_channel", "process_tomography", "GateSet", "gate_set_tomography", "with_bootstrap", "error_radius"]
