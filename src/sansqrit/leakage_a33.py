"""Errors that a list of independent qubit errors does not describe: extra levels, neighbours, small systematic rotations.

* ``Transmons``  coupled oscillators with 3 or more levels: unwanted ZZ coupling, exact and from the usual formula; population that leaks out
* ``spectator_phase``  what neighbours do to an idle qubit, and which echo pulses remove it
* ``CorrelatedNoise``  Pauli errors that hit several qubits at once, with exact correlations
* ``coherent_memory``, ``leaky_memory``, ``crosstalk_memory``  the same errors inside error correction, for decoders that know about them and decoders that do not

All numbers are given by the caller. Nothing here is a calibration of a real device.
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .qec_a22 import CSSCode, DetectorModel, OSDDecoder, UnionFindDecoder, phenomenological_model, wilson


# ------------------------------------------------------------------ more than two levels
@dataclass(frozen=True)
class Transmons:
    """Oscillators with ``frequencies`` and ``anharmonicities`` (negative for transmons) as angular frequencies, and exchange ``couplings`` {(a, b): J}."""

    frequencies: tuple[float, ...]
    anharmonicities: tuple[float, ...]
    couplings: Mapping[tuple[int, int], float]
    levels: int = 3

    def __post_init__(self):
        n = len(self.frequencies)
        if n < 1 or len(self.anharmonicities) != n or type(self.levels) is not int or not 3 <= self.levels <= 8 or any(not math.isfinite(x) for x in (*self.frequencies, *self.anharmonicities, *self.couplings.values())):
            raise ValidationError("give a frequency and an anharmonicity for each transmon and 3 to 8 levels")
        if any(len(k) != 2 or k[0] == k[1] or not all(type(q) is int and 0 <= q < n for q in k) for k in self.couplings):
            raise ValidationError("a coupling joins two different transmons")
        if self.levels**n > 1300:
            raise ResourceLimitExceeded("at most 1300 levels together")

    def operator(self, q: int, m: np.ndarray) -> np.ndarray:
        """A matrix of one transmon in the space of all; transmon 0 changes slowest."""
        n, d = len(self.frequencies), self.levels
        return np.kron(np.kron(np.eye(d**q), m), np.eye(d ** (n - q - 1)))

    def hamiltonian(self) -> np.ndarray:
        d = self.levels
        a, k = np.diag(np.sqrt(np.arange(1, d)), 1), np.arange(d)
        h = sum(self.operator(q, np.diag(w * k + s / 2 * k * (k - 1))) for q, (w, s) in enumerate(zip(self.frequencies, self.anharmonicities)))
        for (p, q), j in self.couplings.items():
            x = self.operator(p, a) @ self.operator(q, a.T)
            h = h + j * (x + x.T)
        return h

    def zz(self, a: int = 0, b: int = 1) -> float:
        """Shift of the frequency of a when b is excited, all others at rest, from the exact energies. States are followed by their largest overlap."""
        e, v = np.linalg.eigh(self.hamiltonian())
        n, d = len(self.frequencies), self.levels
        found = []
        for bits in ((0, 0), (1, 0), (0, 1), (1, 1)):
            at = sum(x * d ** (n - 1 - q) for x, q in zip(bits, (a, b)))
            k = int(np.argmax(np.abs(v[at])))
            if abs(v[at, k]) ** 2 <= 0.5:
                raise ValidationError("the levels are mixed too strongly to be named; this pair is near a resonance")
            found.append(e[k])
        return float(found[3] - found[1] - found[2] + found[0])

    def zz_formula(self, a: int = 0, b: int = 1) -> float:
        """The usual second-order formula for two transmons. It fails near resonances with the third level."""
        j = self.couplings.get((a, b), self.couplings.get((b, a), 0.0))
        gap = self.frequencies[a] - self.frequencies[b]
        return 2 * j * j * (1 / (gap - self.anharmonicities[b]) - 1 / (gap + self.anharmonicities[a]))


def leakage_run(anharmonicity: float, duration: float, *, pulses: int = 10, drag: float = 0.0, levels: int = 5, steps: int = 400) -> dict[str, Any]:
    """Repeat a pi pulse of a transmon and watch the population above the two qubit levels after every pulse.

    The pulse is a raised cosine at the frequency of the qubit; ``drag`` = 1 adds the derivative on the other quadrature, divided by the anharmonicity.
    That lowers leakage; the small phase error it causes is not corrected here. Model: one transmon, no relaxation, fast terms left out."""
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (anharmonicity, duration, drag)) or not duration > 0 or anharmonicity == 0 or not 3 <= levels <= 10 or not 1 <= pulses <= 10_000 or not 20 <= steps <= 20_000:
        raise ValidationError("give a positive duration, an anharmonicity, 3 to 10 levels, 1 to 10,000 pulses and 20 to 20,000 steps")
    k = np.arange(levels)
    a = np.diag(np.sqrt(np.arange(1, levels)), 1)
    x, y, own = (a + a.T) / 2, (a - a.T) / 2j, np.diag(anharmonicity / 2 * k * (k - 1)).astype(complex)
    t, dt = (np.arange(steps) + 0.5) * duration / steps, duration / steps
    size = math.pi / duration * (1 - np.cos(2 * np.pi * t / duration))
    slope = 2 * math.pi**2 / duration**2 * np.sin(2 * np.pi * t / duration)
    u = np.eye(levels, dtype=complex)
    for w, s in zip(size, slope):
        h = own + w * x - drag * s / anharmonicity * y
        e, v = np.linalg.eigh(h)
        u = (v * np.exp(-1j * e * dt)) @ v.conj().T @ u
    state, leaked = np.eye(levels, dtype=complex)[0], []
    for _ in range(pulses):
        state = u @ state
        leaked.append(float((np.abs(state[2:]) ** 2).sum()))
    return {"leaked": leaked, "per_pulse": float((np.abs(u[2:, :2]) ** 2).sum() / 2), "back": float((np.abs(u[:2, 2:]) ** 2).sum() / 2), "pulse": u, "levels": levels, "norm_error": float(abs(np.linalg.norm(state) - 1)),
            "assumptions": ["one transmon in the frame of its drive", "no relaxation", "terms at twice the frequency are left out", f"{levels} levels"]}


# ------------------------------------------------------------------ neighbours of an idle qubit
def spectator_phase(zz: Sequence[float], time: float, *, neighbours: str | Sequence[complex] = "plus", echo: str = "none") -> dict[str, Any]:
    """Coherence of an idle qubit after ``time`` when neighbour k shifts its frequency by ``zz[k]`` if it is excited (H = sum zz/4 Z Z).

    ``neighbours``: "ground", "excited" or "plus". ``echo``: "none", "together" (all qubits flipped halfway and at the end: the shift stays) or "alone"
    (only this qubit is flipped: it goes away). Returns the exact complex coherence and that from a full simulation."""
    zz = [float(z) for z in zz]
    if not zz or len(zz) > 10 or not all(map(math.isfinite, (*zz, time))) or time < 0 or neighbours not in ("ground", "excited", "plus") or echo not in ("none", "together", "alone"):
        raise ValidationError("give 1 to 10 shifts, a time, neighbours ground, excited or plus, and echo none, together or alone")
    n = len(zz)
    effective = 0.0 if echo == "alone" else time
    phases = [z * effective / 2 for z in zz]
    exact = np.prod([{"ground": np.exp(-1j * p), "excited": np.exp(1j * p), "plus": complex(math.cos(p))}[neighbours] for p in phases])
    # the whole state: qubit 0 idle in |+>, the others as asked
    one = {"ground": np.array([1, 0]), "excited": np.array([0, 1]), "plus": np.array([1, 1]) / math.sqrt(2)}[neighbours].astype(complex)
    state = np.array([1, 1], complex) / math.sqrt(2)
    for _ in range(n):
        state = np.kron(state, one)
    bits = 1 - 2 * (np.arange(2 ** (n + 1))[:, None] >> np.arange(n, -1, -1) & 1)
    energy = (bits[:, :1] * bits[:, 1:] * np.array(zz)).sum(axis=1) / 4
    if echo == "none":
        state = state * np.exp(-1j * energy * time)
    else:
        mask = (1 << (n + 1)) - 1 if echo == "together" else 1 << n
        flip = np.arange(2 ** (n + 1)) ^ mask
        state = (state * np.exp(-1j * energy * time / 2))[flip]
        state = (state * np.exp(-1j * energy * time / 2))[flip]
    halves = state.reshape(2, -1)
    return {"coherence": complex(exact), "simulated": complex(2 * np.vdot(halves[1], halves[0])), "echo": echo, "neighbours": neighbours}


# ------------------------------------------------------------------ errors on several qubits at once
class CorrelatedNoise:
    """Independent events, each a probability and the Pauli errors it causes: ``[(0.01, {0: "X", 1: "X"}), (0.02, {0: "Z"})]``."""

    def __init__(self, events: Sequence[tuple[float, Mapping[int, str]]]):
        self.events = []
        for p, paulis in events:
            if not isinstance(p, (int, float)) or not 0 <= p <= 1 or not paulis or any(type(q) is not int or q < 0 or s not in ("X", "Y", "Z") for q, s in paulis.items()):
                raise ValidationError("an event has a probability and errors X, Y or Z on qubits")
            self.events.append((float(p), dict(paulis)))

    def damping(self, observable: Mapping[int, str]) -> float:
        """Factor by which the average of this product of Pauli operators shrinks: 1 - 2 p for every event that disturbs it."""
        out = 1.0
        for p, paulis in self.events:
            if sum(q in observable and observable[q] != "I" and observable[q] != s for q, s in paulis.items()) % 2:
                out *= 1 - 2 * p
        return out

    def flip_correlation(self, a: int, b: int) -> float:
        """Correlation of the errors in the measured bits of two qubits. 0 for independent errors."""
        fa, fb, both = (self.damping(o) for o in ({a: "Z"}, {b: "Z"}, {a: "Z", b: "Z"}))
        scale = math.sqrt((1 - fa * fa) * (1 - fb * fb))
        return (both - fa * fb) / scale if scale > 0 else 0.0

    def without_correlation(self) -> "CorrelatedNoise":
        """The noise that a description per qubit would give: the same chance of X, Y and Z on every single qubit, but independent."""
        out = []
        for q in sorted({q for _, e in self.events for q in e}):
            fx, fy, fz = (self.damping({q: s}) for s in "XYZ")
            # independent events with exactly these three factors
            for s, f in (("X", fy * fz / fx if fx else 0), ("Y", fx * fz / fy if fy else 0), ("Z", fx * fy / fz if fz else 0)):
                out.append(((1 - math.sqrt(max(f, 0.0))) / 2, {q: s}))
        return CorrelatedNoise(out)

    def flips(self, qubits: int, shots: int, *, seed: int = 0) -> np.ndarray:
        """Random errors in measured bits: shots by qubits, True where X or Y errors flip the bit."""
        if type(shots) is not int or not 1 <= shots <= 10_000_000 or any(q >= qubits for _, e in self.events for q in e):
            raise ValidationError("1 to 10,000,000 shots, and enough qubits for all events")
        rng, out = np.random.default_rng(seed), np.zeros((shots, qubits), bool)
        for p, paulis in self.events:
            hit = rng.random(shots) < p
            for q, s in paulis.items():
                if s != "Z":
                    out[:, q] ^= hit
        return out

    def apply(self, rho: np.ndarray) -> np.ndarray:
        """The exact channel on a density matrix; qubit 0 is the lowest bit."""
        n = int(math.log2(len(rho)))
        if n > 8 or any(q >= n for _, e in self.events for q in e):
            raise ResourceLimitExceeded("the exact channel covers up to 8 qubits, and every event needs its qubits")
        one = {"X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
        for p, paulis in self.events:
            m = np.eye(1)
            for q in range(n):
                m = np.kron(one.get(paulis.get(q), np.eye(2)), m)
            rho = (1 - p) * rho + p * m @ rho @ m.conj().T
        return rho


# ------------------------------------------------------------------ inside error correction
def coherent_memory(distance: int, angle: float, rounds: int, *, shots: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Repetition code whose qubits all turn by ``angle`` around X in every round, with perfect checks and majority decoding.

    ``exact`` is the chance of a wrong logical bit; ``as_random_flips`` is what the same rotation gives when it is replaced by random flips with
    probability sin^2(angle/2). Small rotations add up from round to round, random flips do not: the replacement is too optimistic for many rounds."""
    if type(distance) is not int or distance < 3 or distance % 2 == 0 or distance > 25 or type(rounds) is not int or not 1 <= rounds <= 100_000 or not 1 <= shots <= 1_000_000 or not math.isfinite(angle):
        raise ValidationError("an odd distance from 3 to 25, 1 to 100,000 rounds and 1 to 1,000,000 shots")
    c, s, ws = math.cos(angle / 2), -1j * math.sin(angle / 2), range(distance // 2 + 1)
    # an error on w qubits and the one on all others have the same syndrome; correction leaves a + b X_L
    a, b = np.array([c ** (distance - w) * s**w for w in ws]), np.array([c**w * s ** (distance - w) for w in ws])
    many = np.array([math.comb(distance, w) for w in ws])
    factor = complex((many * (a + b) * (a - b).conj()).sum())
    flat = float(1 - 2 * (many * np.abs(b) ** 2).sum())
    rng = np.random.default_rng(seed)
    plus, minus = np.full(shots, math.sqrt(0.5), complex), np.full(shots, math.sqrt(0.5), complex)
    for _ in range(rounds):
        chance = many * (np.abs(plus[:, None] * (a + b)) ** 2 + np.abs(minus[:, None] * (a - b)) ** 2)
        w = (rng.random(shots)[:, None] > np.cumsum(chance / chance.sum(axis=1, keepdims=True), axis=1)).sum(axis=1).clip(max=len(ws) - 1)
        plus, minus = plus * (a + b)[w], minus * (a - b)[w]
        size = np.sqrt(np.abs(plus) ** 2 + np.abs(minus) ** 2)
        plus, minus = plus / size, minus / size
    wrong = int((rng.random(shots) < np.abs(plus - minus) ** 2 / 2).sum())
    pattern, began = np.zeros(distance - 1, int), time.perf_counter()
    for _ in range(100):
        guess = np.concatenate([[0], np.cumsum(pattern) % 2])
        guess = guess if guess.sum() <= distance // 2 else 1 - guess
    return {"exact": (1 - (factor**rounds).real) / 2, "as_random_flips": (1 - flat**rounds) / 2, "rate": wrong / shots, "interval": wilson(wrong, shots), "shots": shots, "decoder_seconds": (time.perf_counter() - began) / 100}


class LeakyMemory:
    """Repetition code with qubits that can leave their two levels.

    In every round a data qubit flips with chance ``p`` or leaks with chance ``leak``; a leaked one comes back with chance ``back`` in a random state.
    While it is away, both neighbouring checks give random answers. Checks are misread with chance ``q``. The last round reads all data qubits."""

    def __init__(self, distance: int, rounds: int, *, p: float = 0.0, q: float = 0.0, leak: float = 0.0, back: float = 1.0):
        if type(distance) is not int or not 2 <= distance <= 25 or type(rounds) is not int or not 1 <= rounds <= 100 or any(not 0 <= x <= 1 for x in (p, q, leak, back)) or p + leak > 1 or p >= 0.5 or q >= 0.5:
            raise ValidationError("distance 2 to 25, rounds 1 to 100, and chances from 0 to 1 (flips and misreadings below one half)")
        self.d, self.rounds, self.p, self.q, self.leak, self.back = distance, rounds, p, q, leak, back
        h = np.eye(distance - 1, distance, dtype=np.uint8) + np.eye(distance - 1, distance, 1, dtype=np.uint8)
        self.code = SimpleNamespace(hz=h, lz=np.eye(1, distance, dtype=np.uint8), n=distance)
        self._blind = UnionFindDecoder(self._model({}))

    def _model(self, erased: Mapping[tuple[str, int, int], bool]) -> DetectorModel:
        """Fault list for the decoder; erased places are as good as unknown."""
        m = phenomenological_model(self.code, self.rounds, max(self.p, 1e-4), max(self.q, 1e-4))
        if not erased:
            return m
        faults, k = [], 0
        for t in range(self.rounds + 1):
            for j in range(self.d):
                faults.append((0.499 if ("data", t, j) in erased else m.faults[k][0], m.faults[k][1]))
                k += 1
            if t < self.rounds:
                for i in range(self.d - 1):
                    faults.append((0.499 if ("check", t, i) in erased else m.faults[k][0], m.faults[k][1]))
                    k += 1
        return DetectorModel(m.detectors, m.observables, faults, m.coordinates)

    def play(self, random: Any, bit: Any) -> tuple[np.ndarray, int, dict[tuple[str, int, int], bool]]:
        """One run. ``random()`` gives numbers from 0 to 1, ``bit()`` random bits. Returns detectors, the true logical flip and the places touched by leakage."""
        data, away, before = np.zeros(self.d, int), np.zeros(self.d, bool), np.zeros(self.d - 1, int)
        rows, touched = [], {}
        for t in range(self.rounds):
            for j in range(self.d):
                if away[j]:
                    if random() < self.back:
                        away[j], data[j] = False, bit()
                        touched["data", t, j] = True
                    continue
                r = random()
                if r < self.leak:
                    away[j] = True
                elif r < self.leak + self.p:
                    data[j] ^= 1
            seen = np.zeros(self.d - 1, int)
            for i in range(self.d - 1):
                if away[i] or away[i + 1]:
                    seen[i] = bit()
                    touched["check", t, i] = True
                else:
                    seen[i] = data[i] ^ data[i + 1] ^ (random() < self.q)
            rows.append(seen ^ before)
            before = seen
        for j in np.nonzero(away)[0]:
            data[j] = bit()
            touched["data", self.rounds, int(j)] = True
        rows.append(data[:-1] ^ data[1:] ^ before)
        return np.concatenate(rows).astype(np.uint8), int(data[0]), touched

    def wrong(self, detectors: np.ndarray, truth: int, touched: Mapping[tuple[str, int, int], bool], *, aware: bool) -> bool:
        """Does the decoder give the wrong logical bit? ``aware``: it is told where leakage was seen."""
        decoder = UnionFindDecoder(self._model(touched)) if aware and touched else self._blind
        c = decoder.decode(detectors)
        return c is None or int(decoder.l[0, c.astype(bool)].sum() % 2) != truth

    def run(self, *, shots: int = 1000, seed: int = 0) -> dict[str, Any]:
        """The same random runs for both decoders."""
        if type(shots) is not int or not 1 <= shots <= 1_000_000:
            raise ValidationError("1 to 1,000,000 shots")
        rng = np.random.default_rng(seed)
        failures, spent, leaks = [0, 0], [0.0, 0.0], 0
        for _ in range(shots):
            one = self.play(rng.random, lambda: int(rng.integers(2)))
            leaks += bool(one[2])
            for k, aware in enumerate((False, True)):
                began = time.perf_counter()
                failures[k] += self.wrong(*one, aware=aware)
                spent[k] += time.perf_counter() - began
        return {"shots": shots, "runs_with_leakage": leaks, **{name: {"rate": f / shots, "interval": wilson(f, shots), "decoder_seconds": s / shots} for name, f, s in zip(("unaware", "aware"), failures, spent)}}


def leaky_memory(distance: int, rounds: int, *, shots: int = 1000, seed: int = 0, **chances: float) -> dict[str, Any]:
    """Logical error rates of ``LeakyMemory`` for a decoder that knows where leakage was seen and one that does not."""
    return LeakyMemory(distance, rounds, **chances).run(shots=shots, seed=seed)


def crosstalk_memory(code: CSSCode, p: float, pair: float, *, pairs: Sequence[tuple[int, int]] | None = None, shots: int = 1000, seed: int = 0) -> dict[str, Any]:
    """X errors with chance ``p`` on every data qubit and ``pair`` on two neighbours at once (qubits that share a Z check, if ``pairs`` is not given); perfect checks.

    ``aware`` decodes with the pairs in its fault list, ``unaware`` with the same chance of an error per qubit but without pairs."""
    if not 0 < p < 0.5 or not 0 <= pair < 0.5 or type(shots) is not int or not 1 <= shots <= 1_000_000:
        raise ValidationError("chances below one half and 1 to 1,000,000 shots")
    hz, lz = np.asarray(code.hz), np.asarray(code.lz)
    if pairs is None:
        share = hz.T.astype(int) @ hz
        pairs = [(a, b) for a in range(code.n) for b in range(a + 1, code.n) if share[a, b]]
    if any(len(e) != 2 or e[0] == e[1] or not all(0 <= q < code.n for q in e) for e in pairs):
        raise ValidationError("a pair has two different data qubits")

    def fault(chance, qubits):
        return chance, ((tuple(np.flatnonzero(hz[:, qubits].sum(axis=1) % 2).tolist()), tuple(np.flatnonzero(lz[:, qubits].sum(axis=1) % 2).tolist())),)
    many = np.bincount([q for e in pairs for q in e], minlength=code.n) if pairs else np.zeros(code.n, int)
    marginal = [(1 - (1 - 2 * p) * (1 - 2 * pair) ** int(k)) / 2 for k in many]
    single = DetectorModel(len(hz), len(lz), [fault(m, [q]) for q, m in enumerate(marginal)])
    joint = DetectorModel(len(hz), len(lz), [fault(p, [q]) for q in range(code.n)] + [fault(pair, list(e)) for e in pairs])
    decoders = {"unaware": OSDDecoder(single), "aware": OSDDecoder(joint)}
    rng, failures, spent = np.random.default_rng(seed), dict.fromkeys(decoders, 0), dict.fromkeys(decoders, 0.0)
    errors = (rng.random((shots, code.n)) < p).astype(np.int64)
    for a, b in pairs:
        hit = rng.random(shots) < pair
        errors[:, a] ^= hit
        errors[:, b] ^= hit
    for e in errors:
        s, truth = hz @ e % 2, lz @ e % 2
        for name, d in decoders.items():
            began = time.perf_counter()
            c = d.decode(s)
            spent[name] += time.perf_counter() - began
            failures[name] += c is None or bool(((d.l[:, c.astype(bool)].sum(axis=1) % 2) != truth).any())
    return {"shots": shots, "pairs": len(pairs), "error_per_qubit": float(np.mean(marginal)), **{k: {"rate": failures[k] / shots, "interval": wilson(failures[k], shots), "decoder_seconds": spent[k] / shots} for k in decoders}}


__all__ = ["Transmons", "leakage_run", "spectator_phase", "CorrelatedNoise", "coherent_memory", "LeakyMemory", "leaky_memory", "crosstalk_memory"]
