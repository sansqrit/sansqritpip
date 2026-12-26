"""Probabilistic error cancellation for known Pauli noise, and a written policy that decides which error mitigation is worth its cost.

Noise is a chance for every Pauli error after every gate. Its inverse is a sum of Pauli gates with positive and negative weights. Picking
those gates at random, with a sign for the result, gives the noiseless mean without bias, provided that the noise is known exactly. The
price is spread: the number of shots needed grows with ``cost ** 2``. If the assumed noise is wrong, a bias remains; ``cancel_errors``
takes the true noise separately to show how large it is.

Everything here is simulated. Errors are written as {gate name: {Pauli word: chance}}; letter j of a word acts on qubit j of the gate.
Reference: https://arxiv.org/abs/1612.02058
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR
from .quantum.observables import PauliSum
from .quantum.simulator import apply_matrix, instruction_matrix

Errors = Mapping[str, Mapping[str, float]]
_XZ = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}
_LETTER = {v: k for k, v in _XZ.items()}


def depolarizing(circuit: CircuitIR, one: float, two: float) -> dict[str, dict[str, float]]:
    """Every wrong Pauli equally likely after each gate of the circuit: total chance ``one`` for one-qubit and ``two`` for two-qubit gates."""
    from itertools import product
    out = {}
    for i in circuit:
        if i.is_gate:
            words = ["".join(w) for w in product("IXYZ", repeat=len(i.qubits))][1:]
            p = one if len(i.qubits) == 1 else two
            out[i.name] = {w: p / len(words) for w in words}
    return out


def _vector(errors: Mapping[str, float], k: int) -> np.ndarray:
    """Chances of all 4^k Pauli words; bit j of the index is the X part and bit j + k the Z part of qubit j."""
    p = np.zeros(4**k)
    for word, chance in errors.items():
        if len(word) != k or set(word) - set(_XZ) or not 0 <= chance <= 1:
            raise ValidationError(f"{word!r}: a Pauli word with one letter for each of the {k} qubits and a chance between 0 and 1 is needed")
        if set(word) != {"I"}:
            p[sum(_XZ[c][0] << j | _XZ[c][1] << (j + k) for j, c in enumerate(word))] += chance
    p[0] = 1 - p.sum()
    if p[0] < 0:
        raise ValidationError("the chances of all errors add up to more than 1")
    return p


def _signs(k: int) -> np.ndarray:
    """Whether two Pauli words commute (+1) or not (-1)."""
    a = np.arange(4**k)
    mask = (1 << k) - 1
    both = np.bitwise_xor((a[:, None] & mask) & (a[None] >> k), (a[:, None] >> k) & (a[None] & mask))
    return 1 - 2.0 * (np.bitwise_count(both) & 1) if hasattr(np, "bitwise_count") else np.vectorize(lambda x: 1.0 - 2 * (bin(x).count("1") & 1))(both)


def inverse_weights(errors: Mapping[str, float], qubits: int) -> dict[str, float]:
    """Weights of the Pauli gates that undo the noise. They add up to 1, some are negative; the sum of their sizes is the cost."""
    s = _signs(qubits)
    q = _invert(_vector(errors, qubits), s)
    mask = (1 << qubits) - 1
    return {"".join(_LETTER[(a & mask) >> j & 1, a >> (j + qubits) & 1] for j in range(qubits)): float(v) for a, v in enumerate(q) if abs(v) > 1e-15}


def _invert(p, s):
    damping = s @ p  # factor by which each Pauli observable shrinks
    if damping.min() <= 1e-9:
        raise ValidationError("this noise cannot be undone: it destroys an observable completely")
    return s @ (1 / damping) / len(p)


def cancellation_cost(circuit: CircuitIR, errors: Errors) -> float:
    """Product of the costs of all gates. The shots needed for a given error grow with its square."""
    size = {}
    total = 1.0
    for i in circuit:
        if i.is_gate and i.name in errors:
            key = i.name, len(i.qubits)
            if key not in size:
                size[key] = float(np.abs(_invert(_vector(errors[i.name], len(i.qubits)), _signs(len(i.qubits)))).sum())
            total *= size[key]
    return total


def cancel_errors(circuit: CircuitIR, observable: PauliSum, assumed: Errors, *, true: Errors | None = None, samples: int = 20_000, seed: int = 0) -> dict[str, float]:
    """Simulate noisy runs with and without cancellation, one measurement of every term per run.

    ``true`` is the noise that really happens; by default it equals ``assumed``. Returns both means with standard errors, the noiseless
    value, the cost and the measured growth of the variance."""
    n = circuit.n_qubits
    if n > 10:
        raise ResourceLimitExceeded("the simulated check covers at most 10 qubits")
    if type(samples) is not int or not 16 <= samples <= 5_000_000 or observable.n_qubits != n:
        raise ValidationError("16 to 5,000,000 samples and an observable on the same qubits are needed")
    for i in circuit:
        if i.name != "barrier" and (not i.is_gate or i.condition is not None):
            raise FeatureNotAvailableError(f"{i.name}: only gates without conditions are supported here")
    rng, plan, true = np.random.default_rng(seed), [], assumed if true is None else true
    for i in circuit:
        if i.name == "barrier":
            continue
        k = len(i.qubits)
        s = _signs(k)
        q = _invert(_vector(assumed.get(i.name, {}), k), s)
        plan.append((i, k, instruction_matrix(i), _vector(true.get(i.name, {}), k), q))
    cost = float(np.prod([np.abs(p[4]).sum() for p in plan]))
    block = 1 << max(0, min(11, 22 - n))
    index, parity = np.arange(1 << n), np.array([bin(k).count("1") & 1 for k in range(1 << n)])

    def error(psi, places, qubits, k):
        for a in np.unique(places):
            if a:
                rows = np.flatnonzero(places == a)
                x = sum(1 << q for j, q in enumerate(qubits) if a >> j & 1)
                z = sum(1 << q for j, q in enumerate(qubits) if a >> (j + k) & 1)
                psi[rows] = (psi[rows] * (1 - 2 * parity[index & z]))[:, index ^ x]
        return psi

    def runs(cancel, count):
        psi, sign = np.zeros((block, 1 << n), complex), np.ones(block)
        psi[:, 0] = 1
        for i, k, u, p, q in plan:
            psi = apply_matrix(psi.reshape(-1), n + int(math.log2(block)), u, tuple(i.qubits)).reshape(block, -1).copy()
            places = rng.choice(4**k, block, p=p)
            if cancel and len(q) and np.abs(q).sum() > 1 + 1e-15:
                w = np.abs(q)
                pick = rng.choice(4**k, block, p=w / w.sum())
                sign = sign * np.where(q[pick] < 0, -1, 1)
                places = places ^ pick  # one Pauli after the other is a Pauli again, up to a phase
            psi = error(psi, places, i.qubits, k)
        out = np.zeros(block)
        for word, c in observable.terms.items():
            x = sum(1 << q for q, ch in enumerate(reversed(word)) if ch in "XY")
            z = sum(1 << q for q, ch in enumerate(reversed(word)) if ch in "YZ")
            moved = (psi * (1 - 2 * parity[index & z]))[:, index ^ x] * 1j ** sum(ch == "Y" for ch in word)
            mean = np.clip((psi.conj() * moved).sum(axis=1).real, -1, 1)
            out += float(np.real(c)) * np.where(rng.random(block) < (1 + mean) / 2, 1, -1)
        return (out * sign * (cost if cancel else 1.0))[:count]

    result = {}
    for name in ("raw", "cancelled"):
        values = np.concatenate([runs(name == "cancelled", min(block, samples - at)) for at in range(0, samples, block)])
        result[name], result[name + "_error"], result[name + "_variance"] = float(values.mean()), float(values.std(ddof=1) / math.sqrt(samples)), float(values.var(ddof=1))
    ideal = float(np.real(observable.expectation(circuit.statevector())))
    return {**result, "ideal": ideal, "cost": cost, "variance_growth": result["cancelled_variance"] / max(result["raw_variance"], 1e-300), "samples": samples}


# ------------------------------------------------------------------ policy
@dataclass(frozen=True)
class MitigationPolicy:
    """Limits that someone set for a project. ``decide`` applies them and gives its reason; nothing is run."""

    allowed: tuple[str, ...] = ("none", "cancellation", "extrapolation")
    max_growth: float = 100.0  # shots with cancellation divided by shots without
    max_age_hours: float = 24.0  # of the noise data
    max_extrapolated_damage: float = 0.5  # no extrapolation if more than this share of runs has an error

    def __post_init__(self):
        object.__setattr__(self, "allowed", tuple(self.allowed))
        if not self.allowed or set(self.allowed) - {"none", "cancellation", "extrapolation"} or not self.max_growth >= 1 or not self.max_age_hours > 0 or not 0 < self.max_extrapolated_damage < 1:
            raise ValidationError("allowed names 'none', 'cancellation' and 'extrapolation'; limits are positive, max_growth is at least 1")

    def to_json(self) -> str:
        return json.dumps({"schema": "sansqrit.mitigation-policy/1", **asdict(self)}, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "MitigationPolicy":
        try:
            d = json.loads(text)
            if d.pop("schema") != "sansqrit.mitigation-policy/1":
                raise ValueError
            return cls(**d)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValidationError("this is not a mitigation policy") from exc

    def decide(self, circuit: CircuitIR, errors: Errors, *, shots: int, target: float, age_hours: float, scale: float = 1.0) -> dict[str, Any]:
        """Choose for a circuit, a shot budget and the wanted error of a mean whose size is at most ``scale``.

        Returns ``use`` (``refuse`` if nothing allowed reaches the target), ``reason``, ``damage`` (share of runs with an error, which limits the
        bias of an unmitigated mean to twice that), ``growth`` and the ``predicted_error`` in standard errors plus known bias."""
        if type(shots) is not int or shots < 1 or not target > 0 or not age_hours >= 0 or not scale > 0:
            raise ValidationError("shots, target, age_hours and scale must be positive")
        clean = 1.0
        for i in circuit:
            if i.is_gate:
                clean *= _vector(errors.get(i.name, {}), len(i.qubits))[0]
        damage, noise = 1 - clean, scale / math.sqrt(shots)
        try:
            growth = cancellation_cost(circuit, errors) ** 2
        except ValidationError:
            growth = math.inf
        out = {"damage": damage, "growth": growth, "shots": shots, "target": target}
        no = []
        if "none" in self.allowed:
            if noise + 2 * damage * scale <= target:
                return {**out, "use": "none", "predicted_error": noise + 2 * damage * scale, "reason": "the bias of the plain mean is already small enough"}
            no.append("the plain mean may be off by more than the target")
        if "cancellation" in self.allowed:
            if age_hours > self.max_age_hours:
                no.append(f"the noise data are {age_hours:g} hours old, at most {self.max_age_hours:g} are allowed for cancellation")
            elif growth > self.max_growth:
                no.append(f"cancellation multiplies the shots by {growth:.3g}, at most {self.max_growth:g} are allowed")
            elif noise * math.sqrt(growth) > target:
                no.append(f"cancellation needs {math.ceil(growth * (scale / target) ** 2)} shots")
            else:
                return {**out, "use": "cancellation", "predicted_error": noise * math.sqrt(growth), "reason": "unbiased if the noise data are right, and the shots suffice"}
        if "extrapolation" in self.allowed:
            if damage > self.max_extrapolated_damage:
                no.append("too many runs have an error for extrapolation")
            elif noise * math.sqrt(3) > target:  # smallest growth of a straight line through noise 1, 2, 3 with equal shots is about this
                no.append("too few shots for extrapolation")
            else:
                return {**out, "use": "extrapolation", "predicted_error": None, "reason": "lowers the bias as a rule, but the remaining bias is not known; " + "; ".join(no)}
        return {**out, "use": "refuse", "predicted_error": None, "reason": "; ".join(no)}


__all__ = ["depolarizing", "inverse_weights", "cancellation_cost", "cancel_errors", "MitigationPolicy"]
