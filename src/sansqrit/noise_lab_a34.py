"""Measuring noise: experiments as plain circuits, fits with 95% ranges, and a folder that keeps every input.

    lab = NoiseLab("noise")
    e = decay_experiment("t1", waits=range(0, 400, 40), gate_time=1e-6)
    lab.measure("qubit 0 t1", e, run, shots=2000)      # run(circuits, shots) -> list of counts
    lab.result("qubit 0 t1")["t1"]                     # {"value": ..., "low": ..., "high": ...}

``run`` can be a simulator, a model of a device (``suppress_a32.model_runner``) or a real device. A range describes the error of counting under
the stated model. ``misfit`` far above 1 says that the model is wrong, and then the range means nothing.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import beta

from .blind_a34 import random_clifford
from .errors import ValidationError
from .quantum.circuit_ir import CircuitIR
from .synthesis_a22 import synthesize_clifford

Runner = Callable[[Sequence[CircuitIR], int], Sequence[Mapping[str, int]]]


# ------------------------------------------------------------------ experiments
def _experiment(kind: str, settings: dict[str, Any], circuits: list[CircuitIR]) -> dict[str, Any]:
    return {"kind": kind, "settings": settings, "circuits": circuits}


def decay_experiment(kind: str, waits: Sequence[int], *, gate_time: float, qubit: int = 0, qubits: int = 1, turns_per_second: float = 0.0) -> dict[str, Any]:
    """Waiting is done with identity gates that take ``gate_time`` seconds each; ``waits`` counts them. Uses only I, X, SX and Rz.

    "t1": loss of a prepared 1. "ramsey": loss of phase; ``turns_per_second`` adds a known rotation. "echo": the same with one X in the middle (even waits)."""
    waits = [int(w) for w in waits]
    if kind not in ("t1", "ramsey", "echo") or len(waits) < 4 or min(waits) < 0 or len(set(waits)) != len(waits) or not gate_time > 0 or not 0 <= qubit < qubits:
        raise ValidationError("kind is 't1', 'ramsey' or 'echo'; at least four different waits and a positive gate time are needed")
    if kind == "echo" and any(w % 2 for w in waits):
        raise ValidationError("the echo needs even waits")
    out = []
    for w in waits:
        c = CircuitIR(qubits, 1)
        c.x(qubit) if kind == "t1" else c.sx(qubit)
        for _ in range(w // 2 if kind == "echo" else w):
            c.i(qubit)
        if kind == "echo":
            c.x(qubit)
            for _ in range(w // 2):
                c.i(qubit)
        if kind != "t1":
            c.rz(math.pi * (kind == "ramsey") + 2 * math.pi * turns_per_second * w * gate_time, qubit)
            c.sx(qubit)
        out.append(c.measure(qubit, 0))
    return _experiment(kind, {"waits": waits, "gate_time": gate_time, "qubit": qubit, "turns_per_second": turns_per_second}, out)


def readout_experiment(qubits: int = 1) -> dict[str, Any]:
    """All qubits prepared as 0, then all as 1."""
    circuits = []
    for one in (False, True):
        c = CircuitIR(qubits, qubits)
        if one:
            for q in range(qubits):
                c.x(q)
        circuits.append(c.measure(list(range(qubits)), list(range(qubits))))
    return _experiment("readout", {"qubits": qubits}, circuits)


def benchmarking_experiment(lengths: Sequence[int], samples: int = 20, *, qubits: int = 1, gate: str | None = None, seed: int = 0) -> dict[str, Any]:
    """Randomized benchmarking: random Clifford operations that together do nothing. ``gate`` is put after each of them (interleaved).

    Barriers separate the operations; a compiler that moves gates across them breaks the experiment."""
    lengths = [int(m) for m in lengths]
    if len(lengths) < 3 or min(lengths) < 1 or len(set(lengths)) != len(lengths) or not 2 <= samples <= 1000 or not 1 <= qubits <= 3:
        raise ValidationError("at least three different lengths, 2 to 1000 samples and 1 to 3 qubits are needed")
    rng, circuits = np.random.default_rng(seed), []
    for m in lengths:
        for _ in range(samples):
            body = CircuitIR(qubits, qubits)
            for _ in range(m):
                for x in synthesize_clifford(random_clifford(qubits, rng))[0]:
                    body.append(x.name, x.qubits)
                body.barrier()
                if gate is not None:
                    body.append(gate, list(range(1 if gate in ("X", "Y", "Z", "H", "S", "Sdg", "SX", "SXdg", "I") else 2)))
                    body.barrier()
            for x in synthesize_clifford(body)[0].inverse():
                body.append(x.name, x.qubits)
            circuits.append(body.measure(list(range(qubits)), list(range(qubits))))
    return _experiment("benchmarking" if gate is None else "interleaved", {"lengths": lengths, "samples": samples, "qubits": qubits, "gate": gate, "seed": seed}, circuits)


# ------------------------------------------------------------------ fits
def fit_counts(model: Callable[[np.ndarray, np.ndarray], np.ndarray], x: Any, ones: Any, shots: Any, start: Sequence[float], low: Sequence[float], high: Sequence[float], *, names: Sequence[str]) -> dict[str, Any]:
    """Most likely parameters of ``model(parameters, x)``, the chance of a one, with 95% ranges from the likelihood. ``misfit``: deviance per degree of freedom."""
    x, k = np.asarray(x, float), np.asarray(ones, float)
    n, low, high = np.broadcast_to(np.asarray(shots, float), k.shape), np.asarray(low, float), np.asarray(high, float)
    if len(k) <= len(start) or (k < 0).any() or (k > n).any():
        raise ValidationError("more points than parameters and counts between 0 and the shots are needed")
    f, span = k / n, np.where(np.isfinite(high - low), high - low, np.maximum(abs(np.asarray(start, float)), 1e-12))

    def residuals(q):
        p = np.clip(model(q, x), 1e-12, 1 - 1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(f > 0, f * np.log(f / p), 0) + np.where(f < 1, (1 - f) * np.log((1 - f) / (1 - p)), 0)
        return np.sign(f - p) * np.sqrt(np.maximum(2 * n * d, 0))

    def solve(q0, keep=None, value=0.0):
        free = np.array([j != keep for j in range(len(q0))])

        def full(z):
            q = np.empty(len(q0))
            q[free] = z
            if keep is not None:
                q[keep] = value
            return q
        z0 = np.clip(np.asarray(q0, float)[free], low[free] + 1e-9 * span[free], high[free] - 1e-9 * span[free])
        r = least_squares(lambda z: residuals(full(z)), z0, bounds=(low[free], high[free]), x_scale=span[free], method="trf")
        return full(r.x), 2 * r.cost
    best, dev = solve(start)
    out: dict[str, Any] = {"misfit": float(dev / (len(k) - len(start)))}
    for j, name in enumerate(names):
        ends = []
        for side, edge in ((-1, low[j]), (1, high[j])):
            step, near, q = 1e-3 * max(abs(best[j]), 1e-6 * span[j]), best[j], best

            def rise(v):
                return solve(q, j, v)[1] - dev - 3.841
            end = None
            for _ in range(60):
                far = best[j] + side * step
                if (side < 0 and far <= edge) or (side > 0 and far >= edge):
                    far = edge
                if np.isfinite(far) and rise(far) > 0:
                    end = brentq(rise, *sorted((near, far)), xtol=1e-3 * abs(far - best[j]), rtol=1e-3)
                    break
                if far == edge:
                    end = edge
                    break
                near, step = far, 2 * step
            ends.append(float(edge if end is None else end))
        out[name] = {"value": float(best[j]), "low": ends[0], "high": ends[1]}
    return out


def _ones(counts: Sequence[Mapping[str, int]], bit: int) -> np.ndarray:
    return np.array([sum(v for s, v in c.items() if s.replace(" ", "")[-1 - bit] == "1") for c in counts], float)


def _decay_fit(e: Mapping[str, Any], counts, shots) -> dict[str, Any]:
    s = e["settings"]
    t, k = np.array(s["waits"]) * s["gate_time"], _ones(counts, 0)
    f, longest = k / shots, max(t)
    order = np.argsort(t)
    if e["kind"] == "ramsey":
        w = 2 * math.pi * s["turns_per_second"]

        def model(q, x):  # the rotation may differ a little from the one that was asked for
            return q[2] - q[1] * np.exp(-x / q[0]) * np.cos((w + q[3]) * x)
        # start from the best of several values, the frequency has many local answers
        width = min(math.pi / (np.diff(np.sort(t)).min()), max(4 / longest, abs(w)))
        fits = []
        for shift in np.linspace(-width / 2, width / 2, 9):
            for t2 in (longest / 4, longest):
                q = least_squares(lambda q: model(q, t) - f, [t2, 0.45, 0.5, shift], x_scale=[longest, 0.1, 0.1, 1 / longest])
                fits.append((q.cost, q.x))
        q = min(fits, key=lambda z: z[0])[1]
        r = fit_counts(model, t, k, shots, [abs(q[0]), min(abs(q[1]), 0.5), min(max(q[2], 0.01), 0.99), q[3]], [longest * 1e-3, 0.0, 0.0, q[3] - 3 / longest], [longest * 1e4, 0.75, 1.0, q[3] + 3 / longest], names=("t2_star", "size", "middle", "offset"))
        r["offset_hz"] = {a: b / (2 * math.pi) for a, b in r.pop("offset").items()}
        return r
    name = {"t1": "t1", "echo": "t2_echo"}[e["kind"]]
    first, last = f[order[0]], f[order[-1]]
    guess = longest / 2
    return fit_counts(lambda q, x: q[2] + q[1] * np.exp(-x / q[0]), t, k, shots, [guess, first - last, last], [longest * 1e-3, -1.0, 0.0], [longest * 1e4, 1.0, 1.0], names=(name, "size", "end"))


def _readout_fit(e, counts, shots) -> dict[str, Any]:
    out = {}
    for q in range(e["settings"]["qubits"]):
        a = int(_ones(counts[:1], q)[0])
        b = shots - int(_ones(counts[1:], q)[0])
        for name, k in (("reads_1_for_0", a), ("reads_0_for_1", b)):
            out[f"{name}[{q}]"] = {"value": k / shots, "low": float(beta.ppf(0.025, k, shots - k + 1)) if k else 0.0, "high": float(beta.ppf(0.975, k + 1, shots - k)) if k < shots else 1.0}
    return out


def _benchmarking_fit(e, counts, shots, *, repeats: int = 300) -> dict[str, Any]:
    s = e["settings"]
    m, d = np.array(s["lengths"], float), 2 ** s["qubits"]
    y = np.array([c.get("0" * s["qubits"], 0) / shots for c in counts]).reshape(len(m), s["samples"])
    width = np.maximum(y.std(axis=1, ddof=1) / math.sqrt(s["samples"]), 0.5 / (shots * math.sqrt(s["samples"])))

    def solve(rows):
        """Best decay for each row of means. Size and end enter linearly, so only one number is searched, on finer and finer grids."""
        w = rows / width
        lost = np.tile(np.geomspace(1e-7, 0.95, 300), (len(w), 1))
        for _ in range(6):
            basis = np.stack([(1 - lost[..., None]) ** m, np.ones((*lost.shape, len(m)))], axis=-1) / width[:, None]
            q, _ = np.linalg.qr(basis)
            left = (w**2).sum(axis=1)[:, None] - (np.einsum("rgmk,rm->rgk", q, w) ** 2).sum(axis=2)
            k = np.clip(left.argmin(axis=1), 1, lost.shape[1] - 2)
            at = np.arange(len(w))
            lost = np.linspace(lost[at, k - 1], lost[at, k + 1], 21, axis=1)
        return 1 - lost[:, 10]
    mean = y.mean(axis=1)
    p = float(solve(mean[None])[0])
    size, end = np.linalg.lstsq(np.stack([p**m, np.ones(len(m))], axis=1) / width[:, None], mean / width, rcond=None)[0]
    cost = float(np.sum(((size * p**m + end - mean) / width) ** 2))
    rng = np.random.default_rng(1)
    again = solve(np.stack([row[rng.integers(len(row), size=(repeats, len(row)))].mean(axis=1) for row in y], axis=1))
    low, high = np.quantile(again, [0.025, 0.975])
    scale = (d - 1) / d
    return {"decay": {"value": p, "low": float(max(0, 2 * p - high)), "high": float(min(1, 2 * p - low))}, "error_per_clifford": {"value": scale * (1 - p), "low": scale * max(0.0, 1 - (2 * p - low)), "high": scale * (1 - (2 * p - high))},
            "size": float(size), "end": float(end), "misfit": cost / max(len(m) - 3, 1)}


def analyse(experiment: Mapping[str, Any], counts: Sequence[Mapping[str, int]], shots: int) -> dict[str, Any]:
    """The fit that belongs to the experiment."""
    kinds = {"t1": _decay_fit, "ramsey": _decay_fit, "echo": _decay_fit, "readout": _readout_fit, "benchmarking": _benchmarking_fit, "interleaved": _benchmarking_fit}
    if experiment["kind"] not in kinds:
        raise ValidationError(f"unknown experiment {experiment['kind']!r}")
    if any(sum(c.values()) != shots for c in counts):
        raise ValidationError("every circuit needs the stated number of shots")
    return kinds[experiment["kind"]](experiment, counts, shots)


def interleaved_error(reference: Mapping[str, Any], interleaved: Mapping[str, Any], qubits: int) -> dict[str, float]:
    """Error of the gate that was put in between, from the two decays. ``at_most`` includes the known weakness of the method: the errors of the random operations need not simply multiply (Magesan and others, 2012)."""
    d, p, q = 2**qubits, reference["decay"]["value"], interleaved["decay"]["value"]
    if not 0 < p <= 1 or not 0 <= q <= 1:
        raise ValidationError("two decays between 0 and 1 are needed")
    r = (d - 1) / d * (1 - q / p)
    rel = lambda x: (x["decay"]["high"] - x["decay"]["low"]) / 3.92 / x["decay"]["value"]
    spread = (d - 1) / d * q / p * math.hypot(rel(reference), rel(interleaved))
    doubt = min((d - 1) * (abs(p - q / p) + (1 - p)) / d, 2 * (d * d - 1) * (1 - p) / (p * d * d) + 4 * math.sqrt(1 - p) * math.sqrt(d * d - 1) / p)
    return {"value": r, "low": r - 1.96 * spread, "high": r + 1.96 * spread, "at_most": max(0.0, r) + doubt + 1.96 * spread}


# ------------------------------------------------------------------ the folder
def _pack(body: dict[str, Any]) -> str:
    return json.dumps(body, sort_keys=True, allow_nan=False)


class NoiseLab:
    """Keeps experiment, circuits and counts of every measurement as one file. Results are always computed from the file, so they can be repeated and checked."""

    def __init__(self, folder: str | os.PathLike):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,80}", name) or name.endswith((".", " ")):
            raise ValidationError("a name has letters, digits, spaces, '_', '.' and '-'")
        return self.folder / f"{name}.json"

    def measure(self, name: str, experiment: Mapping[str, Any], run: Runner, *, shots: int, source: str = "", at: datetime | None = None) -> dict[str, Any]:
        """Run all circuits, save everything, return the result. An existing name is refused."""
        path = self._path(name)
        if path.exists():
            raise ValidationError(f"{name!r} exists; measurements are not overwritten")
        if shots < 1:
            raise ValidationError("at least one shot")
        counts = [{str(k): int(v) for k, v in c.items() if v} for c in run(experiment["circuits"], shots)]
        if len(counts) != len(experiment["circuits"]):
            raise ValidationError("the runner did not return one result per circuit")
        body = {"schema": "sansqrit.noise-experiment/1", "name": name, "kind": experiment["kind"], "settings": experiment["settings"], "circuits": [c.to_dict() for c in experiment["circuits"]], "shots": shots, "counts": counts, "source": source,
                "measured_at": (at or datetime.now(timezone.utc)).isoformat()}
        analyse(experiment, counts, shots)  # refuse unusable data before it is kept
        body["sha256"] = sha256(_pack(body).encode()).hexdigest()
        with open(path, "x", encoding="utf-8", newline="\n") as f:
            f.write(_pack(body))
        return self.result(name)

    def load(self, name: str) -> dict[str, Any]:
        """The saved inputs, after a check that nobody changed them."""
        path = self._path(name)
        if not path.is_file():
            raise ValidationError(f"there is no measurement {name!r}")
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
            digest = body.pop("sha256")
        except (ValueError, KeyError, AttributeError) as exc:
            raise ValidationError(f"{name!r} is damaged") from exc
        if body.get("schema") != "sansqrit.noise-experiment/1" or sha256(_pack(body).encode()).hexdigest() != digest:
            raise ValidationError(f"{name!r} was changed after it was measured")
        return {**body, "sha256": digest}

    def result(self, name: str) -> dict[str, Any]:
        b = self.load(name)
        return {**analyse(b, b["counts"], b["shots"]), "kind": b["kind"], "shots": b["shots"] * len(b["counts"]), "measured_at": b["measured_at"], "source": b["source"], "sha256": b["sha256"]}

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.folder.glob("*.json"))

    def report(self) -> list[dict[str, Any]]:
        return [{"name": n, **self.result(n)} for n in self.names()]


__all__ = ["decay_experiment", "readout_experiment", "benchmarking_experiment", "fit_counts", "analyse", "interleaved_error", "NoiseLab"]
