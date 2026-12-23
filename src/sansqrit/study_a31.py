"""Which compact form of a state suits which kind of circuit, measured, with the failures kept in the table.

    for row in family_study(): print(row["family"], row["form"], row["bytes"], row["error"], row["failure"])
    bond_growth()        # how fast entanglement grows with depth, and what cutting it costs
    clifford_study()     # the family that always works: which gates, how large, how fast

Memory is the peak that Python and NumPy allocated while the form was built. Errors are against the full vector up to 12 qubits, above
that against another exact form; ``checked_against`` says which. A form that does not suit a family appears with its reason.
"""
from __future__ import annotations

import math
import time
import tracemalloc
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR

FORMS = ("dense", "basis", "factor", "diagram", "train", "stabilizer")


def _ghz(n, rng):
    c = CircuitIR(n).h(0)
    for q in range(n - 1):
        c.cx(q, q + 1)
    return c


def _cluster(n, rng):
    c = CircuitIR(n)
    for q in range(n):
        c.h(q)
    for q in range(n - 1):
        c.append("CZ", [q, q + 1])
    return c


def _clifford(n, rng, layers: int = 3):
    c = CircuitIR(n)
    for _ in range(layers):
        for q in range(n):
            c.append(str(rng.choice(["H", "S", "Sdg", "X", "Y", "Z", "SX"])), [q])
        for a, b in rng.permutation(n)[: n // 2 * 2].reshape(-1, 2).tolist():
            c.append(str(rng.choice(["CNOT", "CZ", "CY", "SWAP"])), [a, b])
    return c


def _bricks(n, rng, layers: int = 4):
    c = CircuitIR(n)
    for k in range(layers):
        for q in range(n):
            c.append("U3", [q], rng.uniform(-3, 3, 3).tolist())
        for q in range(k % 2, n - 1, 2):
            c.append("CZ", [q, q + 1])
    return c


def _blocks(n, rng):
    c = CircuitIR(n)
    for a in range(0, n, 4):
        for i in _bricks(min(4, n - a), rng, 8):
            c.append(i.name, [q + a for q in i.qubits], i.params)
    return c


def _adder(n, rng):
    """A superposition of 4 numbers goes through additions by the carry rule: many qubits, few amplitudes."""
    c = CircuitIR(n).h(0).h(1)
    for q in range(2, n):
        c.append("Toffoli", [q - 2, q - 1, q]).cx(q - 2, q) if q % 3 else c.cx(q - 1, q)
        c.append("T", [q])
    return c


def _fourier(n, rng):
    c = CircuitIR(n)
    for q in np.flatnonzero(rng.integers(0, 2, n)).tolist():
        c.x(q)
    for a in range(n - 1, -1, -1):
        c.h(a)
        for b in range(a - 1, max(-1, a - 24), -1):  # smaller angles than pi / 2^23 are left out
            c.append("CP", [b, a], [math.pi / 2 ** (a - b)])
    return c


FAMILIES: dict[str, tuple[Callable[..., CircuitIR], tuple[int, ...]]] = {
    "GHZ": (_ghz, (12, 100)), "cluster chain": (_cluster, (12, 100)), "random Clifford": (_clifford, (12, 60)), "shallow chain": (_bricks, (12, 40)), "separate blocks": (_blocks, (12, 60)),
    "arithmetic": (_adder, (12, 60)), "Fourier transform of a number": (_fourier, (12, 40)), "deep and connected": (lambda n, rng: _bricks(n, rng, 30), (12, 40)),
}


def _measure(work: Callable[[], Any]) -> tuple[Any, float, int]:
    """Result, seconds and peak bytes. The time is taken in a run of its own, because counting memory slows Python down."""
    start = time.perf_counter()
    out = work()
    seconds = time.perf_counter() - start
    running = tracemalloc.is_tracing()
    if not running:
        tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    try:
        work()
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        if not running:
            tracemalloc.stop()
    return out, seconds, max(0, peak)


def _build(form: str, c: CircuitIR, max_bytes: int) -> tuple[Any, Callable[[int], complex] | None, dict[str, Any]]:
    """(object, function for one amplitude or None, sizes of the form)."""
    if form == "dense":
        if 64 << c.n_qubits > max_bytes:
            raise ResourceLimitExceeded(f"2^{c.n_qubits} amplitudes need {16 << c.n_qubits:,} bytes")
        psi = c.statevector()
        return psi, lambda b: complex(psi[b]), {"numbers": len(psi)}
    if form == "basis":
        from .lower_a27 import lower
        s, _ = lower(c).run(max_support=min(1 << 16, max_bytes // 400))
        return s, lambda b: complex(s.get(b, 0)), {"numbers": len(s)}
    if form == "factor":
        from .factor_backend import FactorState
        f = FactorState.from_circuit(c)
        return f, lambda b: complex(f.amplitude(b)), {"numbers": f.stored_amplitudes}
    if form == "diagram":
        from .weighted_dd import circuit_state
        d = circuit_state(c, max_nodes=8_000, max_work=60_000)  # small limits: a diagram with more parts than that gains nothing here
        return d, lambda b: complex(d.entry(b, 0)), {"numbers": d.node_count}
    if form == "train":
        from .structures_a29 import Train
        t = Train.from_circuit(c, max_bond=128, tolerance=1e-14, exact=True)
        shapes = [np.shape(x) for x in t.cores]
        return t, lambda b: complex(t.entry(b)), {"numbers": int(sum(map(np.prod, shapes))), "peak_bond": t.history["peak_bond"]}
    from .sampler_a29 import StabilizerState
    s = StabilizerState.from_circuit(c)
    return s, None, {"numbers": 2 * c.n_qubits * (2 * c.n_qubits + 1)}


def schmidt_ranks(psi: np.ndarray, *, tolerance: float = 1e-12) -> list[int]:
    """Number of terms needed between the lowest k qubits and the rest, for every k. It is the smallest possible bond there."""
    n = len(psi).bit_length() - 1
    out = []
    for k in range(1, n):
        s = np.linalg.svd(psi.reshape(-1, 1 << k), compute_uv=False)
        out.append(int(np.count_nonzero(s > tolerance * s[0])))
    return out


def family_study(families: Sequence[str] | Mapping[str, tuple] | None = None, *, forms: Sequence[str] = FORMS, widths: Sequence[int] | None = None, max_bytes: int = 1 << 28, seed: int = 0) -> list[dict[str, Any]]:
    """One row for each family, width and form: forecast, measured memory and time, sizes, error, or the reason of the failure."""
    from .planner_a31 import _look, _question
    table = {k: FAMILIES[k] for k in families} if families is not None and not isinstance(families, Mapping) else dict(families or FAMILIES)
    if set(forms) - set(FORMS):
        raise ValidationError(f"forms are {', '.join(FORMS)}")
    rows = []
    for family, (make, sizes) in table.items():
        for n in widths or sizes:
            c = make(n, np.random.default_rng(seed))
            asked = np.random.default_rng(seed + 1)
            basis = [0, (1 << n) - 1] + [int("".join(map(str, asked.integers(0, 2, n))), 2) for _ in range(14)]
            words = [{int(q): str(p) for q, p in zip(asked.permutation(n)[:k], asked.choice(list("XYZ"), k))} for k in (1, 2, 2, 3)] + [{0: "Z", 1: "Z"}, {q: "X" for q in range(n)}]
            questions = {t: _question(c, t, max_bytes=max_bytes, **({"observable": {0: "Z"}} if t == "expectation" else {})) for t in ("counts", "expectation")}
            found, ranks = {}, None
            for form in forms:
                row = {"family": family, "qubits": n, "gates": sum(i.is_gate for i in c), "form": form, "failure": "", "forecast_bytes": None, "forecast_steps": None, "bytes": None, "seconds": None, "numbers": None, "peak_bond": None, "error": None, "checked_against": "", "output": "amplitudes and samples" if form != "stabilizer" else "samples and Pauli means"}
                why, need, steps, _ = _look(form, questions["expectation" if form == "stabilizer" else "counts"])
                row["forecast_bytes"], row["forecast_steps"] = (need, steps) if not why else (None, None)
                try:
                    (thing, amplitude, more), row["seconds"], row["bytes"] = _measure(lambda: _build(form, c, max_bytes))
                    row.update(more)
                    found[form] = (row, thing, amplitude)
                except (ResourceLimitExceeded, FeatureNotAvailableError, ValidationError) as exc:
                    row["failure"] = str(exc)[:200]
                rows.append(row)
            if "dense" in found:
                ranks = max(schmidt_ranks(found["dense"][1]), default=1)
            exact = [f for f in ("dense", "basis", "train", "factor", "diagram") if f in found]
            for form, (row, thing, amplitude) in found.items():
                row["schmidt_rank"] = ranks
                other = next((f for f in exact if f != form), None)
                if other is None:  # only this form worked: ask engines that calculate single numbers without the state
                    row["checked_against"], row["error"] = _single_numbers(c, thing, amplitude, basis[:4], words[:5])
                    continue
                row["checked_against"] = other
                if amplitude is not None:
                    row["error"] = max(abs(amplitude(b) - found[other][2](b)) for b in basis)
                    continue
                gaps = []
                for w in words:
                    want = _pauli_mean(other, found[other][1], n, w)
                    if want is not None:
                        gaps.append(abs(thing.expectation(w) - want))
                row["error"] = max(gaps) if gaps else None
    return rows


def _single_numbers(c: CircuitIR, thing: Any, amplitude: Callable | None, basis: Sequence[int], words: Sequence[Mapping[int, str]]) -> tuple[str, float | None]:
    from .tensor_a8 import local_expectation, selected_amplitude
    try:
        if amplitude is None:
            return "mean by light cone", max(abs(thing.expectation(w) - local_expectation(c, dict(w), max_qubits=20)) for w in words)
        return "amplitude by contraction", max(abs(amplitude(b) - selected_amplitude(c, b).amplitude) for b in basis)
    except (ResourceLimitExceeded, FeatureNotAvailableError) as exc:
        return f"nothing: {exc}"[:120], None


def _pauli_mean(form: str, thing: Any, n: int, word: Mapping[int, str]) -> float | None:
    if form == "dense":
        from .qnode_a31 import _apply, _paulis
        return float(np.vdot(thing, _apply(_paulis(word, n), thing)).real)
    if form == "basis":
        from .planner_a31 import _mean
        return complex(_mean(thing, word)).real
    if form == "train":
        from .structures_a29 import Train
        return complex(Train.from_terms(n, [(1.0, dict(word))]).expectation(thing)).real
    return None


def bond_growth(*, qubits: int = 12, depths: Sequence[int] = (1, 2, 4, 6, 8, 12, 16), limits: Sequence[int] = (4, 8, 16, 32), seed: int = 0) -> list[dict[str, Any]]:
    """Random neighbour circuits of growing depth: bonds needed, largest tensor, and the error when bonds are cut.

    ``exact`` says what happens when no error is allowed: the largest bond, or the refusal. For each limit the row holds the true
    error (length of the difference of the normalized states, best common phase) and the bound the calculation gave without knowing the truth.
    """
    from .structures_a29 import Train
    if not 2 <= qubits <= 14:
        raise ValidationError("2 to 14 qubits, because the full vector is the reference")
    out = []
    for d in depths:
        c = _bricks(qubits, np.random.default_rng(seed), d)
        psi = c.statevector()
        row: dict[str, Any] = {"depth": d, "schmidt_rank": max(schmidt_ranks(psi)), "possible_rank": 1 << qubits // 2, "cut": {}}
        try:
            t = Train.from_circuit(c, max_bond=32, tolerance=1e-14, exact=True)
            row["exact"], row["largest_tensor_bytes"] = f"bond {t.history['peak_bond']}", max(np.asarray(x).nbytes for x in t.cores)
        except ResourceLimitExceeded as exc:
            row["exact"], row["largest_tensor_bytes"] = f"refused: {exc}", None
        for limit in limits:
            t = Train.from_circuit(c, max_bond=limit, tolerance=0.0)
            v = t.to_dense().reshape(-1)
            v = v / np.linalg.norm(v)
            overlap = np.vdot(v, psi)
            row["cut"][limit] = {"error": float(np.linalg.norm(psi - v * (overlap / abs(overlap) if abs(overlap) > 0 else 1))), "bound": min(2.0, 2 * t.error), "fidelity": float(abs(overlap) ** 2), "peak_bond": t.history["peak_bond"]}
        out.append(row)
    return out


def clifford_study(*, widths: Sequence[int] = (4, 8, 12, 50, 200), layers: int = 10, shots: int = 4000, words: int = 40, seed: int = 0) -> dict[str, Any]:
    """Random Clifford circuits: time to build, memory, every asked Pauli mean, and shot statistics against exact probabilities."""
    from .capability_a21 import _CLIFFORD
    from .qnode_a31 import _apply, _paulis
    from .sampler_a29 import StabilizerState
    rows = []
    for n in widths:
        rng = np.random.default_rng(seed + n)
        c = _clifford(n, rng, layers)
        s, seconds, peak = _measure(lambda: StabilizerState.from_circuit(c))
        start = time.perf_counter()
        counts = s.sample(shots, seed=seed).counts()
        row = {"qubits": n, "gates": len(c), "build_seconds": seconds, "bytes": peak, "dense_bytes": 16 << n, "sample_seconds": time.perf_counter() - start, "means_checked": 0, "means_not_zero": 0, "largest_mean_error": None, "distance_of_samples": None, "expected_distance": None}
        known = [_image(c, int(q)) for q in rng.integers(n, size=words // 2)]  # what Z on one qubit becomes: its mean is exactly +1 or -1
        gaps = [abs(s.expectation(w) - sign) for w, sign in known]
        row["means_checked"], row["means_not_zero"], row["largest_mean_error"] = len(known), len(known), max(gaps)
        if n <= 12:
            psi = c.statevector()
            asked = [{int(q): str(p) for q, p in enumerate(rng.choice(list("IXYZ"), n)) if p != "I"} or {0: "Z"} for _ in range(words // 2)] + [w for w, _ in known]
            exact = [float(np.vdot(psi, _apply(_paulis(w, n), psi)).real) for w in asked]
            row["means_checked"], row["means_not_zero"] = len(asked), sum(abs(x) > .5 for x in exact)
            row["largest_mean_error"] = max(abs(s.expectation(w) - x) for w, x in zip(asked, exact))
            p = np.abs(psi) ** 2
            f = np.zeros(1 << n)
            for k, m in counts.items():
                f[int(k, 2)] = m / shots
            row["distance_of_samples"] = float(np.abs(f - p).sum() / 2)
            row["expected_distance"] = float(np.sqrt(2 * p * (1 - p) / (math.pi * shots)).sum() / 2)  # of a perfect sampler, normal approximation
            row["impossible_results"] = float(f[p < 1e-12].sum())
        rows.append(row)
    try:
        StabilizerState.from_circuit(CircuitIR(1).append("T", [0]))
        refusal = ""  # pragma: no cover - a defect
    except (FeatureNotAvailableError, ValidationError) as exc:
        refusal = str(exc)
    return {"gates": sorted(_CLIFFORD), "refusal_of_T": refusal, "rows": rows}


def _image(c: CircuitIR, q: int) -> tuple[dict[int, str], float]:
    """The Pauli word that Z on qubit q becomes after the circuit, and its sign. It uses the gate matrices only."""
    from .quantum.simulator import instruction_matrix
    table = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
    word, sign = {q: "Z"}, 1.0
    for i in c:
        old = [word.get(a, "I") for a in i.qubits]
        if all(p == "I" for p in old):
            continue
        u, m = np.asarray(instruction_matrix(i)), np.eye(1)
        for p in old:
            m = np.kron(m, table[p])
        m = u @ m @ u.conj().T
        for new in np.ndindex(*(4,) * len(old)):
            t = np.eye(1)
            for k in new:
                t = np.kron(t, table["IXYZ"[k]])
            part = np.trace(t @ m).real / len(m)
            if abs(part) > .5:
                sign *= round(part)
                break
        for a, k in zip(i.qubits, new):
            word[a] = "IXYZ"[k]
    return {a: p for a, p in word.items() if p != "I"}, sign


__all__ = ["FORMS", "FAMILIES", "schmidt_ranks", "family_study", "bond_growth", "clifford_study"]
