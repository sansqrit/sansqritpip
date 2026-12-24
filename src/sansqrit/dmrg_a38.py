"""Ground states with tensor trains (the density matrix renormalisation group), a strong classical method for chains and active spaces.

Any sum of Pauli words is accepted. It is turned into a train of matrices by singular values, so that terms with common
parts are shared. Conserved quantities, such as the number of electrons, are kept by a penalty and checked afterwards.

References: White, Phys. Rev. Lett. 69, 2863 (1992); Schollwoeck, Ann. Phys. 326, 96 (2011).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.observables import PauliSum

_LETTERS = {"I": np.eye(2), "X": np.array([[0.0, 1], [1, 0]]), "Y": np.array([[0.0, 1], [-1, 0]]), "Z": np.diag([1.0, -1])}  # Y without its factor -i


def operator_train(h: PauliSum, *, tolerance: float = 1e-12) -> list[np.ndarray]:
    """The operator as a train of tensors (left, right, out, in); tensor q acts on qubit q."""
    if not isinstance(h, PauliSum) or not h.terms:
        raise ValidationError("a PauliSum with at least one term is required")
    words = [w[::-1] for w in h.terms]
    values = np.array([complex(c) * (-1j) ** w.count("Y") for w, c in h.terms.items()])
    if abs(values.imag).max() <= 1e-14 * max(1.0, abs(values).max()):
        values = values.real
    left, tensors, letters = values[None], [], "IXYZ"
    for q in range(h.n_qubits):
        rest = {w: i for i, w in enumerate(dict.fromkeys(w[1:] for w in words))}
        table = np.zeros((len(left), 4, len(rest)), values.dtype)
        for k, w in enumerate(words):
            table[:, letters.index(w[0]), rest[w[1:]]] += left[:, k]
        flat = table.reshape(-1, len(rest))
        if q == h.n_qubits - 1:
            u, left = flat, np.ones((1, 1))
        else:
            u, s, v = np.linalg.svd(flat, full_matrices=False)
            keep = max(1, int((s > tolerance * max(s[0], 1e-300)).sum()))
            u, left = u[:, :keep], s[:keep, None] * v[:keep]
        tensors.append(np.einsum("apb,pij->abij", u.reshape(len(table), 4, -1), np.stack([_LETTERS[x] for x in letters]), optimize=True))
        words = list(rest)
    return tensors


@dataclass(frozen=True)
class TrainState:
    """Result of :func:`ground_state`."""
    energy: float
    tensors: tuple[np.ndarray, ...]
    converged: bool
    sweeps: tuple[float, ...]
    discarded: float
    variance: float
    bonds: tuple[int, ...]
    entropies: tuple[float, ...]
    conserved: dict[str, float]

    def expectation(self, observable: PauliSum) -> float:
        return float(np.real(_expect(self.tensors, [operator_train(observable)])))

    def vector(self) -> np.ndarray:
        """The full state (at most 16 qubits); qubit 0 is the lowest bit."""
        if len(self.tensors) > 16:
            raise ResourceLimitExceeded("the full state is limited to 16 qubits")
        v = np.ones((1, 1))
        for t in self.tensors:
            v = np.einsum("al,ldr->adr", v, t).transpose(1, 0, 2).reshape(-1, t.shape[2])
        return v[:, 0]


def _expect(state, operators):
    """<state| A B ... |state> for operator trains A, B, ..."""
    env = np.ones((1,) * (len(operators) + 2))
    for q, t in enumerate(state):
        env = np.tensordot(env, t, (-1, 0))  # bra, w1 .. wk, d, r
        for k in range(len(operators) - 1, -1, -1):
            w = operators[k][q]
            env = np.tensordot(env, w, ([k + 1, -2], [0, 3]))  # removes w_k and d; adds new w_k and out
            order = list(range(env.ndim))
            new_w, out = order[-2], order[-1]
            rest = order[:-2]
            rest.insert(k + 1, new_w)
            env = env.transpose(rest[:-1] + [out, rest[-1]])
        env = np.tensordot(t.conj(), env, ([0, 1], [0, -2]))
    return env.reshape(-1)[0]


def _lanczos(apply, start, steps):
    v = start / np.linalg.norm(start)
    basis, alpha, beta = [v], [], []
    for k in range(steps):
        w = apply(basis[-1])
        alpha.append(float(np.real(np.vdot(basis[-1], w))))
        for _ in range(2):
            for b in basis:
                w = w - np.vdot(b, w) * b
        norm = float(np.linalg.norm(w))
        if norm < 1e-10 or k == steps - 1:
            break
        beta.append(norm)
        basis.append(w / norm)
    e, u = np.linalg.eigh(np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1))
    x = sum(c * b for c, b in zip(u[:, 0], basis))
    return float(e[0]), x / np.linalg.norm(x)


def number_operator(qubits: int, wires: Sequence[int] | None = None) -> PauliSum:
    """Number of ones on the given wires: the number of electrons in a Jordan-Wigner picture."""
    wires = list(range(qubits)) if wires is None else list(wires)
    terms = {"I" * qubits: len(wires) / 2}
    for q in wires:
        terms["".join("Z" if k == q else "I" for k in range(qubits - 1, -1, -1))] = -0.5
    return PauliSum(qubits, terms)


def _penalty(h, conserve, strength):
    out = {w: complex(c) for w, c in h.terms.items()}
    n = h.n_qubits
    for name, (op, value) in conserve.items():
        if not isinstance(op, PauliSum) or op.n_qubits != n or any(set(w) - {"I", "Z"} for w in op.terms):
            raise ValidationError(f"{name} must be a sum of words with I and Z only on the same qubits")
        items = [(int("".join("1" if x == "Z" else "0" for x in w), 2), complex(c)) for w, c in op.terms.items()] + [(0, -complex(value))]
        for a, x in items:
            for b, y in items:
                w = format(a ^ b, f"0{n}b").replace("0", "I").replace("1", "Z")
                out[w] = out.get(w, 0) + strength * x * y
    return PauliSum(n, {w: (c.real if abs(c.imag) < 1e-15 else c) for w, c in out.items() if abs(c) > 1e-15})


def ground_state(h: PauliSum, *, bond: int = 32, sweeps: int = 16, tolerance: float = 1e-8, cutoff: float = 1e-12, conserve: Mapping[str, tuple[PauliSum, float]] | None = None,
                 penalty: float | None = None, start: Sequence[int] | None = None, seed: int = 0) -> TrainState:
    """Lowest energy and state with at most ``bond`` numbers between neighbouring qubits.

    ``conserve`` maps a name to (operator, wanted value), for example ``{"electrons": (number_operator(n), 4)}``. The energy never
    includes the penalty.

    ``start`` lists the qubits that are 1 at the beginning, for example the occupied orbitals of the mean field; without it the
    start is random. A small train can end in a higher state of another symmetry. ``variance`` does not show this, because it
    is zero for every eigenstate, so compare several starts and larger bonds.
    """
    n = h.n_qubits
    if n < 2 or type(bond) is not int or not 1 <= bond <= 512 or type(sweeps) is not int or sweeps < 1:
        raise ValidationError("at least two qubits, a bond of 1 to 512 and at least one sweep are required")
    if n > 200:
        raise ResourceLimitExceeded("at most 200 qubits are supported")
    conserve = dict(conserve or {})
    size = sum(abs(c) for w, c in h.terms.items() if set(w) != {"I"})
    w = operator_train(_penalty(h, conserve, penalty if penalty is not None else max(1.0, size / n)) if conserve else h)
    kind = float if all(np.isrealobj(x) for x in w) else complex
    rng = np.random.default_rng(seed)
    ones = None if start is None else list(start)
    if ones is not None and (len(set(ones)) != len(ones) or any(type(q) is not int or not 0 <= q < n for q in ones)):
        raise ValidationError("start must list different qubits")
    widths = [1] + [min(bond, 8, 2 ** min(k, n - k)) for k in range(1, n)] + [1]
    if ones is None:
        a = [rng.normal(size=(widths[k], 2, widths[k + 1])).astype(kind) for k in range(n)]
    else:
        a = [np.eye(2)[int(k in ones)].reshape(1, 2, 1).astype(kind) for k in range(n)]
    for k in range(n - 1, 0, -1):  # every tensor but the first becomes an isometry to the left
        q, r = np.linalg.qr(a[k].reshape(a[k].shape[0], -1).conj().T)
        a[k] = q.conj().T.reshape(-1, 2, a[k].shape[2])
        a[k - 1] = np.tensordot(a[k - 1], r.conj().T, 1)
    a[0] /= np.linalg.norm(a[0])
    left, right = [np.ones((1, 1, 1))] + [None] * n, [None] * n + [np.ones((1, 1, 1))]

    def grow_left(k):
        x = np.tensordot(left[k], a[k], (2, 0))  # bra, w, d, r
        x = np.tensordot(x, w[k], ([1, 2], [0, 3]))  # bra, r, w', out
        left[k + 1] = np.tensordot(a[k].conj(), x, ([0, 1], [0, 3])).transpose(0, 2, 1)

    def grow_right(k):
        x = np.tensordot(a[k], right[k + 1], (2, 2))  # l, d, bra, w
        x = np.tensordot(x, w[k], ([3, 1], [1, 3]))  # l, bra, w', out
        right[k] = np.tensordot(a[k].conj(), x, ([2, 1], [1, 3])).transpose(0, 2, 1)
    for k in range(n - 1, 0, -1):
        grow_right(k)
    history, entropies, converged, lost = [], [0.0] * (n - 1), False, 0.0
    for sweep in range(sweeps):
        lost = 0.0
        width = min(bond, 16 * 2 ** sweep) if sweep < sweeps - 2 else bond
        noise = 0.0 if sweep >= min(5, sweeps - 2) else 0.1 / 8 ** sweep
        for k, forward in [(k, True) for k in range(n - 1)] + [(k, False) for k in range(n - 2, -1, -1)]:
            theta = np.tensordot(a[k], a[k + 1], (2, 0))
            shape = theta.shape

            def apply(v):
                x = np.tensordot(left[k], v.reshape(shape), (2, 0))  # bra, w, d1, d2, r
                x = np.tensordot(x, w[k], ([1, 2], [0, 3]))  # bra, d2, r, w, o1
                x = np.tensordot(x, w[k + 1], ([3, 1], [0, 3]))  # bra, r, o1, w, o2
                return np.tensordot(x, right[k + 2], ([1, 3], [2, 1])).ravel()  # bra, o1, o2, bra'
            e, v = _lanczos(apply, theta.ravel(), 12)
            v = v.reshape(shape)
            if noise:  # White's correction: also keep directions that the Hamiltonian couples to, or a small train gets stuck
                if forward:
                    x = np.tensordot(np.tensordot(left[k], v, (2, 0)), w[k], ([1, 2], [0, 3])).transpose(0, 4, 3, 1, 2).reshape(shape[0] * 2, -1)
                    u = np.linalg.svd(np.hstack([v.reshape(shape[0] * 2, -1), noise / np.linalg.norm(x) * x]), full_matrices=False)[0][:, :width]
                    v = np.tensordot(u @ u.conj().T, v.reshape(shape[0] * 2, -1), 1)
                else:
                    x = np.tensordot(np.tensordot(v, right[k + 2], (3, 2)), w[k + 1], ([4, 2], [1, 3])).transpose(3, 0, 1, 4, 2).reshape(-1, 2 * shape[3])
                    t = np.linalg.svd(np.vstack([v.reshape(-1, 2 * shape[3]), noise / np.linalg.norm(x) * x]), full_matrices=False)[2][:width]
                    v = v.reshape(-1, 2 * shape[3]) @ (t.conj().T @ t)
                kept = (u if forward else t.conj().T), v.reshape(shape[0] * 2, -1) / np.linalg.norm(v)
            u, s, t = np.linalg.svd(v.reshape(shape[0] * 2, -1), full_matrices=False)
            tail = np.cumsum((s ** 2)[::-1])[::-1]
            keep = max(1, min(width, int((tail > cutoff).sum())))
            lost = max(lost, float(tail[keep]) if keep < len(s) else 0.0)
            s = s[:keep] / np.linalg.norm(s[:keep])
            entropies[k] = float(-np.sum(s ** 2 * np.log(np.maximum(s ** 2, 1e-300))))
            if noise and forward:
                a[k], a[k + 1] = kept[0].reshape(shape[0], 2, -1), (kept[0].conj().T @ kept[1]).reshape(-1, 2, shape[3])
                if k < n - 2:
                    grow_left(k)
            elif noise:
                a[k], a[k + 1] = (kept[1] @ kept[0]).reshape(shape[0], 2, -1), kept[0].conj().T.reshape(-1, 2, shape[3])
                grow_right(k + 1)
            elif forward:
                a[k], a[k + 1] = u[:, :keep].reshape(-1, 2, keep), (s[:, None] * t[:keep]).reshape(keep, 2, -1)
                if k < n - 2:
                    grow_left(k)
            else:
                a[k], a[k + 1] = (u[:, :keep] * s).reshape(-1, 2, keep), t[:keep].reshape(keep, 2, -1)
                grow_right(k + 1)
        history.append(e)
        if len(history) > 1 and not noise and width == bond and abs(history[-1] - history[-2]) < tolerance:
            converged = True
            break
    plain = operator_train(h)
    energy = float(np.real(_expect(a, [plain])))
    square = float(np.real(_expect(a, [plain, plain]))) if max(len(x) for x in plain) <= 140 else math.nan
    kept = {name: float(np.real(_expect(a, [operator_train(op)]))) for name, (op, _) in conserve.items()}
    if any(abs(kept[name] - value) > 1e-3 for name, (_, value) in conserve.items()):
        converged = False
    return TrainState(energy, tuple(a), converged, tuple(history), lost, max(0.0, square - energy ** 2) if square == square else square,
                      tuple(x.shape[2] for x in a[:-1]), tuple(entropies), kept)


def bond_study(h: PauliSum, bonds: Sequence[int] = (4, 8, 16, 32), *, reference: float | None = None, **options) -> list[dict[str, Any]]:
    """Energy, discarded weight and variance for growing trains; errors against ``reference`` when it is known."""
    import time
    rows = []
    for m in bonds:
        began = time.perf_counter()
        r = ground_state(h, bond=m, **options)
        rows.append({"bond": m, "energy": r.energy, "error": None if reference is None else r.energy - reference, "discarded": r.discarded, "variance": r.variance,
                     "converged": r.converged, "seconds": time.perf_counter() - began, "numbers_stored": sum(t.size for t in r.tensors)})
    return rows


__all__ = ["TrainState", "bond_study", "ground_state", "number_operator", "operator_train"]
