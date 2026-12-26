"""Integrals over Gaussian functions for the elements H to Ne, and their exact derivatives.

A function is a sum of terms c x^i y^j z^k exp(-a r^2) around one centre. The derivative of such a function with
respect to its centre, an exponent or a coefficient is again such a sum. So one formula gives the integrals, the
slopes for moving atoms and the slopes for changing the basis set; nothing is differentiated numerically.

Method: McMurchie and Davidson, J. Comput. Phys. 26, 218 (1978), with whole classes of products done as arrays.
Basis sets come from the Basis Set Exchange; source, licence and citations are in ``data/basis_sets_a38.json``.
Lengths are in bohr and energies in hartree.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from importlib import resources
from typing import Any, NamedTuple, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError

ELEMENTS = ("H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne")
CHARGES = {s: i + 1 for i, s in enumerate(ELEMENTS)}
MASSES = {"H": 1.00782503, "He": 4.00260325, "Li": 7.01600344, "Be": 9.01218307, "B": 11.0093054, "C": 12.0, "N": 14.0030740,
          "O": 15.9949146, "F": 18.9984032, "Ne": 19.9924402}
MAX_FUNCTIONS = 90
# Real solid harmonics as polynomials {(i, j, k): coefficient}; the overall factor follows from normalisation.
_SPHERICAL = {
    0: [{(0, 0, 0): 1}],
    1: [{(1, 0, 0): 1}, {(0, 1, 0): 1}, {(0, 0, 1): 1}],
    2: [{(1, 1, 0): 1}, {(0, 1, 1): 1}, {(0, 0, 2): 2, (2, 0, 0): -1, (0, 2, 0): -1}, {(1, 0, 1): 1}, {(2, 0, 0): 1, (0, 2, 0): -1}],
    3: [{(0, 3, 0): -1, (2, 1, 0): 3}, {(1, 1, 1): 1}, {(0, 1, 2): 4, (2, 1, 0): -1, (0, 3, 0): -1}, {(0, 0, 3): 2, (2, 0, 1): -3, (0, 2, 1): -3},
        {(1, 0, 2): 4, (3, 0, 0): -1, (1, 2, 0): -1}, {(2, 0, 1): 1, (0, 2, 1): -1}, {(3, 0, 0): 1, (1, 2, 0): -3}],
}


@lru_cache(maxsize=1)
def _library() -> dict[str, Any]:
    return json.loads(resources.files("sansqrit").joinpath("data/basis_sets_a38.json").read_text(encoding="utf-8"))


def basis_sets() -> dict[str, dict[str, Any]]:
    """Names of the basis sets with the number of functions of every element."""
    out = {}
    for name, s in _library()["sets"].items():
        size = {e: sum((2 * l + 1) if s["spherical"] else (l + 1) * (l + 2) // 2 for l, *_ in shells) for e, shells in s["elements"].items()}
        out[name] = {"functions": size, "spherical": s["spherical"], "source": _library()["source"]}
    return out


class Gaussian(NamedTuple):
    """A contracted function: ``coefficients[k] x^i y^j z^k exp(-exponents[k] r^2)`` summed over k, with ``powers[k] = (i, j, k)``."""
    atom: int
    centre: tuple[float, float, float]
    coefficients: np.ndarray
    exponents: np.ndarray
    powers: tuple[tuple[int, int, int], ...]
    shell: int = -1
    degree: int = 0


def _tidy(f: Gaussian, terms: Sequence[tuple[float, float, tuple[int, int, int]]]) -> Gaussian:
    merged: dict[tuple[float, tuple[int, int, int]], float] = {}
    for c, a, p in terms:
        if c:
            merged[a, p] = merged.get((a, p), 0.0) + c
    keys = list(merged) or [(float(f.exponents[0]), (0, 0, 0))]
    return f._replace(coefficients=np.array([merged.get(k, 0.0) for k in keys]), exponents=np.array([a for a, _ in keys]), powers=tuple(p for _, p in keys))


def _step(p, axis, by):
    q = list(p)
    q[axis] += by
    return tuple(q)


def _terms(f):
    return zip(map(float, f.coefficients), map(float, f.exponents), f.powers)


def moved(f: Gaussian, axis: int) -> Gaussian:
    """Derivative of the function with respect to its centre."""
    out = []
    for c, a, p in _terms(f):
        out.append((2 * a * c, a, _step(p, axis, 1)))
        if p[axis]:
            out.append((-p[axis] * c, a, _step(p, axis, -1)))
    return _tidy(f, out)


def laplacian(f: Gaussian) -> Gaussian:
    out = []
    for c, a, p in _terms(f):
        for x in range(3):
            l = p[x]
            out += [(4 * a * a * c, a, _step(p, x, 2)), (-2 * a * (2 * l + 1) * c, a, p)]
            if l > 1:
                out.append((l * (l - 1) * c, a, _step(p, x, -2)))
    return _tidy(f, out)


def times(f: Gaussian, axis: int) -> Gaussian:
    """The function multiplied by the coordinate ``axis``, measured from the origin."""
    return _tidy(f, [t for c, a, p in _terms(f) for t in ((c, a, _step(p, axis, 1)), (c * f.centre[axis], a, p))])


# ------------------------------------------------------------------ products of functions
@lru_cache(maxsize=None)
def _hermites(order: int):
    out = [(t, u, n - t - u) for n in range(order + 1) for t in range(n, -1, -1) for u in range(n - t, -1, -1)]
    return out, {k: i for i, k in enumerate(out)}


def boys(order: int, x: np.ndarray) -> np.ndarray:
    """F_n(x) for n = 0 .. order, along a new first axis."""
    from scipy.special import gammainc, gammaln
    x = np.asarray(x, float)
    out = np.empty((order + 1,) + x.shape)
    n, small = order, x < 1e-7
    safe = np.where(small, 1.0, x)
    out[n] = np.where(small, 1 / (2 * n + 1) - x / (2 * n + 3), 0.5 * math.exp(gammaln(n + 0.5)) * gammainc(n + 0.5, safe) / safe ** (n + 0.5))
    fall = np.exp(-x)
    for k in range(order, 0, -1):
        out[k - 1] = (2 * x * out[k] + fall) / (2 * k - 1)
    return out


def _coulomb_hermite(order: int, alpha: np.ndarray, r: np.ndarray) -> np.ndarray:
    """R_tuv for t + u + v <= order; ``r`` has the three coordinates first."""
    table = boys(order, alpha * (r[0] ** 2 + r[1] ** 2 + r[2] ** 2))
    level: dict[tuple[int, int, int], np.ndarray] = {}
    for n in range(order, -1, -1):
        now = {(0, 0, 0): (-2 * alpha) ** n * table[n]}
        for t, u, v in _hermites(order - n)[0][1:]:
            axis = 0 if t else 1 if u else 2
            down = _step((t, u, v), axis, -1)
            value = r[axis] * level[down]
            if down[axis]:
                value = value + down[axis] * level[_step(down, axis, -1)]
            now[t, u, v] = value
        level = now
    return np.stack([level[k] for k in _hermites(order)[0]])


def _expansion(la: int, lb: int, a, b, d):
    """Hermite coefficients e[i][j][t] of x_A^i x_B^j for arrays of exponents and distances A - B along one axis."""
    p = a + b
    pa, pb = -b / p * d, a / p * d
    zero = np.zeros_like(p)
    e = {(0, 0): [np.exp(-a * b / p * d * d)]}

    def raised(old, shift):
        get = lambda t: old[t] if 0 <= t < len(old) else zero
        return [get(t - 1) / (2 * p) + shift * get(t) + (t + 1) * get(t + 1) for t in range(len(old) + 1)]
    for i in range(1, la + 1):
        e[i, 0] = raised(e[i - 1, 0], pa)
    for i in range(la + 1):
        for j in range(1, lb + 1):
            e[i, j] = raised(e[i, j - 1], pb)
    return e


def _sites(functions, by_centre: bool = False):
    """Coefficients by (centre, exponent) site, grouped by the largest power that occurs there and, if asked, by centre."""
    power: dict[tuple, int] = {}
    for f in functions:
        for a, p in zip(f.exponents, f.powers):
            key = (f.centre, float(a))
            power[key] = max(power.get(key, 0), sum(p))
    out = {}
    group = {k: (l, k[0] if by_centre else ()) for k, l in power.items()}
    for g in sorted(set(group.values())):
        l, keys = g[0], [k for k in power if group[k] == g]
        where = {k: i for i, k in enumerate(keys)}
        index = _hermites(l)[1]
        table = np.zeros((len(functions), len(keys), len(index)))
        for m, f in enumerate(functions):
            for c, a, p in zip(f.coefficients, f.exponents, f.powers):
                k = where.get((f.centre, float(a)))
                if k is not None:
                    table[m, k, index[p]] += c
        out[g] = (np.array([k[0] for k in keys]), np.array([k[1] for k in keys]), table)
    return out


class _Block(NamedTuple):
    order: int
    p: np.ndarray
    centre: np.ndarray
    weight: np.ndarray  # function pair, site pair, Hermite index
    rows: np.ndarray  # which function pairs the rows of ``weight`` are
    size: int  # number of all function pairs


def products(bra: Sequence[Gaussian], ket: Sequence[Gaussian] | None = None) -> list[_Block]:
    """Hermite expansion of all products. With one list, pairs (i, j) with i >= j in the order of ``numpy.tril_indices``."""
    same = ket is None
    left = _sites(bra, True)
    right = left if ket is None else _sites(ket, True)
    if same:
        fi, gi = np.tril_indices(len(bra))
    else:
        fi, gi = (x.ravel() for x in np.indices((len(bra), len(ket))))
    out = []
    for ga, (ra, ea, ca) in left.items():
        for gb, (rb, eb, cb) in right.items():
            if same and gb < ga:
                continue
            la, lb = ga[0], gb[0]
            ia, ib = np.triu_indices(len(ea)) if same and ga == gb else (x.ravel() for x in np.indices((len(ea), len(eb))))
            a, b, d = ea[ia], eb[ib], ra[ia] - rb[ib]
            keep = a * b / (a + b) * (d * d).sum(1) < 45
            ia, ib, a, b, d = ia[keep], ib[keep], a[keep], b[keep], d[keep]
            if not len(ia):
                continue
            order = la + lb
            names, index = _hermites(order)
            axes = [_expansion(la, lb, a, b, d[:, x]) for x in range(3)]
            here, there = ca.any((1, 2)), cb.any((1, 2))
            used = here[fi] & there[gi]
            if same:
                used |= there[fi] & here[gi]
            rows = np.nonzero(used)[0]
            f, g = fi[rows], gi[rows]
            weight = np.zeros((len(rows), len(ia), len(names)))
            for m, pa in enumerate(_hermites(la)[0]):
                for n, pb in enumerate(_hermites(lb)[0]):
                    w = ca[f][:, ia, m] * cb[g][:, ib, n]
                    if same:
                        w += ca[g][:, ia, m] * cb[f][:, ib, n] * (1.0 if ga != gb else (ia != ib))
                    if not w.any():
                        continue
                    ex, ey, ez = (axes[x][pa[x], pb[x]] for x in range(3))
                    for t, x in enumerate(ex):
                        for u, y in enumerate(ey):
                            for v, z in enumerate(ez):
                                weight[:, :, index[t, u, v]] += w * (x * y * z)
            p = a + b
            out.append(_Block(order, p, (a[:, None] * ra[ia] + b[:, None] * rb[ib]) / p[:, None], weight, rows, len(fi)))
    return out


def overlaps(blocks: Sequence[_Block]) -> np.ndarray:
    total = np.zeros(blocks[0].size)
    for b in blocks:
        total[b.rows] += b.weight[:, :, 0] @ (math.pi / b.p) ** 1.5
    return total


def attraction(blocks: Sequence[_Block], charges, places) -> np.ndarray:
    """Attraction by point charges, one value per pair of functions."""
    total = np.zeros(blocks[0].size)
    for b in blocks:
        for z, c in zip(charges, places):
            r = _coulomb_hermite(b.order, b.p, (b.centre - c).T)
            total[b.rows] -= z * np.einsum("fnh,hn->f", b.weight, r * (2 * math.pi / b.p), optimize=True)
    return total


def attraction_forces(blocks: Sequence[_Block], charges, places, density) -> np.ndarray:
    """Derivative of the attraction energy with respect to each charge's place; ``density`` weights the function pairs."""
    out = np.zeros((len(charges), 3))
    for b in blocks:
        w = np.tensordot(density[b.rows], b.weight, 1) * (2 * math.pi / b.p)[:, None]
        names, index = _hermites(b.order)
        up = _hermites(b.order + 1)[1]
        for k, (z, c) in enumerate(zip(charges, places)):
            r = _coulomb_hermite(b.order + 1, b.p, (b.centre - c).T)
            for x in range(3):
                out[k, x] += z * sum(w[:, i] @ r[up[_step(h, x, 1)]] for i, h in enumerate(names))
    return out


def repulsion(bra: Sequence[_Block], ket: Sequence[_Block] | None = None, *, work: int = 6_000_000) -> np.ndarray:
    """(ab|cd) for all pairs of ``bra`` and ``ket``; with one argument the matrix is symmetric and half the work is done."""
    same = ket is None
    other = bra if ket is None else ket
    total = np.zeros((bra[0].size, other[0].size))
    for i, a in enumerate(bra):
        names_a = _hermites(a.order)[0]
        for j, b in enumerate(other):
            if same and j < i:
                continue
            names_b = _hermites(b.order)[0]
            order = a.order + b.order
            index = _hermites(order)[1]
            sign = np.array([(-1.0) ** sum(h) for h in names_b])
            right = (b.weight * sign).reshape(len(b.rows), -1)
            size = max(1, work // (len(b.p) * max(len(index), len(names_a) * len(names_b))))
            part = np.zeros((len(a.rows), len(b.rows)))
            for start in range(0, len(a.p), size):
                pick = slice(start, start + size)
                p, q = a.p[pick][:, None], b.p[None]
                r = _coulomb_hermite(order, p * q / (p + q), (a.centre[pick][:, None] - b.centre[None]).transpose(2, 0, 1))
                r *= 2 * math.pi ** 2.5 / (p * q * np.sqrt(p + q))
                m = r[[[index[x[0] + y[0], x[1] + y[1], x[2] + y[2]] for y in names_b] for x in names_a]]
                m = m.transpose(2, 0, 3, 1).reshape(m.shape[0] * m.shape[2], -1)
                part += a.weight[:, pick].reshape(len(a.rows), -1) @ (m @ right.T)
            total[np.ix_(a.rows, b.rows)] += part
            if same and i != j:
                total[np.ix_(b.rows, a.rows)] += part.T
    return total


# ------------------------------------------------------------------ molecules
def functions(symbols: Sequence[str], places: np.ndarray, basis: str = "STO-3G", *, changes: dict | None = None) -> list[Gaussian]:
    """Normalised functions of the molecule, places in bohr. ``changes`` maps (element, shell) to other exponents and coefficients."""
    sets = {k.upper(): k for k in _library()["sets"]}
    if not isinstance(basis, str) or basis.upper() not in sets:
        raise ValidationError(f"the basis set must be one of {', '.join(sets.values())}")
    s = _library()["sets"][sets[basis.upper()]]
    out: list[Gaussian] = []
    for atom, (e, r) in enumerate(zip(symbols, places)):
        for number, (l, exponents, coefficients) in enumerate(s["elements"][e]):
            if changes and (e, number) in changes:
                exponents, coefficients = changes[e, number]
            shapes = _SPHERICAL[l] if s["spherical"] or l < 2 else [{(i, j, l - i - j): 1} for i in range(l, -1, -1) for j in range(l - i, -1, -1)]
            for shape in shapes:
                terms = [(c * a ** ((2 * l + 3) / 4) * w, a, p) for a, c in zip(exponents, coefficients) for p, w in shape.items()]
                f = _tidy(Gaussian(atom, tuple(map(float, r)), np.ones(1), np.ones(1), ((0, 0, 0),), number, l), terms)
                out.append(f._replace(coefficients=f.coefficients / math.sqrt(float(overlaps(products([f]))[0]))))
    if len(out) > MAX_FUNCTIONS:
        raise ResourceLimitExceeded(f"{len(out)} basis functions; at most {MAX_FUNCTIONS} are supported. Use fewer atoms or a smaller basis set.")
    return out


def parameter_slope(f: Gaussian, kind: str, index: int) -> Gaussian:
    """Derivative of a function with respect to one of its exponents or coefficients, apart from its normalisation.

    Normalisation changes the function by a multiple of itself, which has no effect on any energy.
    """
    exponents = list(dict.fromkeys(map(float, f.exponents)))
    if kind not in ("exponent", "coefficient") or not 0 <= index < len(exponents):
        raise ValidationError("choose 'exponent' or 'coefficient' and the number of a primitive")
    a = exponents[index]
    out = []
    for c, b, p in _terms(f):
        if b != a:
            continue
        if kind == "coefficient":
            out.append((c, a, p))  # divided by the coefficient by the caller
        else:
            out.append(((2 * f.degree + 3) / (4 * a) * c, a, p))
            out += [(-c, a, _step(p, x, 2)) for x in range(3)]
    return _tidy(f, out)


def unpack(values: np.ndarray, n: int) -> np.ndarray:
    """Symmetric matrix from the values of the pairs i >= j."""
    m = np.zeros((n, n) + values.shape[1:])
    i, j = np.tril_indices(n)
    m[i, j] = values
    m[j, i] = values
    return m


def integrals(fs: Sequence[Gaussian], charges, places) -> dict[str, Any]:
    """Overlap, kinetic energy, attraction, dipole and repulsion integrals. The repulsion is a matrix over pairs i >= j."""
    n, pairs = len(fs), products(fs)
    kinetic = -0.5 * overlaps(products(fs, [laplacian(f) for f in fs])).reshape(n, n)
    dipole = np.stack([overlaps(products(fs, [times(f, x) for f in fs])).reshape(n, n) for x in range(3)])
    return {"overlap": unpack(overlaps(pairs), n), "kinetic": (kinetic + kinetic.T) / 2, "attraction": unpack(attraction(pairs, charges, places), n),
            "dipole": dipole, "repulsion": repulsion(pairs)}


def values_at(fs: Sequence[Gaussian], points: np.ndarray) -> np.ndarray:
    """Values of the functions at points in space, one row per function."""
    out = np.zeros((len(fs), len(points)))
    for (l, _), (centres, exponents, table) in _sites(fs).items():
        for centre in {tuple(c) for c in centres}:
            here = np.nonzero((centres == centre).all(1))[0]
            r = points - np.array(centre)
            radial = np.exp(-np.outer(exponents[here], (r * r).sum(1)))
            for m, (i, j, k) in enumerate(_hermites(l)[0]):
                w = table[:, here, m]
                used = np.nonzero(w.any(1))[0]
                if len(used):
                    out[used] += (w[used] @ radial) * (r[:, 0] ** i * r[:, 1] ** j * r[:, 2] ** k)
    return out


__all__ = ["CHARGES", "ELEMENTS", "Gaussian", "MASSES", "attraction", "attraction_forces", "basis_sets", "boys", "functions", "integrals", "laplacian",
           "moved", "overlaps", "parameter_slope", "products", "repulsion", "times", "unpack", "values_at"]
