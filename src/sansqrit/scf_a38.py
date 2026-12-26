"""Hartree-Fock and density functionals for small molecules, with exact slopes for atoms and for the basis set.

Methods: ``HF``, ``LDA`` (Slater exchange with correlation of Vosko, Wilk and Nusair, their fifth form), ``PBE`` and
``PBE0``. Electrons may be unpaired. The slope of the Hartree-Fock energy is exact for atoms and for each exponent and
coefficient of the basis set. For density functionals slopes are not offered.

Places are in angstrom unless ``units="bohr"``; energies are in hartree.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Sequence

import numpy as np

from .errors import ValidationError
from .gaussian_a38 import (CHARGES, ELEMENTS, Gaussian, attraction, attraction_forces, functions, integrals, laplacian, moved, overlaps, parameter_slope,
                           products, repulsion, unpack, values_at)

BOHR = 0.529177210903
METHODS = ("HF", "LDA", "PBE", "PBE0")
_RADII = {"H": 0.35, "He": 0.35, "Li": 1.45, "Be": 1.05, "B": 0.85, "C": 0.70, "N": 0.65, "O": 0.60, "F": 0.50, "Ne": 0.45}


def check_molecule(symbols, places, units="angstrom") -> tuple[tuple[str, ...], np.ndarray]:
    """Checked symbols and places in bohr."""
    symbols = tuple(symbols)
    unknown = sorted({str(s) for s in symbols} - set(ELEMENTS))
    if not symbols or unknown:
        raise ValidationError(f"no basis data for {', '.join(unknown)}; elements from H to Ne are supported" if unknown else "a molecule needs at least one atom")
    try:
        r = np.asarray(places, float)
    except (TypeError, ValueError):
        r = np.zeros(0)
    if r.shape != (len(symbols), 3) or not np.isfinite(r).all():
        raise ValidationError("one place with three coordinates per atom is required")
    if units not in ("angstrom", "bohr"):
        raise ValidationError("units must be 'angstrom' or 'bohr'")
    r = r / BOHR if units == "angstrom" else r.copy()
    gap = np.linalg.norm(r[:, None] - r[None], axis=2) + 1e9 * np.eye(len(r))
    if gap.min() < 0.2:
        raise ValidationError("two atoms are closer than 0.1 angstrom")
    return symbols, r


def nuclear_energy(charges, r) -> float:
    return float(sum(charges[i] * charges[j] / np.linalg.norm(r[i] - r[j]) for i in range(len(r)) for j in range(i)))


# ------------------------------------------------------------------ density functionals
def _slater(ra, rb):
    c = -0.75 * (3 / math.pi) ** (1 / 3)
    return sum(0.5 * c * (2 * r) ** (4 / 3) for r in (ra, rb))


def _f(zeta):
    return ((1 + zeta) ** (4 / 3) + (1 - zeta) ** (4 / 3) - 2) / (2 ** (4 / 3) - 2)


def _vwn(ra, rb):
    rho = ra + rb
    x = (3 / (4 * math.pi * rho)) ** (1 / 6)
    zeta = (ra - rb) / rho

    def part(a, x0, b, c):
        q, big, at = math.sqrt(4 * c - b * b), x * x + b * x + c, x0 * x0 + b * x0 + c
        turn = np.arctan(q / (2 * x + b))
        return a * (np.log(x * x / big) + 2 * b / q * turn - b * x0 / at * (np.log((x - x0) ** 2 / big) + 2 * (b + 2 * x0) / q * turn))
    para, ferro = part(0.0310907, -0.10498, 3.72744, 12.9352), part(0.01554535, -0.32500, 7.06042, 18.0578)
    stiff = part(-1 / (6 * math.pi ** 2), -0.0047584, 1.13107, 13.0045)
    curve = 4 / (9 * (2 ** (1 / 3) - 1))
    return rho * (para + stiff * _f(zeta) / curve * (1 - zeta ** 4) + (ferro - para) * _f(zeta) * zeta ** 4)


def _pw92(rs, zeta):
    def g(a, a1, b1, b2, b3, b4):
        s = np.sqrt(rs)
        return -2 * a * (1 + a1 * rs) * np.log(1 + 1 / (2 * a * (b1 * s + b2 * rs + b3 * rs * s + b4 * rs * rs)))
    para = g(0.0310906908696549, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)
    ferro = g(0.01554534543482745, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)
    stiff = -g(0.0168868639404, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)
    return para + stiff * _f(zeta) / 1.709920934161365617 * (1 - zeta ** 4) + (ferro - para) * _f(zeta) * zeta ** 4


def _pbe_exchange(r, s):
    """Exchange of one spin with its slopes for the density and for the squared gradient."""
    kappa, mu = 0.804, 0.2195149727645171
    front, scale = -0.375 * (3 / math.pi) ** (1 / 3), 1 / (4 * (3 * math.pi ** 2) ** (2 / 3))
    rho, root = 2 * r, np.cbrt(2 * r)
    s2 = 4 * s * scale / (rho * rho * root * root)
    below = 1 + mu * s2 / kappa
    f, df = 1 + kappa - kappa / below, mu / below ** 2
    return front * rho * root * f, front * 8 / 3 * root * (f - 2 * s2 * df), 4 * front * scale * df / (rho * root)


def _pbe_correlation(ra, rb, grad2):
    beta, gamma = 0.06672455060314922, (1 - math.log(2)) / math.pi ** 2
    rho = ra + rb
    zeta = (ra - rb) / rho
    ec = _pw92((3 / (4 * math.pi * rho)) ** (1 / 3), zeta)
    phi3 = (((1 + zeta) ** (2 / 3) + (1 - zeta) ** (2 / 3)) / 2) ** 3
    ks2 = 4 * (3 * math.pi ** 2 * rho) ** (1 / 3) / math.pi
    t2 = grad2 / (4 * phi3 ** (2 / 3) * ks2 * rho * rho)
    a = beta / gamma / np.expm1(-ec / (gamma * phi3))
    return rho * (ec + gamma * phi3 * np.log(1 + beta / gamma * t2 * (1 + a * t2) / (1 + a * t2 + (a * t2) ** 2)))


def _exchange_correlation(method, ra, rb, saa, sab, sbb, same=False):
    """Energy per volume and its derivatives with respect to the five inputs, by complex steps where no formula is written out.

    ``same`` says that both spins agree, so that the slopes for one of them are enough.
    """
    h = 1e-30
    if method == "LDA":
        f, inputs = lambda a, b: _slater(a, b) + _vwn(a, b), [ra, rb]
    else:
        f, inputs = _pbe_correlation, [ra, rb, saa + 2 * sab + sbb]
    found = {i: f(*[v + 1j * h if k == i else v + 0j for k, v in enumerate(inputs)]) for i in range(len(inputs)) if not (same and i == 1)}
    value, d = np.real(found[0]), {i: np.imag(v) / h for i, v in found.items()}
    if same:
        d[1] = d[0]
    if method == "LDA":
        return value, [d[0], d[1]] + [np.zeros_like(ra)] * 3
    share = 0.75 if method == "PBE0" else 1.0
    up = _pbe_exchange(ra, saa)
    down = up if same else _pbe_exchange(rb, sbb)
    return value + share * (up[0] + down[0]), [d[0] + share * up[1], d[1] + share * down[1], d[2] + share * up[2], 2 * d[2], d[2] + share * down[2]]


def _grid(symbols, r, radial=60, angular=20):
    """Becke's division of space with a Chebyshev rule in the distance and a product rule on spheres."""
    points, weights = [], []
    k = np.arange(1, radial + 1)
    x = np.cos(math.pi * k / (radial + 1))
    wx = math.pi / (radial + 1) * np.sin(math.pi * k / (radial + 1)) ** 2 / np.sqrt(1 - x * x)

    def sphere(n):
        z, wz = np.polynomial.legendre.leggauss(n)
        angle = 2 * math.pi * (np.arange(2 * n) + 0.5) / (2 * n)
        s = np.sqrt(1 - z * z)
        return (np.stack([np.outer(s, np.cos(angle)), np.outer(s, np.sin(angle)), np.outer(z, np.ones(2 * n))], -1).reshape(-1, 3),
                np.repeat(wz, 2 * n) * math.pi / n)
    coarse, fine = sphere(max(4, angular // 3)), sphere(angular)
    gap = np.linalg.norm(r[:, None] - r[None], axis=2)
    for atom, s in enumerate(symbols):
        scale = _RADII[s] / BOHR * (1.0 if s == "H" else 0.5)
        distance = scale * (1 + x) / (1 - x)
        w = wx * 2 * scale / (1 - x) ** 2 * distance ** 2
        for d, v in zip(distance, w):
            if v < 1e-14 or d > 25:
                continue
            u, wu = coarse if d < 0.25 * scale else fine
            points.append(r[atom] + d * u)
            weights.append((atom, v * wu))
    p = np.concatenate(points)
    owner = np.concatenate([np.full(len(w), a) for a, w in weights])
    w = np.concatenate([w for _, w in weights])
    if len(r) > 1:
        far = np.linalg.norm(p[:, None] - r[None], axis=2)
        cell = np.ones((len(p), len(r)))
        for i in range(len(r)):
            for j in range(len(r)):
                if i != j:
                    m = (far[:, i] - far[:, j]) / gap[i, j]
                    for _ in range(3):
                        m = 1.5 * m - 0.5 * m ** 3
                    cell[:, i] *= 0.5 * (1 - m)
        w = w * cell[np.arange(len(p)), owner] / cell.sum(1)
    keep = np.abs(w) > 1e-13
    return p[keep], w[keep]


# ------------------------------------------------------------------ the solution
@dataclass
class Solution:
    """Result of :func:`solve_scf`. Matrices have one entry for spin up and one for spin down."""
    symbols: tuple[str, ...]
    places: np.ndarray  # bohr
    basis: str
    method: str
    charge: int
    unpaired: int
    energy: float
    converged: bool
    iterations: int
    orbitals: np.ndarray
    orbital_energies: np.ndarray
    occupied: tuple[int, int]
    density: np.ndarray
    ints: dict[str, Any] = field(repr=False)
    basis_functions: list[Gaussian] = field(repr=False)
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def restricted(self) -> bool:
        return self.occupied[0] == self.occupied[1] and bool(np.allclose(self.orbitals[0], self.orbitals[1]))

    @property
    def dipole(self) -> np.ndarray:
        """Dipole moment in atomic units; for ions it is measured from the origin."""
        charges = np.array([CHARGES[s] for s in self.symbols], float)
        return charges @ self.places - np.einsum("xmn,mn->x", self.ints["dipole"], self.density.sum(0))


class _Repulsion:
    """Coulomb and exchange matrices from the packed integrals."""

    def __init__(self, packed, n):
        self.g, self.n = packed, n
        i, j = np.tril_indices(n)
        self.where = np.zeros((n, n), int)
        self.where[i, j] = self.where[j, i] = np.arange(len(i))
        self.i, self.j, self.double = i, j, np.where(i == j, 1.0, 2.0)

    def coulomb(self, d):
        return unpack(self.g @ (d[self.i, self.j] * self.double), self.n)

    def exchange(self, c):
        """``c`` holds occupied orbitals in columns."""
        k = np.zeros((self.n, self.n))
        if c.shape[1]:
            for m in range(self.n):
                half = c.T @ self.g[self.where[m]]
                k[m] = np.einsum("oln,no->l", half[:, self.where], c, optimize=True)
        return (k + k.T) / 2


@lru_cache(maxsize=64)
def _atom_density(element: str, basis: str) -> np.ndarray:
    """Spherical density of a free atom with electrons spread evenly over degenerate orbitals: a start for the molecule."""
    fs = functions([element], np.zeros((1, 3)), basis)
    n, z = len(fs), CHARGES[element]
    ints = integrals(fs, [z], np.zeros((1, 3)))
    h, two = ints["kinetic"] + ints["attraction"], _Repulsion(ints["repulsion"], n)
    s, u = np.linalg.eigh(ints["overlap"])
    x = u / np.sqrt(s)
    f, d = h, np.zeros((n, n))
    for step in range(60):
        e, c = np.linalg.eigh(x.T @ f @ x)
        c, left, share, k = x @ c, float(z), np.zeros(n), 0
        while left > 1e-12:
            group = np.nonzero(abs(e - e[k]) < 1e-5)[0]
            share[group] = min(2.0, left / len(group))
            left -= share[group].sum()
            k = group[-1] + 1
        new = (c * share) @ c.T
        if abs(new - d).max() < 1e-6:
            break
        d = new if step == 0 else 0.5 * (d + new)
        root = c * np.sqrt(share)
        w, v = np.linalg.eigh(d) if step else (None, None)
        root = root if w is None else v * np.sqrt(np.maximum(w, 0))
        f = h + two.coulomb(d) - 0.5 * two.exchange(root)
    return d


def _start(symbols, basis, n):
    d, at = np.zeros((n, n)), 0
    for s in symbols:
        part = _atom_density(s, basis)
        d[at:at + len(part), at:at + len(part)] = part
        at += len(part)
    return d


def solve_scf(symbols: Sequence[str], places, basis: str = "STO-3G", *, method: str = "HF", charge: int = 0, unpaired: int = 0, units: str = "angstrom",
              max_iterations: int = 150, tolerance: float = 1e-8, start: np.ndarray | None = None, broken_symmetry: bool = False, grid: tuple[int, int] = (60, 20),
              changes: dict | None = None) -> Solution:
    """Ground state in the mean field.

    ``unpaired`` is the number of unpaired electrons. With 0 both spins share their orbitals, unless ``broken_symmetry`` asks for
    different ones (needed when a bond is stretched). ``tolerance`` limits the largest entry of the commutator of Fock
    and density matrix. A run that does not converge returns with ``converged`` false.
    """
    symbols, r = check_molecule(symbols, places, units)
    names = {m.upper(): m for m in METHODS}
    if not isinstance(method, str) or method.upper() not in names:
        raise ValidationError(f"method must be one of {', '.join(METHODS)}")
    method = names[method.upper()]
    charges = [CHARGES[s] for s in symbols]
    electrons = sum(charges) - charge
    if any(type(v) is not int for v in (charge, unpaired)) or electrons < 1 or not 0 <= unpaired <= electrons or (electrons - unpaired) % 2:
        raise ValidationError(f"{electrons} electrons cannot have {unpaired} unpaired ones")
    up, down = (electrons + unpaired) // 2, (electrons - unpaired) // 2
    fs = functions(symbols, r, basis, changes=changes)
    n = len(fs)
    if up > n:
        raise ValidationError("the basis set has too few functions for the electrons")
    ints = integrals(fs, charges, r)
    s, h, two = ints["overlap"], ints["kinetic"] + ints["attraction"], _Repulsion(ints["repulsion"], n)
    values, vectors = np.linalg.eigh(s)
    keep = values > 1e-8
    x = vectors[:, keep] / np.sqrt(values[keep])
    same = up == down and not broken_symmetry
    share = 0.0 if method in ("LDA", "PBE") else 0.25 if method == "PBE0" else 1.0
    if method != "HF":
        points, weights = _grid(symbols, r, *grid)
        ao = values_at(fs, points)
        slopes = [-values_at([moved(f, a) for f in fs], points) for a in range(3)] if method != "LDA" else None
    d0 = _start(symbols, basis, n) if start is None else None
    if start is not None:
        density = np.array(start, float)
        if density.shape != (2, n, n):
            raise ValidationError("the start must be the density of a molecule with the same basis functions")
    else:
        density = np.stack([d0 * up / sum(charges), d0 * down / sum(charges)])
    energy, converged, orbitals, levels = 0.0, False, np.zeros((2, n, x.shape[1])), np.zeros((2, x.shape[1]))
    nuclei, focks, errors, occupied = nuclear_energy(charges, r), [], [], (up, down)
    count = last = 0.0
    for iteration in range(1, max_iterations + 1):
        j = two.coulomb(density.sum(0))
        f = np.stack([h + j, h + j])
        energy = nuclei + float(np.sum(density.sum(0) * (h + 0.5 * j)))
        if share:
            for spin in range(2):
                if spin and same:
                    k = k_up
                elif iteration == 1:
                    w, v = np.linalg.eigh(density[spin])
                    k = two.exchange((v * np.sqrt(np.maximum(w, 0)))[:, w > 1e-10])
                else:
                    k = two.exchange(orbitals[spin][:, :occupied[spin]])
                k_up = k
                f[spin] -= share * k
                energy -= 0.5 * share * float(np.sum(density[spin] * k))
        if method != "HF":
            rho, grad = [], []
            for spin in range(2):
                if spin and same:
                    rho.append(rho[0]), grad.append(grad[0])
                    continue
                half = density[spin] @ ao
                rho.append(np.einsum("mg,mg->g", ao, half))
                grad.append(np.stack([2 * np.einsum("mg,mg->g", g, half) for g in slopes]) if slopes else np.zeros((3, len(points))))
            count = float(weights @ (rho[0] + rho[1])) - electrons
            on = rho[0] + rho[1] > 1e-11
            ra, rb = (np.maximum(v[on], 1e-14) for v in rho)
            ga, gb = grad[0][:, on], grad[1][:, on]
            e, v = _exchange_correlation(method, ra, rb, (ga * ga).sum(0), (ga * gb).sum(0), (gb * gb).sum(0), same)
            w = weights[on]
            energy += float(w @ e)
            for spin, own, other, first, cross in ((0, ga, gb, v[2], v[3]), (1, gb, ga, v[4], v[3])):
                if spin and same:
                    f[1] += part
                    break
                left = 0.5 * w * v[spin] * ao[:, on]
                if slopes:
                    for a in range(3):
                        left = left + w * (2 * first * own[a] + cross * other[a]) * slopes[a][:, on]
                part = left @ ao[:, on].T
                part = part + part.T
                f[spin] += part
        error = np.stack([x.T @ (f[k] @ density[k] @ s - s @ density[k] @ f[k]) @ x for k in range(2)])
        focks.append(f)
        errors.append(error)
        focks, errors = focks[-8:], errors[-8:]
        size = float(abs(error).max())
        # A grid is not quite round, so an open-shell atom can turn on it without end while its energy stands still.
        if iteration > 1 and (size < tolerance or method != "HF" and iteration > 25 and size < 1e-4 and abs(energy - last) < 1e-9):
            converged = True
        last = energy
        if len(focks) > 1 and not converged:
            m = len(focks)
            b = np.full((m + 1, m + 1), -1.0)
            b[m, m] = 0
            b[:m, :m] = [[np.sum(p * q) for q in errors] for p in errors]
            scale = b[:m, :m].max() or 1.0
            b[:m, :m] /= scale
            c = np.linalg.lstsq(b, np.r_[np.zeros(m), -1.0], rcond=None)[0][:m]
            f = np.tensordot(c, np.stack(focks), 1)
        if iteration > 30 and not converged:  # lift the empty orbitals so that electrons stop jumping between levels
            f = f + 0.3 * np.stack([s - s @ density[k] @ s for k in range(2)])
        for spin in range(2):
            if spin and same:
                orbitals[1], levels[1] = orbitals[0], levels[0]
                break
            levels[spin], c = np.linalg.eigh(x.T @ f[spin] @ x)
            orbitals[spin] = x @ c
        if iteration == 1 and broken_symmetry and up == down and down and up < orbitals.shape[2]:
            a, b = orbitals[0][:, up - 1].copy(), orbitals[0][:, up].copy()
            for spin, sign in ((0, 1), (1, -1)):  # turn the frontier orbitals of the two spins towards different atoms
                orbitals[spin][:, up - 1], orbitals[spin][:, up] = (a + sign * b) / math.sqrt(2), (b - sign * a) / math.sqrt(2)
            focks, errors = [], []  # the symmetric start must not enter the extrapolation
        if converged:
            break
        density = np.stack([orbitals[k][:, :occupied[k]] @ orbitals[k][:, :occupied[k]].T for k in range(2)])
    spin_square = (unpaired / 2) * (unpaired / 2 + 1) + down - float(np.sum((orbitals[0][:, :up].T @ s @ orbitals[1][:, :down]) ** 2))
    report = {"functions": n, "electrons": electrons, "commutator": size, "spin_square": spin_square, "nuclear_energy": nuclei, "changes": dict(changes or {})}
    if method != "HF":
        report |= {"grid_points": len(points), "grid_electron_error": count}
    return Solution(symbols, r, basis, method, charge, unpaired, energy, converged, iteration, orbitals.copy(), levels.copy(), occupied, density, ints, fs, report)


# ------------------------------------------------------------------ slopes
def _change(result: Solution, derived: Sequence[tuple[int, Gaussian]]) -> np.ndarray:
    """Slope of the energy when function m changes along ``f``, for every (m, f) in ``derived``."""
    fs, n = result.basis_functions, len(result.basis_functions)
    ds, d = result.density, result.density.sum(0)
    charges = [CHARGES[s] for s in result.symbols]
    w = sum((result.orbitals[k][:, :m] * result.orbital_energies[k][:m]) @ result.orbitals[k][:, :m].T for k, m in enumerate(result.occupied))
    which = np.array([m for m, _ in derived])
    new = [f for _, f in derived]
    pairs = products(new, fs)
    shape = (len(new), n)
    one = -0.5 * overlaps(products(new, [laplacian(f) for f in fs])).reshape(shape) + attraction(pairs, charges, result.places).reshape(shape)
    out = 2 * np.sum(d[which] * one, 1) - 2 * np.sum(w[which] * overlaps(pairs).reshape(shape), 1)
    two = _Repulsion(np.zeros((0, 0)), n)
    ket = products(fs)
    packed = d[two.i, two.j] * two.double
    step = max(1, 12_000_000 // (n * len(two.i)))
    for at in range(0, len(new), step):
        part = new[at:at + step]
        g = repulsion(products(part, fs), ket).reshape(len(part), n, -1)
        for k, m in enumerate(which[at:at + step]):
            out[at + k] += 2 * float(d[m] @ (g[k] @ packed))
            full = g[k][:, two.where]
            out[at + k] -= 2 * sum(float(np.einsum("vls,s,lv->", full, ds[spin][m], ds[spin], optimize=True)) for spin in range(2))
    return out


def _ready(result):
    if not isinstance(result, Solution) or result.method != "HF":
        raise ValidationError("exact slopes are available for Hartree-Fock results; use energy differences for density functionals")
    if not result.converged:
        raise ValidationError("the self-consistent field did not converge, so its slope has no meaning")


def atom_slopes(result: Solution) -> np.ndarray:
    """Slope of the energy in hartree per bohr for every atom and direction."""
    _ready(result)
    fs = result.basis_functions
    derived = [(m, moved(f, a)) for m, f in enumerate(fs) for a in range(3)]
    slopes = _change(result, derived).reshape(-1, 3)
    out = np.zeros((len(result.symbols), 3))
    for m, f in enumerate(fs):
        out[f.atom] += slopes[m]
    i, j = np.tril_indices(len(fs))
    charges = [CHARGES[s] for s in result.symbols]
    d = result.density.sum(0)
    out += attraction_forces(products(fs), charges, result.places, d[i, j] * np.where(i == j, 1.0, 2.0))
    for a in range(len(charges)):
        for b in range(len(charges)):
            if a != b:
                gap = result.places[a] - result.places[b]
                out[a] -= charges[a] * charges[b] * gap / np.linalg.norm(gap) ** 3
    return out


def basis_slopes(result: Solution) -> dict[tuple[str, int], dict[str, np.ndarray]]:
    """Slope of the energy for every exponent and coefficient, by (element, shell). Atoms of one element share their basis set."""
    _ready(result)
    derived, names = [], []
    for m, f in enumerate(result.basis_functions):
        exponents = list(dict.fromkeys(map(float, f.exponents)))
        for k in range(len(exponents)):
            for kind in ("exponent", "coefficient"):
                derived.append((m, parameter_slope(f, kind, k)))
                names.append((result.symbols[f.atom], f.shell, kind, k, len(exponents)))
    out: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for (element, shell, kind, k, size), v in zip(names, _change(result, derived)):
        out.setdefault((element, shell), {x: np.zeros(size) for x in ("exponent", "coefficient")})[kind][k] += v
    for (element, shell), v in out.items():  # slopes were taken along c times the primitive
        v["coefficient"] = v["coefficient"] / np.array(shell_parameters(result, element, shell)[1])
    return out


def shell_parameters(result: Solution, element: str, shell: int) -> tuple[list[float], list[float]]:
    from .gaussian_a38 import _library
    name = {k.upper(): k for k in _library()["sets"]}[result.basis.upper()]
    changed = result.report.get("changes", {})
    if (element, shell) in changed:
        return changed[element, shell]
    _, exponents, coefficients = _library()["sets"][name]["elements"][element][shell]
    return list(exponents), list(coefficients)


__all__ = ["BOHR", "METHODS", "Solution", "atom_slopes", "basis_slopes", "check_molecule", "nuclear_energy", "shell_parameters", "solve_scf"]
