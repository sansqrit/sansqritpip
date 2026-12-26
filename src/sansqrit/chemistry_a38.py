"""Chemistry in few calls: molecules, energies, shapes, reactions, motion, errors, and the matching problem for a quantum computer.

Places are in angstrom and energies in hartree unless a name says otherwise. Molecules may contain H to Ne. The integrals,
mean field and correlation methods are the package's own (``gaussian_a38``, ``scf_a38``, ``correlation_a38``).
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, replace
from itertools import product
from typing import Any, Mapping, Sequence

import numpy as np

from .correlation_a38 import Determinants, ccsd, core_orbitals, mp2, orbital_integrals
from .errors import ResourceLimitExceeded, ValidationError
from .gaussian_a38 import CHARGES, MASSES, basis_sets, functions, overlaps, products, unpack
from .scf_a38 import BOHR, METHODS, Solution, atom_slopes, basis_slopes, check_molecule, shell_parameters, solve_scf

KCAL = 627.509474063  # kcal/mol per hartree
KJ = 2625.49963948
EV = 27.211386245988
ELECTRON_MASSES = 1822.888486209  # per atomic mass unit
WAVENUMBER = 219474.6313632  # cm^-1 per hartree
KELVIN = 3.1668115634556e-6  # hartree per kelvin
ALL_METHODS = METHODS + ("MP2", "CCSD", "CCSD(T)", "FCI")
BASIS_ORDER = ("STO-3G", "6-31G", "6-31G*", "cc-pVDZ", "cc-pVTZ")


# ------------------------------------------------------------------ molecules and files
@dataclass(frozen=True)
class Molecule:
    """Atoms with places in angstrom, the charge and the number of unpaired electrons."""
    symbols: tuple[str, ...]
    places: tuple[tuple[float, float, float], ...]
    charge: int = 0
    unpaired: int = 0
    name: str = ""

    def __post_init__(self):
        symbols, r = check_molecule(self.symbols, self.places)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "places", tuple(tuple(float(v) for v in row) for row in np.asarray(self.places, float)))
        electrons = sum(CHARGES[s] for s in symbols) - self.charge if type(self.charge) is int else 0
        if type(self.unpaired) is not int or electrons < 1 or not 0 <= self.unpaired <= electrons or (electrons - self.unpaired) % 2:
            raise ValidationError(f"{electrons} electrons cannot have {self.unpaired} unpaired ones")

    @property
    def electrons(self) -> int:
        return sum(CHARGES[s] for s in self.symbols) - self.charge

    @property
    def masses(self) -> np.ndarray:
        """Masses of the most common isotopes in electron masses."""
        return np.array([MASSES[s] for s in self.symbols]) * ELECTRON_MASSES

    def at(self, places) -> "Molecule":
        return replace(self, places=tuple(tuple(map(float, row)) for row in np.asarray(places, float)))

    def distance(self, a: int, b: int) -> float:
        return float(np.linalg.norm(np.subtract(self.places[a], self.places[b])))

    def angle(self, a: int, b: int, c: int) -> float:
        """Angle at atom b in degrees."""
        u, v = (np.subtract(self.places[k], self.places[b]) for k in (a, c))
        return float(math.degrees(math.acos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))

    def to_xyz(self) -> str:
        note = f"charge={self.charge} unpaired={self.unpaired}" + (f" {self.name}" if self.name else "")
        return "\n".join([str(len(self.symbols)), note] + [f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in zip(self.symbols, self.places)]) + "\n"


def read_molecule(text: str, *, charge: int | None = None, unpaired: int | None = None) -> Molecule:
    """A molecule from XYZ text or from an SDF record (V2000).

    SDF records with charges, isotopes or other property lines are refused. XYZ text written by ``to_xyz`` carries charge and unpaired electrons in its second line. Otherwise they are 0 unless given,
    and an odd number of electrons is refused.
    """
    from .data_a13 import parse_sdf_v2000
    from .quantum.chemistry import read_xyz
    if not isinstance(text, str):
        raise ValidationError("text of an XYZ or SDF file is required")
    lines = text.splitlines()
    if len(lines) > 3 and "V2000" in lines[3]:
        found = parse_sdf_v2000(text)
        symbols, places, note = [a["element"] for a in found["atoms"]], [a["xyz"] for a in found["atoms"]], ""
    else:
        found = read_xyz(text.rstrip("\n"))
        symbols, places, note = found["symbols"], found["positions"], found["comment"]
    said = {k: int(v) for k, v in re.findall(r"\b(charge|unpaired)=(-?\d+)\b", note)}
    for key, value in (("charge", charge), ("unpaired", unpaired)):
        if value is not None and key in said and said[key] != value:
            raise ValidationError(f"the file says {key}={said[key]}, the call says {value}")
        if value is not None:
            said[key] = value
    return Molecule(tuple(symbols), tuple(map(tuple, places)), said.get("charge", 0), said.get("unpaired", 0))


def write_fcidump(one, two, electrons: int, *, constant: float = 0.0, unpaired: int = 0, cutoff: float = 1e-14) -> str:
    """Integrals in the text format FCIDUMP that other chemistry programs read. ``two`` is (ij|kl)."""
    h, g = np.asarray(one, float), np.asarray(two, float)
    n = len(h)
    if h.shape != (n, n) or g.shape != (n,) * 4 or not np.allclose(h, h.T) or not np.allclose(g, g.transpose(2, 3, 0, 1)) or not np.allclose(g, g.transpose(1, 0, 2, 3)):
        raise ValidationError("integrals must be real and symmetric")
    out = [f"&FCI NORB={n},NELEC={electrons},MS2={unpaired},", "  ORBSYM=" + "1," * n, "  ISYM=1,", "&END"]
    line = lambda v, *k: f"{v:24.16E}" + "".join(f"{x:5d}" for x in k)
    for i in range(n):
        for j in range(i + 1):
            for k in range(i + 1):
                for l in range((j if k == i else k) + 1):
                    if abs(g[i, j, k, l]) > cutoff:
                        out.append(line(g[i, j, k, l], i + 1, j + 1, k + 1, l + 1))
    out += [line(h[i, j], i + 1, j + 1, 0, 0) for i in range(n) for j in range(i + 1) if abs(h[i, j]) > cutoff]
    return "\n".join(out + [line(constant, 0, 0, 0, 0)]) + "\n"


def read_fcidump(text: str, *, max_orbitals: int = 40) -> dict[str, Any]:
    """Integrals from FCIDUMP text (real, eightfold symmetry). Lines of orbital energies are ignored."""
    parts = re.split(r"(?im)^\s*(?:&END|/)\s*$", text, maxsplit=1) if isinstance(text, str) else []
    if len(parts) != 2 or "&FCI" not in parts[0].upper():
        raise ValidationError("this is not FCIDUMP text")
    head = {k.upper(): int(v) for k, v in re.findall(r"(?i)\b(NORB|NELEC|MS2|IUHF)\s*=\s*(-?\d+)", parts[0])}
    n = head.get("NORB", 0)
    if head.get("IUHF"):
        raise ValidationError("different orbitals for different spins are not supported")
    if not 1 <= n <= max_orbitals or not 0 < head.get("NELEC", 0) <= 2 * n:
        raise ValidationError(f"NORB must be between 1 and {max_orbitals} and NELEC must fit")
    h, g, constant = np.zeros((n, n)), np.zeros((n,) * 4), 0.0
    for number, row in enumerate(parts[1].split("\n"), parts[0].count("\n") + 1):
        if not row.strip():
            continue
        try:
            value, *k = row.replace("D", "E").replace("d", "e").split()
            value, (i, j, a, b) = float(value), (int(x) - 1 for x in k)
        except ValueError:
            raise ValidationError(f"line {number} is not a value with four orbital numbers") from None
        if not math.isfinite(value) or not all(-1 <= x < n for x in (i, j, a, b)):
            raise ValidationError(f"line {number} has a value or an orbital number that is not allowed")
        if min(i, j, a, b) >= 0:
            for p, q in ((i, j), (j, i)):
                for r, s in ((a, b), (b, a)):
                    g[p, q, r, s] = g[r, s, p, q] = value
        elif i >= 0 and j >= 0 and a == b == -1:
            h[i, j] = h[j, i] = value
        elif i == j == a == b == -1:
            constant = value
        elif not (i >= 0 and j == a == b == -1):
            raise ValidationError(f"line {number} mixes orbital numbers and zeros in a way the format does not have")
    return {"one": h, "two": g, "constant": constant, "electrons": head["NELEC"], "unpaired": head.get("MS2", 0), "orbitals": n}


# ------------------------------------------------------------------ energies
def _method(name):
    names = {m.upper(): m for m in ALL_METHODS}
    if not isinstance(name, str) or name.upper() not in names:
        raise ValidationError(f"method must be one of {', '.join(ALL_METHODS)}")
    return names[name.upper()]


def mean_field(mol: Molecule, basis: str = "STO-3G", *, method: str = "HF", **options) -> Solution:
    """Hartree-Fock or density functional result of a molecule; see :func:`sansqrit.scf_a38.solve_scf`."""
    return solve_scf(mol.symbols, mol.places, basis, method=method, charge=mol.charge, unpaired=mol.unpaired, **options)


def energy(mol: Molecule, method: str = "HF", basis: str = "STO-3G", *, freeze_core: bool = True, **options) -> dict[str, Any]:
    """Energy with one of HF, LDA, PBE, PBE0, MP2, CCSD, CCSD(T) and FCI. A run that does not converge raises an error."""
    method, began = _method(method), time.perf_counter()
    first = mean_field(mol, basis, method=method if method in METHODS else "HF", **options)
    if not first.converged:
        raise ValidationError(f"the mean field of {mol.name or 'the molecule'} did not converge; try broken_symmetry=True, another start or another basis set")
    frozen = core_orbitals(first) if freeze_core and method not in METHODS else 0
    size = len(first.basis_functions)
    out = {"method": method, "basis": first.basis, "functions": size, "frozen_orbitals": frozen, "mean_field": first.energy}
    if method in METHODS:
        out["energy"] = first.energy
    elif first.orbitals.shape[2] == first.occupied[0] or first.occupied[1] == frozen and first.occupied[0] - frozen <= 1:
        out["energy"] = first.energy  # one active electron or no empty orbital: the mean field is exact
    elif method == "MP2":
        out["energy"] = mp2(first, frozen=frozen)["energy"]
    elif method == "FCI":
        m = orbital_integrals(first, frozen=frozen)
        space = Determinants(m["one"], m["two"], m["alpha"], m["beta"], constant=m["constant"])
        e, _, ok = space.lowest_of_spin(mol.unpaired)
        out |= {"energy": e, "determinants": len(space)}
        if not ok:
            raise ValidationError("the exact diagonalisation did not converge")
    else:
        run = ccsd(first, frozen=frozen, triples=method == "CCSD(T)")
        if not run["converged"]:
            raise ValidationError("the coupled-cluster equations did not converge")
        out |= {"energy": run["energy_t"] if method == "CCSD(T)" else run["energy"], "t1_size": run["t1_size"]}
    return out | {"seconds": time.perf_counter() - began}


def slopes(mol: Molecule, method: str = "HF", basis: str = "STO-3G", *, step: float = 0.005, **options) -> np.ndarray:
    """Slope of the energy in hartree per bohr: exact for Hartree-Fock, central differences for the other methods."""
    if _method(method) == "HF":
        return atom_slopes(mean_field(mol, basis, **options))
    r = np.array(mol.places)
    out = np.zeros_like(r)
    for k in np.ndindex(r.shape):
        ends = []
        for sign in (1, -1):
            p = r.copy()
            p[k] += sign * step * BOHR
            ends.append(energy(mol.at(p), method, basis, **options)["energy"])
        out[k] = (ends[0] - ends[1]) / (2 * step)
    return out


def tune_basis(mol: Molecule, element: str, shell: int, *, basis: str = "STO-3G", max_iterations: int = 60) -> dict[str, Any]:
    """Change exponents and coefficients of one shell until the Hartree-Fock energy of the molecule is lowest.

    The slopes are exact. A basis set tuned for one molecule is not better for others.
    """
    from scipy.optimize import minimize
    first = mean_field(mol, basis)
    exponents, coefficients = map(np.array, shell_parameters(first, element, shell))
    size = len(exponents)

    def cost(x):
        found = mean_field(mol, basis, changes={(element, shell): (list(np.exp(x[:size])), list(x[size:]))})
        g = basis_slopes(found)[element, shell]
        return found.energy, np.r_[g["exponent"] * np.exp(x[:size]), g["coefficient"]]
    r = minimize(cost, np.r_[np.log(exponents), coefficients], jac=True, method="BFGS", options={"maxiter": max_iterations, "gtol": 1e-6})
    return {"energy": float(r.fun), "start_energy": first.energy, "exponents": np.exp(r.x[:size]), "coefficients": r.x[size:], "largest_slope": float(abs(r.jac).max()),
            "iterations": int(r.nit)}


# ------------------------------------------------------------------ basis sets
def choose_basis(measure, *, tolerance: float, candidates: Sequence[str] = BASIS_ORDER, max_functions: int | None = None, molecules: Sequence[Molecule] = ()) -> dict[str, Any]:
    """Smallest basis set whose value of ``measure(basis)`` is within ``tolerance`` of the largest one tried.

    Every candidate is computed, so the choice is made for a cheap method and then used with an expensive one. The largest
    basis set has an error of its own; for correlated energies ``extrapolate`` estimates it.
    """
    sizes = basis_sets()
    known = {k.upper(): k for k in sizes}
    if not isinstance(tolerance, (int, float)) or not tolerance > 0:
        raise ValidationError("tolerance must be positive")
    names = []
    for c in candidates:
        if str(c).upper() not in known:
            raise ValidationError(f"unknown basis set {c!r}; available: {', '.join(sizes)}")
        names.append(known[c.upper()])
    rows = []
    for name in names:
        count = max((sum(sizes[name]["functions"][s] for s in m.symbols) for m in molecules), default=None)
        if max_functions is not None and count is not None and count > max_functions:
            rows.append({"basis": name, "functions": count, "value": None, "note": "too large"})
            continue
        began = time.perf_counter()
        rows.append({"basis": name, "functions": count, "value": float(measure(name)), "seconds": time.perf_counter() - began})
    done = [r for r in rows if r["value"] is not None]
    if len(done) < 2:
        raise ValidationError("at least two basis sets must fit within the limits")
    best = done[-1]["value"]
    for r in done:
        r["difference"] = r["value"] - best
    fit = next(r for r in done if all(abs(q["difference"]) <= tolerance for q in done[done.index(r):]))
    return {"basis": fit["basis"], "reference": done[-1]["basis"], "tolerance": tolerance, "rows": rows,
            "warning": "no smaller basis set is within the tolerance" if fit is done[-1] else None}


def extrapolate(double: float, triple: float) -> float:
    """Correlation energy at the limit of large basis sets from cc-pVDZ and cc-pVTZ, assuming an error of 1/L^3."""
    return (27 * triple - 8 * double) / 19


# ------------------------------------------------------------------ shapes and vibrations
def optimise(mol: Molecule, method: str = "HF", basis: str = "STO-3G", *, tolerance: float = 1e-4, max_steps: int = 60, **options) -> dict[str, Any]:
    """Move the atoms downhill until no slope exceeds ``tolerance`` (hartree per bohr). Finds the nearest minimum, not the lowest one."""
    if not tolerance > 0 or type(max_steps) is not int or max_steps < 1:
        raise ValidationError("tolerance and max_steps must be positive")
    r = np.array(mol.places) / BOHR
    inverse, history = np.eye(r.size) * 0.7, []
    state = energy(mol, method, basis, **options)["energy"]
    g = slopes(mol, method, basis, **options).ravel()
    for step in range(max_steps + 1):
        history.append({"energy": state, "largest_slope": float(abs(g).max())})
        if abs(g).max() < tolerance or step == max_steps:
            break
        move = -inverse @ g
        if move @ g >= 0:
            inverse, move = np.eye(r.size) * 0.7, -0.7 * g
        move *= min(1.0, 0.3 / abs(move).max())
        for _ in range(8):
            new = r + move.reshape(r.shape)
            there = mol.at(new * BOHR)
            value = energy(there, method, basis, **options)["energy"]
            if value < state + 1e-9:
                break
            move = move / 3
        else:
            break
        after = slopes(there, method, basis, **options).ravel()
        y, rho = after - g, move @ (after - g)
        if rho > 1e-10:
            a = np.eye(r.size) - np.outer(move, y) / rho
            inverse = a @ inverse @ a.T + np.outer(move, move) / rho
        r, g, state = new, after, value
    return {"molecule": mol.at(r * BOHR), "energy": state, "converged": bool(abs(g).max() < tolerance), "steps": len(history) - 1, "history": history, "method": _method(method), "basis": basis}


def _free_motions(mol):
    """Directions in which the whole molecule moves or turns, in mass-weighted coordinates."""
    m, r = np.sqrt(mol.masses), np.array(mol.places) / BOHR
    r = r - (mol.masses @ r) / mol.masses.sum()
    rows = [np.outer(m, e) for e in np.eye(3)] + [m[:, None] * np.cross(e, r) for e in np.eye(3)]
    u, s, _ = np.linalg.svd(np.array([x.ravel() for x in rows]).T, full_matrices=False)
    return u[:, s > 1e-6 * s[0]]


def vibrations(mol: Molecule, method: str = "HF", basis: str = "STO-3G", *, step: float = 0.005, **options) -> dict[str, Any]:
    """Harmonic frequencies in 1/cm; imaginary ones are given as negative numbers. Meaningful at a point without slope."""
    r = np.array(mol.places) / BOHR
    h = np.zeros((r.size, r.size))
    for k in range(r.size):
        ends = []
        for sign in (1, -1):
            p = r.ravel().copy()
            p[k] += sign * step
            ends.append(slopes(mol.at(p.reshape(r.shape) * BOHR), method, basis, **options).ravel())
        h[k] = (ends[0] - ends[1]) / (2 * step)
    h = (h + h.T) / 2
    root = np.repeat(np.sqrt(mol.masses), 3)
    free = _free_motions(mol)
    keep = np.linalg.svd(np.eye(r.size) - free @ free.T)[0][:, :r.size - free.shape[1]]
    values, vectors = np.linalg.eigh(keep.T @ (h / np.outer(root, root)) @ keep)
    waves = np.sign(values) * np.sqrt(abs(values)) * WAVENUMBER
    here = slopes(mol, method, basis, **options)
    return {"frequencies": waves, "modes": ((keep @ vectors) / root[:, None]).T.reshape(-1, len(r), 3), "zero_point_energy": float(waves[waves > 0].sum() / 2 / WAVENUMBER),
            "imaginary": int((waves < 0).sum()), "largest_slope": float(abs(here).max()), "second_derivatives": h}


def transition_state(mol: Molecule, method: str = "HF", basis: str = "STO-3G", *, tolerance: float = 1e-4, max_steps: int = 40, **options) -> dict[str, Any]:
    """Saddle point near a guess: uphill along the softest vibration, downhill along all others. It must have one imaginary frequency."""
    r = np.array(mol.places) / BOHR
    h, direction = None, None
    for step in range(max_steps + 1):
        here = mol.at(r * BOHR)
        g = slopes(here, method, basis, **options).ravel()
        if abs(g).max() < tolerance or step == max_steps:
            break
        if h is None or step % 4 == 0:
            h = vibrations(here, method, basis, **options)["second_derivatives"]
        else:  # Bofill's update between full evaluations
            y = g - before - h @ move
            a, b = np.outer(y, y) / (y @ move), (np.outer(y, move) + np.outer(move, y)) / (move @ move) - (y @ move) * np.outer(move, move) / (move @ move) ** 2
            phi = (y @ move) ** 2 / ((y @ y) * (move @ move))
            h = h + phi * a + (1 - phi) * b
        values, v = np.linalg.eigh(h)
        used = [k for k in np.argsort(values) if abs(values[k]) > 1e-3]
        up = used[0] if direction is None else max(used, key=lambda k: abs(v[:, k] @ direction))
        direction = v[:, up]
        move = np.zeros(r.size)
        for k in used:
            slope = g @ v[:, k]
            move += (slope if k == up else -slope) / max(abs(values[k]), 0.02) * v[:, k]
        move *= min(1.0, 0.25 / abs(move).max())
        before, r = g, r + move.reshape(r.shape)
    found = vibrations(here, method, basis, **options)
    return {"molecule": here, "energy": energy(here, method, basis, **options)["energy"], "converged": bool(abs(g).max() < tolerance) and found["imaginary"] == 1,
            "steps": step, "frequencies": found["frequencies"], "imaginary": found["imaginary"], "largest_slope": float(abs(g).max())}


def thermal_correction(mol: Molecule, frequencies, temperature: float = 298.15) -> float:
    """Enthalpy above the bottom of the energy well in hartree: ideal gas, rigid rotation, harmonic vibration."""
    if not temperature > 0:
        raise ValidationError("the temperature must be positive")
    t = KELVIN * temperature
    w = np.asarray(frequencies, float) / WAVENUMBER
    if len(w) and w.min() <= 0:
        raise ValidationError("all frequencies must be real; this is not a minimum")
    atoms = len(mol.symbols)
    turning = 0.0 if atoms == 1 else 1.0 if len(w) == 3 * atoms - 5 else 1.5
    return float(2.5 * t + turning * t + np.sum(w / 2 + w / np.expm1(w / t)))


# ------------------------------------------------------------------ reactions
def _side(text):
    out: dict[str, int] = {}
    for part in re.split(r"\s+\+\s+", text.strip()):
        m = re.fullmatch(r"\s*(?:(\d+)\s+)?(\S.*?)\s*", part)
        if not m or int(m[1] or 1) < 1:
            raise ValidationError(f"cannot read {part.strip()!r}; write reactions like 'N2 + 3 H2 -> 2 NH3'")
        out[m[2]] = out.get(m[2], 0) + int(m[1] or 1)
    return out


def balance(reaction: str, molecules: Mapping[str, Molecule]) -> dict[str, int]:
    """Net number of every molecule (negative for those used up). Atoms and charge must agree on both sides."""
    sides = str(reaction).split("->")
    if len(sides) != 2:
        raise ValidationError("write reactions like 'N2 + 3 H2 -> 2 NH3'")
    net: dict[str, int] = {}
    for sign, side in zip((-1, 1), map(_side, sides)):
        for name, count in side.items():
            if name not in molecules:
                raise ValidationError(f"no molecule named {name!r} was given")
            net[name] = net.get(name, 0) + sign * count
    total: dict[str, int] = {}
    for name, count in net.items():
        for s in molecules[name].symbols:
            total[s] = total.get(s, 0) + count
        total["charge"] = total.get("charge", 0) + count * molecules[name].charge
    wrong = {k: v for k, v in total.items() if v}
    if wrong:
        raise ValidationError(f"the reaction is not balanced: {wrong} more on the right side")
    return {k: v for k, v in net.items() if v}


def reaction_energy(reaction: str, molecules: Mapping[str, Molecule], method: str = "HF", basis: str = "STO-3G", *, temperature: float | None = None,
                    vibration_method: tuple[str, str] = ("HF", "6-31G*"), **options) -> dict[str, Any]:
    """Energy of a reaction; with ``temperature`` also its enthalpy, from harmonic frequencies at the shapes that are lowest for ``vibration_method``."""
    net = balance(reaction, molecules)
    rows = {name: energy(molecules[name], method, basis, **options) for name in net}
    change = sum(c * rows[name]["energy"] for name, c in net.items())
    out = {"reaction": reaction, "method": _method(method), "basis": basis, "energy": change, "kj_per_mol": change * KJ, "kcal_per_mol": change * KCAL,
           "molecules": rows, "net": net, "seconds": sum(r["seconds"] for r in rows.values())}
    if temperature is not None:
        extra = {}
        for name in net:
            m = molecules[name]
            if len(m.symbols) == 1:
                extra[name] = thermal_correction(m, [], temperature)
                continue
            shape = optimise(m, *vibration_method)["molecule"]
            extra[name] = thermal_correction(shape, vibrations(shape, *vibration_method)["frequencies"], temperature)
        h = change + sum(c * extra[name] for name, c in net.items())
        out |= {"temperature": temperature, "enthalpy_kj_per_mol": h * KJ, "thermal_corrections": extra}
    return out


# ------------------------------------------------------------------ errors
def combine_errors(terms: Mapping[str, tuple[float, float]], weights: Mapping[str, float], *, correlation: Mapping[tuple[str, str], float] | None = None) -> dict[str, float]:
    """Weighted sum of values with standard errors. Errors are independent unless ``correlation`` gives a coefficient for a pair."""
    names = list(weights)
    if not names or any(k not in terms for k in names) or any(not (math.isfinite(terms[k][0]) and terms[k][1] >= 0) for k in names):
        raise ValidationError("every weighted name needs a value and an error of at least 0")
    c = np.eye(len(names))
    for (a, b), v in (correlation or {}).items():
        if a not in names or b not in names or a == b or not -1 <= v <= 1:
            raise ValidationError("correlations are given for pairs of weighted names, between -1 and 1")
        c[names.index(a), names.index(b)] = c[names.index(b), names.index(a)] = v
    if np.linalg.eigvalsh(c)[0] < -1e-9:
        raise ValidationError("these correlations contradict each other")
    w = np.array([weights[k] * terms[k][1] for k in names])
    return {"value": float(sum(weights[k] * terms[k][0] for k in names)), "error": float(math.sqrt(max(0.0, w @ c @ w)))}


def rate(barrier: float, error: float = 0.0, *, temperature: float = 298.15, order: int = 1, level: float = 0.95) -> dict[str, float]:
    """Eyring rate constant in 1/s for a free-energy barrier in hartree, with the interval that the error of the barrier causes.

    The rate depends exponentially on the barrier, so its error is not symmetric: the mean is larger than the median.
    """
    from scipy.special import erfinv
    if not (math.isfinite(barrier) and error >= 0 and temperature > 0 and 0 < level < 1) or order != 1:
        raise ValidationError("a finite barrier, an error of at least 0, a positive temperature and a level between 0 and 1 are required; only order 1 is supported")
    t, planck = KELVIN * temperature, 2.418884326509e-17 * 2 * math.pi  # hartree seconds
    k = t / planck * math.exp(-barrier / t)
    spread = error / t
    z = math.sqrt(2) * float(erfinv(level))
    return {"rate": k, "low": k * math.exp(-z * spread), "high": k * math.exp(z * spread), "mean": k * math.exp(spread ** 2 / 2), "factor": math.exp(z * spread), "level": level}


def sampled_energy(hamiltonian, state, shots: int, *, seed: int = 0) -> dict[str, float]:
    """Energy and its standard error from simulated measurements, with terms that can be read together measured together.

    Shots are spread over the settings in proportion to the size of their terms.
    """
    psi = np.asarray(state, complex).ravel()
    n = hamiltonian.n_qubits
    if psi.size != 1 << n or abs(np.vdot(psi, psi).real - 1) > 1e-8:
        raise ValidationError("a normalised state of the Hamiltonian's qubits is required")
    groups = [[w for w in g if set(w) != {"I"}] for g in hamiltonian.qubitwise_commuting_groups()]
    groups = [g for g in groups if g]
    constant = float(np.real(hamiltonian.terms.get("I" * n, 0.0)))
    if type(shots) is not int or shots < 2 * len(groups):
        raise ValidationError(f"at least {2 * len(groups)} shots are needed for {len(groups)} settings")
    weight = np.array([math.sqrt(sum(abs(hamiltonian.terms[w]) ** 2 for w in g)) for g in groups])
    each = np.maximum(2, np.floor(shots * weight / weight.sum()).astype(int))
    rng, value, variance = np.random.default_rng(seed), constant, 0.0
    turn = {"X": np.array([[1, 1], [1, -1]]) / math.sqrt(2), "Y": np.array([[1, -1j], [1, 1j]]) / math.sqrt(2)}
    index = np.arange(1 << n)
    for g, m in zip(groups, each):
        v = psi.reshape((2,) * n)
        for axis in range(n):  # the first letter belongs to the highest qubit
            letters = {w[axis] for w in g} - {"I", "Z"}
            if letters:
                v = np.moveaxis(np.tensordot(turn[letters.pop()], v, (1, axis)), 0, axis)
        p = np.abs(v.ravel()) ** 2
        count = rng.multinomial(m, p / p.sum())
        total = np.zeros(1 << n)
        for w in g:
            mask = sum(1 << (n - 1 - k) for k, x in enumerate(w) if x != "I")
            parity = index & mask
            for shift in (16, 8, 4, 2, 1):
                parity = parity ^ parity >> shift
            parity = parity & 1
            total += float(np.real(hamiltonian.terms[w])) * (1 - 2 * parity)
        mean = float(count @ total) / m
        value += mean
        variance += float(count @ (total - mean) ** 2) / (m - 1) / m
    return {"energy": float(value), "error": math.sqrt(variance), "shots": int(each.sum()), "settings": len(groups)}


# ------------------------------------------------------------------ motion
def dynamics(mol: Molecule, basis: str = "STO-3G", *, time_step: float = 0.2, steps: int = 100, temperature: float = 0.0, seed: int = 0) -> dict[str, Any]:
    """Classical motion of the atoms on the Hartree-Fock energy surface (velocity Verlet). Times are in femtoseconds.

    The drift of the total energy is reported; it shows whether the time step was short enough.
    """
    if not (time_step > 0 and temperature >= 0) or type(steps) is not int or not 1 <= steps <= 5000:
        raise ValidationError("a positive time step, 1 to 5000 steps and a temperature of at least 0 are required")
    fs = 41.341374575751  # atomic units of time
    dt, mass = time_step * fs, mol.masses[:, None]
    r, v = np.array(mol.places) / BOHR, np.zeros((len(mol.symbols), 3))
    if temperature:
        v = np.random.default_rng(seed).normal(size=v.shape) * np.sqrt(KELVIN * temperature / mass)
        v -= (mass * v).sum(0) / mass.sum()

    def look(r):
        found = mean_field(mol.at(r * BOHR), basis)
        return found.energy, -atom_slopes(found)
    potential, force = look(r)
    rows = []
    for k in range(steps + 1):
        rows.append({"time": k * time_step, "potential": potential, "kinetic": float(0.5 * np.sum(mass * v * v)), "places": r * BOHR})
        if k == steps:
            break
        v = v + 0.5 * dt * force / mass
        r = r + dt * v
        potential, force = look(r)
        v = v + 0.5 * dt * force / mass
    total = np.array([x["potential"] + x["kinetic"] for x in rows])
    return {"rows": rows, "energy_drift": float(abs(total - total[0]).max()), "time_step": time_step, "basis": basis}


# ------------------------------------------------------------------ the problem for a quantum computer
def atomic_space(first: Solution, targets: Sequence[tuple[int, str]], *, threshold: float = 0.2) -> dict[str, Any]:
    """Active orbitals that resemble chosen atomic orbitals, such as ``[(0, "2p"), (1, "1s")]``, in any basis set.

    The full and the empty orbitals are each turned so that a few of them hold nearly all of the STO-3G orbitals named in
    ``targets``; those with a share above ``threshold`` are kept. Molecules of a reaction get matching spaces this way, which a
    choice by energy does not give. Labels are 1s, 2s, 2p, 2px, 2py and 2pz. Closed shells only (AVAS, arXiv:1701.07862).
    """
    if not first.restricted or not first.converged or first.method != "HF":
        raise ValidationError("a converged closed-shell Hartree-Fock result is required")
    small, chosen, seen = functions(first.symbols, first.places, "STO-3G"), [], {}
    labels: dict[tuple[int, str], int] = {}
    for k, f in enumerate(small):
        if f.degree == 0:
            seen[f.atom] = seen.get(f.atom, 0) + 1
            labels[f.atom, f"{seen[f.atom]}s"] = k
        else:
            labels[f.atom, "2p" + "xyz"[f.powers[0].index(1)]] = k
    for atom, label in targets:
        for name in ([f"2p{x}" for x in "xyz"] if label == "2p" else [label]):
            if (atom, name) not in labels:
                raise ValidationError(f"atom {atom} has no orbital {name}")
            chosen.append(labels[atom, name])
    if not chosen or len(set(chosen)) != len(chosen) or not 0 < threshold < 1:
        raise ValidationError("name at least one atomic orbital, each only once, and a threshold between 0 and 1")
    fs = list(first.basis_functions)
    n, both = len(fs), fs + [small[k] for k in chosen]
    s = unpack(overlaps(products(both)), len(both))
    share = s[:n, n:] @ np.linalg.solve(s[n:, n:], s[n:, :n])
    core, full, c, e = core_orbitals(first), first.occupied[0], first.orbitals[0], first.orbital_energies[0]

    def turn(part):
        w, u = np.linalg.eigh(c[:, part].T @ share @ c[:, part])
        w, u = w[::-1], u[:, ::-1]
        keep = int(np.sum(w > threshold))
        settled = []
        for block in (u[:, :keep], u[:, keep:]):  # inside each block the orbitals diagonalise the mean field again
            settled.append(c[:, part] @ block @ np.linalg.eigh(block.T @ (e[part][:, None] * block))[1])
        return settled[0], settled[1], w
    if full <= core:
        raise ValidationError("there are no electrons outside the 1s shells")
    a, rest, held = turn(slice(core, full))
    b, above, empty = turn(slice(full, c.shape[1]))
    if not a.shape[1] or not b.shape[1]:
        raise ValidationError("the chosen atomic orbitals give no full or no empty active orbital; name more of them")
    return {"orbitals": np.hstack([c[:, :core], rest, a, b, above]), "frozen": core + rest.shape[1], "active": a.shape[1] + b.shape[1], "shares_full": held, "shares_empty": empty}


def qubit_problem(mol: Molecule, basis: str = "STO-3G", *, frozen: int | None = None, active: int | None = None, targets: Sequence[tuple[int, str]] | None = None,
                  max_modes: int = 16) -> dict[str, Any]:
    """Hamiltonian of an active space on qubits, with the exact answer for the same space and spin.

    The result works with :func:`sansqrit.chemistry_a22.uccsd`, ``adapt_uccsd`` and ``taper_for_electrons``. ``frozen`` counts the
    lowest orbitals that stay full (the 1s orbitals by default), ``active`` the orbitals above them that are kept.
    ``targets`` chooses the orbitals by atomic character instead, see :func:`atomic_space`.
    """
    from .fermion_a38 import FermionSum, mapping
    from .quantum.observables import PauliSum
    first = mean_field(mol, basis)
    if not first.converged:
        raise ValidationError("the mean field did not converge")
    orbitals = None
    if targets is not None:
        if frozen is not None or active is not None:
            raise ValidationError("give either targets or frozen and active")
        found = atomic_space(first, targets)
        orbitals, frozen, active = found["orbitals"], found["frozen"], found["active"]
    frozen = core_orbitals(first) if frozen is None else frozen
    m = orbital_integrals(first, frozen=frozen, active=active, orbitals=orbitals)
    k = len(m["one"])
    if 2 * k > max_modes:
        raise ResourceLimitExceeded(f"{2 * k} qubits exceed the limit of {max_modes}; choose fewer active orbitals")
    fermions = FermionSum(2 * k, spin_orbital_terms({"one_body": m["one"], "two_body": m["two"], "constant": m["constant"]}))
    h = mapping("jordan_wigner", 2 * k).qubits(fermions)
    h = PauliSum(2 * k, {w: v for w, v in h.terms.items() if abs(v) > 1e-12})
    space = Determinants(m["one"], m["two"], m["alpha"], m["beta"], constant=m["constant"])
    e, _, ok = space.lowest_of_spin(mol.unpaired)
    return {"qubit_hamiltonian": h, "electrons": m["alpha"] + m["beta"], "spin_orbitals": 2 * k, "active_space_energy": e, "reference_converged": ok,
            "rhf_energy": first.energy, "full_spin_orbitals": 2 * len(first.basis_functions), "core_orbitals": frozen, "one_body": m["one"], "two_body": m["two"],
            "constant": m["constant"], "alpha": m["alpha"], "beta": m["beta"], "terms": len(h.terms), "one_norm": float(sum(abs(v) for w, v in h.terms.items() if set(w) != {"I"})),
            "mean_field": first, "fermions": fermions, "units": "hartree"}


def active_space_dmrg(problem: Mapping[str, Any], *, bonds: Sequence[int] = (8, 16, 32), sweeps: int = 20, seed: int = 0) -> list[dict[str, Any]]:
    """Energies of the active space from tensor trains of growing size, next to the exact energy.

    Orbitals that exchange strongly are placed next to each other, and the electrons start in the mean field.
    """
    from .dmrg_a38 import bond_study, number_operator
    from .fermion_a38 import FermionSum, mapping
    k, near = len(problem["one_body"]), abs(np.einsum("pqqp->pq", problem["two_body"]))
    graph = np.diag(near.sum(1)) - near
    order = np.argsort(np.linalg.eigh(graph)[1][:, 1], kind="stable") if k > 2 else np.arange(k)
    moved = {"one_body": problem["one_body"][np.ix_(order, order)], "two_body": problem["two_body"][np.ix_(order, order, order, order)], "constant": problem["constant"]}
    h = mapping("jordan_wigner", 2 * k).qubits(FermionSum(2 * k, spin_orbital_terms(moved)))
    place = {int(p): q for q, p in enumerate(order)}
    start = [2 * place[p] for p in range(problem["alpha"])] + [2 * place[p] + 1 for p in range(problem["beta"])]
    keep = {"up": (number_operator(2 * k, range(0, 2 * k, 2)), problem["alpha"]), "down": (number_operator(2 * k, range(1, 2 * k, 2)), problem["beta"])}
    return bond_study(h, bonds, reference=problem["active_space_energy"], sweeps=sweeps, start=start, conserve=keep, seed=seed)


def spin_orbital_terms(problem: Mapping[str, Any]) -> list[tuple[float, list[tuple[int, bool]]]]:
    """The Hamiltonian of a :func:`qubit_problem` as products of fermion operators, for other mappings to qubits."""
    h, g = problem["one_body"], problem["two_body"]
    out = [(float(problem["constant"]), [])]
    for p, q in product(range(len(h)), repeat=2):
        out += [(float(h[p, q]), [(2 * p + s, True), (2 * q + s, False)]) for s in range(2) if abs(h[p, q]) > 1e-12]
    for p, r, q, s in product(range(len(h)), repeat=4):
        v = 0.5 * float(g[p, r, q, s])
        if abs(v) > 1e-12:
            out += [(v, [(2 * p + a, True), (2 * q + b, True), (2 * s + b, False), (2 * r + a, False)]) for a in range(2) for b in range(2)
                    if (p, a) != (q, b) and (r, a) != (s, b)]
    return out


__all__ = ["ALL_METHODS", "EV", "KCAL", "KJ", "Molecule", "active_space_dmrg", "atomic_space", "balance", "choose_basis", "combine_errors", "dynamics", "energy", "extrapolate", "mean_field", "optimise",
           "qubit_problem", "rate", "reaction_energy", "read_fcidump", "read_molecule", "sampled_energy", "slopes", "spin_orbital_terms", "thermal_correction",
           "transition_state", "tune_basis", "vibrations", "write_fcidump"]
