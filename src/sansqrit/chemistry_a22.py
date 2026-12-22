"""Small-molecule chemistry: s and p Gaussian integrals, active spaces, qubit tapering, UCCSD and ADAPT.

Integrals use the McMurchie-Davidson recursion in plain Python, so molecules are limited to a dozen or so basis
functions. Spin orbital 2k is spatial orbital k with spin up and 2k+1 is the same orbital with spin down.

References: McMurchie and Davidson, J. Comput. Phys. 26, 218 (1978); Hehre, Stewart, Pople, J. Chem. Phys. 51,
2657 (1969) for STO-3G; Bravyi et al. (arXiv:1701.08213) for tapering.
"""
from __future__ import annotations

import math
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from .algorithms_a22 import _add, gate_cost
from .errors import ResourceLimitExceeded, ValidationError
from .quantum.advanced import pauli_evolution
from .quantum.chemistry import hermitian_pauli, jordan_wigner, molecular_terms, rhf
from .quantum.circuit_ir import CircuitIR
from .quantum.information import pauli_product
from .quantum.observables import PauliSum

BOHR = 0.529177210903
_S = (0.15432897, 0.53532814, 0.44463454)
_2S = (-0.09996723, 0.39951283, 0.70011547)
_2P = (0.15591627, 0.60768372, 0.39195739)
# element -> (nuclear charge, [(exponents, s coefficients, p coefficients or None), ...])
STO3G = {
    "H": (1, [((3.42525091, 0.62391373, 0.16885540), _S, None)]),
    "He": (2, [((6.36242139, 1.15892300, 0.31364979), _S, None)]),
    "Li": (3, [((16.1195750, 2.9362007, 0.7946505), _S, None), ((0.6362897, 0.1478601, 0.0480887), _2S, _2P)]),
    "O": (8, [((130.7093200, 23.8088610, 6.4436083), _S, None), ((5.0331513, 1.1695961, 0.3803890), _2S, _2P)]),
}


# ------------------------------------------------------------------ integrals
def _boys(n: int, x: float) -> float:
    from scipy.special import hyp1f1
    return float(hyp1f1(n + 0.5, n + 1.5, -x)) / (2 * n + 1)


def _hermite(i, j, t, d, a, b):
    """Expansion coefficient of x_A^i x_B^j exp(-a x_A^2 - b x_B^2) in Hermite Gaussians."""
    p, q = a + b, a * b / (a + b)
    if t < 0 or t > i + j:
        return 0.0
    if i == j == t == 0:
        return math.exp(-q * d * d)
    if j == 0:
        return _hermite(i - 1, j, t - 1, d, a, b) / (2 * p) - q * d / a * _hermite(i - 1, j, t, d, a, b) + (t + 1) * _hermite(i - 1, j, t + 1, d, a, b)
    return _hermite(i, j - 1, t - 1, d, a, b) / (2 * p) + q * d / b * _hermite(i, j - 1, t, d, a, b) + (t + 1) * _hermite(i, j - 1, t + 1, d, a, b)


def _coulomb_table(order, p, r):
    """R_tuv for t + u + v <= order."""
    x = p * float(r @ r)
    base = [(-2 * p) ** n * _boys(n, x) for n in range(order + 1)]

    @lru_cache(maxsize=None)
    def value(t, u, v, n):
        if t < 0 or u < 0 or v < 0:
            return 0.0
        if t == u == v == 0:
            return base[n]
        if t:
            return (t - 1) * value(t - 2, u, v, n + 1) + r[0] * value(t - 1, u, v, n + 1)
        if u:
            return (u - 1) * value(t, u - 2, v, n + 1) + r[1] * value(t, u - 1, v, n + 1)
        return (v - 1) * value(t, u, v - 2, n + 1) + r[2] * value(t, u, v - 1, n + 1)
    return lambda t, u, v: value(t, u, v, 0)


class _Orbital:
    def __init__(self, centre, power, exponents, coefficients):
        self.centre, self.power, self.exponents = centre, power, exponents
        l = sum(power)
        norm = [(2 * a / math.pi) ** 0.75 * (4 * a) ** (l / 2) for a in exponents]
        c = np.array(coefficients) * norm
        # For s and p functions, <g_a|g_b> on one centre has this closed form.
        total = sum(x * y * (math.pi / (a + b)) ** 1.5 / (2 * (a + b)) ** l for x, a in zip(c, exponents) for y, b in zip(c, exponents))
        self.coefficients = c / math.sqrt(total)


def _pairs(f, g):
    """Primitive products of two orbitals with their three-dimensional Hermite expansion."""
    out = []
    d = f.centre - g.centre
    for ca, a in zip(f.coefficients, f.exponents):
        for cb, b in zip(g.coefficients, g.exponents):
            axes = [[_hermite(f.power[k], g.power[k], t, d[k], a, b) for t in range(f.power[k] + g.power[k] + 1)] for k in range(3)]
            terms = [(t, u, v, ca * cb * x * y * z) for t, x in enumerate(axes[0]) for u, y in enumerate(axes[1]) for v, z in enumerate(axes[2]) if x * y * z]
            out.append((a + b, (a * f.centre + b * g.centre) / (a + b), terms, a, b, ca * cb))
    return out


def molecular_integrals(symbols, positions, *, units: str = "angstrom") -> dict:
    """STO-3G overlap, core Hamiltonian and (pq|rs) integrals for H, He, Li and O atoms."""
    symbols = list(symbols)
    r = np.asarray(positions, float)
    if units not in {"angstrom", "bohr"} or r.shape != (len(symbols), 3) or not np.isfinite(r).all():
        raise ValidationError("one three-dimensional position per atom is required")
    if set(symbols) - set(STO3G):
        raise ValidationError(f"no basis data for {sorted(set(symbols) - set(STO3G))}; available: {sorted(STO3G)}")
    r = r / BOHR if units == "angstrom" else r
    if any(np.linalg.norm(r[i] - r[j]) < 0.1 for i, j in combinations(range(len(r)), 2)):
        raise ValidationError("two atoms are too close")
    orbitals = []
    for s, x in zip(symbols, r):
        for exponents, cs, cp in STO3G[s][1]:
            orbitals.append(_Orbital(x, (0, 0, 0), exponents, cs))
            if cp:
                orbitals += [_Orbital(x, p, exponents, cp) for p in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    n = len(orbitals)
    if n > 12:
        raise ResourceLimitExceeded("integral generation is limited to 12 basis functions")
    charges = [STO3G[s][0] for s in symbols]
    overlap, core = np.zeros((n, n)), np.zeros((n, n))
    table = {}
    for i in range(n):
        for j in range(i + 1):
            f, g = orbitals[i], orbitals[j]
            pairs = _pairs(f, g)
            table[i, j] = pairs
            s = t = v = 0.0
            for p, centre, terms, a, b, weight in pairs:
                pre = (math.pi / p) ** 1.5
                d = f.centre - g.centre
                line = lambda k, shift: _hermite(f.power[k], g.power[k] + shift, 0, d[k], a, b) if g.power[k] + shift >= 0 else 0.0
                plain = [line(k, 0) for k in range(3)]
                s += weight * pre * plain[0] * plain[1] * plain[2]
                for k in range(3):  # kinetic energy, one axis at a time
                    l = g.power[k]
                    bent = -2 * b * b * line(k, 2) + b * (2 * l + 1) * plain[k] - 0.5 * l * (l - 1) * line(k, -2)
                    others = [plain[m] for m in range(3) if m != k]
                    t += weight * pre * bent * others[0] * others[1]
                for z, c in zip(charges, r):
                    value = _coulomb_table(sum(f.power) + sum(g.power), p, centre - c)
                    v -= z * 2 * math.pi / p * sum(w * value(x, y, q) for x, y, q, w in terms)
            overlap[i, j] = overlap[j, i] = s
            core[i, j] = core[j, i] = t + v
    eri = np.zeros((n,) * 4)
    keys = list(table)
    for x, (i, j) in enumerate(keys):
        for k, l in keys[:x + 1]:
            total = 0.0
            for p, cp, first, *_ in table[i, j]:
                for q, cq, second, *_ in table[k, l]:
                    order = max(sum(f[:3]) for f in first) + max(sum(f[:3]) for f in second) if first and second else 0
                    value = _coulomb_table(order, p * q / (p + q), cp - cq)
                    inner = sum(w * z * (-1) ** (a + b + c) * value(t + a, u + b, v + c) for t, u, v, w in first for a, b, c, z in second)
                    total += 2 * math.pi ** 2.5 / (p * q * math.sqrt(p + q)) * inner
            for a, b, c, d in ((i, j, k, l), (j, i, k, l), (i, j, l, k), (j, i, l, k), (k, l, i, j), (l, k, i, j), (k, l, j, i), (l, k, j, i)):
                eri[a, b, c, d] = total
    nuclear = sum(charges[i] * charges[j] / float(np.linalg.norm(r[i] - r[j])) for i, j in combinations(range(len(r)), 2))
    return {"overlap": overlap, "core": core, "eri": eri, "nuclear_energy": nuclear, "electrons": sum(charges), "basis": "STO-3G", "symbols": symbols}


# ------------------------------------------------------------------ classical references
def determinant_ci(core, eri, alpha: int, beta: int, *, constant: float = 0.0, max_dimension: int = 1500) -> np.ndarray:
    """All eigenvalues for fixed spin-up and spin-down electron counts, from spatial integrals in an orthonormal basis."""
    h, g = np.asarray(core, float), np.asarray(eri, float)
    n = len(h)
    strings = [[sum(1 << q for q in c) for c in combinations(range(n), k)] for k in (alpha, beta)]
    na, nb = map(len, strings)
    if na * nb > max_dimension:
        raise ResourceLimitExceeded(f"{na * nb} determinants exceeds {max_dimension}")

    def excitation(space, p, q):
        index = {s: i for i, s in enumerate(space)}
        m = np.zeros((len(space),) * 2)
        for j, s in enumerate(space):
            if s >> q & 1 and (p == q or not s >> p & 1):
                t = s ^ 1 << q
                sign = bin(t & (1 << q) - 1).count("1") + bin(t & (1 << p) - 1).count("1")
                m[index[t | 1 << p], j] = (-1) ** sign
        return m
    e = np.empty((n, n), object)
    for p, q in product(range(n), repeat=2):
        e[p, q] = np.kron(excitation(strings[0], p, q), np.eye(nb)) + np.kron(np.eye(na), excitation(strings[1], p, q))
    out = constant * np.eye(na * nb)
    for p, q in product(range(n), repeat=2):
        inner = (h[p, q] - 0.5 * np.einsum("ii->", g[p, :, :, q])) * np.eye(na * nb)
        for r, s in product(range(n), repeat=2):
            if abs(g[p, q, r, s]) > 1e-14:
                inner = inner + 0.5 * g[p, q, r, s] * e[r, s]
        out += e[p, q] @ inner
    return np.linalg.eigvalsh((out + out.T) / 2)


def molecule(symbols, positions, *, core_orbitals: int = 0, active_orbitals: int | None = None, units: str = "angstrom",
             max_iterations: int = 200) -> dict:
    """RHF, optional frozen core and truncated virtual space, and the matching qubit Hamiltonian.

    ``core_orbitals`` lowest orbitals stay doubly occupied; ``active_orbitals`` orbitals above them are kept.
    The report compares the active-space energy with full configuration interaction in the same basis when it fits.
    """
    ints = molecular_integrals(symbols, positions, units=units)
    scf = rhf(ints["core"], ints["overlap"], ints["eri"], ints["electrons"], nuclear_energy=ints["nuclear_energy"], max_iter=max_iterations)
    c = scf["coefficients"]
    h = c.T @ ints["core"] @ c
    g = np.einsum("pi,qj,rk,sl,pqrs->ijkl", c, c, c, c, ints["eri"], optimize=True)
    n, electrons = len(h), ints["electrons"]
    if not 0 <= core_orbitals < electrons // 2 + 1:
        raise ValidationError("too many core orbitals")
    kept = list(range(core_orbitals, n if active_orbitals is None else core_orbitals + active_orbitals))
    left = electrons - 2 * core_orbitals
    if not kept or kept[-1] >= n or left > 2 * len(kept):
        raise ValidationError("the active space does not fit the molecule")
    frozen = range(core_orbitals)
    constant = ints["nuclear_energy"] + sum(2 * h[i, i] for i in frozen) + sum(2 * g[i, i, j, j] - g[i, j, j, i] for i in frozen for j in frozen)
    dressed = h + sum((2 * g[:, :, i, i] - g[:, i, i, :] for i in frozen), np.zeros_like(h))
    ha, ga = dressed[np.ix_(kept, kept)], g[np.ix_(kept, kept, kept, kept)]
    modes = 2 * len(kept)
    qubit = None
    if modes <= 10:
        hs, gs = np.zeros((modes, modes)), np.zeros((modes,) * 4)
        for p, q in product(range(modes), repeat=2):
            if p % 2 == q % 2:
                hs[p, q] = ha[p // 2, q // 2]
        for p, q, u, v in product(range(modes), repeat=4):
            if p % 2 == u % 2 and q % 2 == v % 2:
                gs[p, q, u, v] = ga[p // 2, u // 2, q // 2, v // 2]
        gs[np.abs(gs) < 1e-12] = 0
        hs[np.abs(hs) < 1e-12] = 0
        full = hermitian_pauli(modes, molecular_terms(hs, gs, constant=constant)["terms"])
        qubit = PauliSum(modes, {k: v for k, v in full.terms.items() if abs(v) > 1e-12})
    active = float(determinant_ci(ha, ga, left // 2, left // 2, constant=constant)[0])
    try:
        full_ci = float(determinant_ci(h, g, electrons // 2, electrons // 2, constant=ints["nuclear_energy"])[0])
    except ResourceLimitExceeded:
        full_ci = None
    return {"rhf_energy": scf["energy"], "scf_converged": scf["converged"], "scf_iterations": scf["iterations"], "active_space_energy": active,
            "full_ci_energy": full_ci, "active_space_error": None if full_ci is None else active - full_ci, "qubit_hamiltonian": qubit,
            "electrons": left, "spin_orbitals": modes, "full_spin_orbitals": 2 * n, "core_orbitals": core_orbitals, "integrals": ints,
            "orbital_energies": scf["orbital_energies"], "one_body": ha, "two_body": ga, "constant": constant, "units": "hartree"}


# ------------------------------------------------------------------ tapering
def _bits(word):
    """(x mask, z mask) with qubit 0 as bit 0."""
    x = z = 0
    for q, p in enumerate(reversed(word)):
        x |= (p in "XY") << q
        z |= (p in "ZY") << q
    return x, z


def z2_symmetries(h: PauliSum) -> list[str]:
    """Independent Z-type Pauli words that commute with every term, in reduced form."""
    n = h.n_qubits
    rows = {_bits(w)[0] for w in h.terms} - {0}
    pivots: dict[int, int] = {}
    for r in rows:
        for p, v in pivots.items():
            if r >> p & 1:
                r ^= v
        if r:
            p = r.bit_length() - 1
            for k in pivots:
                if pivots[k] >> p & 1:
                    pivots[k] ^= r
            pivots[p] = r
    out = []
    for free in (q for q in range(n) if q not in pivots):
        mask = 1 << free | sum(1 << p for p, v in pivots.items() if v >> free & 1)
        out.append("".join("Z" if mask >> q & 1 else "I" for q in range(n - 1, -1, -1)))
    return out


def taper(h: PauliSum, sector) -> tuple[PauliSum, list[int]]:
    """Remove one qubit per Z-type symmetry for the given eigenvalues (+1 or -1 each); returns (reduced, removed wires)."""
    n, symmetries = h.n_qubits, z2_symmetries(h)
    sector = list(sector)
    if len(sector) != len(symmetries) or any(s not in (1, -1) for s in sector):
        raise ValidationError(f"{len(symmetries)} sector signs of +1 or -1 are required")
    masks = [_bits(s)[1] for s in symmetries]
    # The free wire of each symmetry appears in no other symmetry.
    wires = [next(q for q in range(n) if m >> q & 1 and all(not o >> q & 1 for o in masks if o != m)) for m in masks]
    out: dict[str, complex] = {}
    for word, c in h.terms.items():
        value = complex(c)
        for s, q in zip(symmetries, wires):
            if word[n - 1 - q] in "ZY":  # anticommutes with X on q: P -> P tau X
                flip = "".join("X" if k == n - 1 - q else "I" for k in range(n))
                a, word = pauli_product(word, s)
                b, word = pauli_product(word, flip)
                value *= a * b
        for s, q in zip(sector, wires):
            if word[n - 1 - q] == "X":
                value *= s
        small = "".join(p for k, p in enumerate(word) if n - 1 - k not in wires)
        out[small or "I"] = out.get(small or "I", 0) + value
    if any(abs(v.imag) > 1e-9 for v in out.values()):
        raise ValidationError("tapering produced a non-Hermitian operator")
    size = max(1, n - len(wires))
    return PauliSum(size, {k: v.real for k, v in out.items() if abs(v) > 1e-12}), wires


def taper_for_electrons(h: PauliSum, electrons: int) -> dict:
    """Taper in the sector that contains the closed-shell reference with the lowest ``electrons`` modes filled."""
    symmetries = z2_symmetries(h)
    filled = (1 << electrons) - 1
    sector = [(-1) ** bin(_bits(s)[1] & filled).count("1") for s in symmetries]
    reduced, wires = taper(h, sector)
    return {"hamiltonian": reduced, "sector": sector, "symmetries": symmetries, "removed_wires": wires,
            "qubits_before": h.n_qubits, "qubits_after": reduced.n_qubits, "terms_before": len(h.terms), "terms_after": len(reduced.terms)}


# ------------------------------------------------------------------ coupled-cluster ansatz
def excitation_generators(modes: int, electrons: int) -> list[tuple[tuple, dict]]:
    """Spin-conserving singles and doubles T - T-dagger as real Pauli weights w with generator -i sum w P / 1."""
    if modes % 2 or electrons % 2 or not 0 < electrons < modes or modes > 12:
        raise ValidationError("an even number of modes (at most 12) and a closed-shell electron count are required")
    occupied, virtual = range(electrons), range(electrons, modes)
    moves = [((i,), (a,)) for i in occupied for a in virtual if i % 2 == a % 2]
    moves += [((i, j), (a, b)) for i, j in combinations(occupied, 2) for a, b in combinations(virtual, 2) if (i + j) % 2 == (a + b) % 2
              and sorted((i % 2, j % 2)) == sorted((a % 2, b % 2))]
    out = []
    for low, high in moves:
        up = [(m, True) for m in high] + [(m, False) for m in reversed(low)]
        down = [(m, not c) for m, c in reversed(up)]
        words = jordan_wigner(modes, [(1.0, up), (-1.0, down)])
        out.append(((low, high), {w: float((1j * v).real) for w, v in words.items()}))
    return out


class ExcitationAnsatz:
    """Reference determinant followed by exp(theta_k (T_k - T_k-dagger)) in the listed order (one product-formula step)."""

    def __init__(self, modes: int, electrons: int, generators):
        self.modes, self.electrons, self.generators = modes, electrons, list(generators)

    def circuit(self, theta) -> CircuitIR:
        c = CircuitIR(self.modes)
        for q in range(self.electrons):
            c.x(q)
        for (_, words), t in zip(self.generators, theta):
            for w, v in words.items():
                _add(c, pauli_evolution(w, float(t) * v))
        return c

    def _tables(self):
        if not hasattr(self, "_cache"):
            index = np.arange(1 << self.modes)
            bits = np.array([bin(i).count("1") & 1 for i in index])
            self._cache = []
            for _, words in self.generators:
                group = []
                for w, v in words.items():  # the strings of one generator commute, so their product is exact
                    x, z = _bits(w)
                    phase = 1j ** w.count("Y") * (1 - 2 * bits[(index ^ x) & z])
                    group.append((index ^ x, phase, v))
                self._cache.append(group)
        return self._cache

    def state(self, theta, derivative: int | None = None) -> np.ndarray:
        v = np.zeros(1 << self.modes, complex)
        v[(1 << self.electrons) - 1] = 1
        for k, (group, t) in enumerate(zip(self._tables(), theta)):
            for source, phase, weight in group:
                v = math.cos(t * weight) * v - 1j * math.sin(t * weight) * (phase * v[source])
            if k == derivative:
                v = -1j * sum(weight * (phase * v[source]) for source, phase, weight in group)
        return v


def minimise_ansatz(h: PauliSum, ansatz: ExcitationAnsatz, *, start=None, max_iterations: int = 200, tolerance: float = 1e-8) -> dict:
    """Exact-gradient BFGS on the simulated energy."""
    from scipy.optimize import minimize
    m = h.to_matrix()
    k = len(ansatz.generators)

    def cost(theta):
        v = ansatz.state(theta)
        hv = m @ v
        return float(np.vdot(v, hv).real), np.array([2 * np.vdot(hv, ansatz.state(theta, j)).real for j in range(k)])
    x0 = np.zeros(k) if start is None else np.asarray(start, float)
    r = minimize(cost, x0, jac=True, method="BFGS", options={"maxiter": max_iterations, "gtol": tolerance})
    return {"energy": float(r.fun), "theta": r.x, "converged": bool(np.abs(r.jac).max() < max(tolerance, 1e-5)), "iterations": int(r.nit),
            "gradient_norm": float(np.linalg.norm(r.jac))}


def uccsd(mol: dict, *, max_iterations: int = 200) -> dict:
    """UCCSD energy of a ``molecule`` result, with its error against exact diagonalisation of the same active space."""
    h = mol["qubit_hamiltonian"]
    if h is None:
        raise ResourceLimitExceeded("choose an active space of at most 10 spin orbitals")
    ansatz = ExcitationAnsatz(mol["spin_orbitals"], mol["electrons"], excitation_generators(mol["spin_orbitals"], mol["electrons"]))
    out = minimise_ansatz(h, ansatz, max_iterations=max_iterations)
    c = ansatz.circuit(out["theta"])
    reduction = taper_for_electrons(h, mol["electrons"])
    return {**out, "reference_energy": mol["active_space_energy"], "error": out["energy"] - mol["active_space_energy"], "parameters": len(out["theta"]),
            "circuit": c, "cost": gate_cost(c), "qubits": {"full_basis": mol["full_spin_orbitals"], "active_space": mol["spin_orbitals"],
                                                          "after_tapering": reduction["qubits_after"]}}


def adapt_uccsd(mol: dict, *, gradient_tolerance: float = 1e-3, max_operators: int = 20) -> dict:
    """ADAPT-VQE over the same excitation pool, compared with the fixed UCCSD circuit."""
    h = mol["qubit_hamiltonian"]
    if h is None:
        raise ResourceLimitExceeded("choose an active space of at most 10 spin orbitals")
    modes, electrons, m = mol["spin_orbitals"], mol["electrons"], h.to_matrix()
    pool = excitation_generators(modes, electrons)
    chosen, theta, history = [], np.zeros(0), []
    stopped = "operator limit"
    for _ in range(max_operators):
        v = ExcitationAnsatz(modes, electrons, chosen).state(theta)
        hv = m @ v
        slopes = [abs(2 * np.vdot(hv, ExcitationAnsatz(modes, electrons, chosen + [g]).state(np.append(theta, 0.0), len(chosen))).real) for g in pool]
        best = int(np.argmax(slopes))
        if slopes[best] < gradient_tolerance:
            stopped = "gradient below tolerance"
            break
        chosen.append(pool[best])
        r = minimise_ansatz(h, ExcitationAnsatz(modes, electrons, chosen), start=np.append(theta, 0.0))
        theta = r["theta"]
        history.append({"operator": pool[best][0], "gradient": slopes[best], "energy": r["energy"]})
    ansatz = ExcitationAnsatz(modes, electrons, chosen)
    c = ansatz.circuit(theta)
    fixed = uccsd(mol)
    energy = history[-1]["energy"] if history else mol["rhf_energy"]
    return {"energy": energy, "error": energy - mol["active_space_energy"], "parameters": len(theta), "history": history, "stopped": stopped,
            "circuit": c, "cost": gate_cost(c),
            "fixed_ansatz": {k: fixed[k] for k in ("energy", "error", "parameters", "cost", "converged")}}


def dissociation_curve(distances, *, symbols=("H", "H"), max_iterations: int = 200, scf_iterations: int = 200, **space) -> list[dict]:
    """Energies along a diatomic bond. Points that fail to converge stay in the result with ``converged`` false."""
    rows = []
    for d in distances:
        if not math.isfinite(d) or d <= 0.1:
            raise ValidationError("bond lengths must exceed 0.1 angstrom")
        mol = molecule(symbols, [[0, 0, 0], [0, 0, float(d)]], max_iterations=scf_iterations, **space)
        run = uccsd(mol, max_iterations=max_iterations)
        rows.append({"distance": float(d), "rhf": mol["rhf_energy"], "energy": run["energy"], "reference": mol["active_space_energy"],
                     "deviation": run["error"], "scf_converged": mol["scf_converged"], "optimizer_converged": run["converged"],
                     "converged": mol["scf_converged"] and run["converged"]})
    return rows


__all__ = ["STO3G", "molecular_integrals", "determinant_ci", "molecule", "z2_symmetries", "taper", "taper_for_electrons",
           "excitation_generators", "ExcitationAnsatz", "minimise_ansatz", "uccsd", "adapt_uccsd", "dissociation_curve"]
