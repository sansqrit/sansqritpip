"""Electron correlation for small molecules: MP2, CCSD, CCSD(T), full configuration interaction and excited states.

All methods start from :func:`sansqrit.scf_a38.solve_scf` with Hartree-Fock. The coupled-cluster equations use spin
orbitals, so unpaired electrons and different orbitals for different spins are included.

References: Stanton, Gauss, Watts and Bartlett, J. Chem. Phys. 94, 4334 (1991) for CCSD; Raghavachari et al., Chem.
Phys. Lett. 157, 479 (1989) for the (T) correction; Knowles and Handy, Chem. Phys. Lett. 111, 315 (1984) for the
determinant method; Stanton and Bartlett, J. Chem. Phys. 98, 7029 (1993) for excited states.
"""
from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .scf_a38 import Solution, _Repulsion

CORE = {"H": 0, "He": 0, "Li": 1, "Be": 1, "B": 1, "C": 1, "N": 1, "O": 1, "F": 1, "Ne": 1}


def core_orbitals(result: Solution) -> int:
    """Number of orbitals that hold the 1s electrons of the atoms from Li to Ne."""
    return sum(CORE[s] for s in result.symbols)


def _check(result, frozen):
    if not isinstance(result, Solution) or result.method != "HF":
        raise ValidationError("a Hartree-Fock result of solve_scf is required")
    if not result.converged:
        raise ValidationError("the self-consistent field did not converge; correlation on top of it has no meaning")
    if type(frozen) is not int or not 0 <= frozen <= min(result.occupied):
        raise ValidationError("frozen must be the number of doubly occupied orbitals to leave out")


def _half(two: _Repulsion, left, right):
    """(ab|kl) for orbitals a of ``left`` and b of ``right``, with kl packed."""
    n, out = two.n, 0.0
    for m in range(n):
        out = out + np.einsum("a,bp->abp", left[m], right.T @ two.g[two.where[m]], optimize=True)
    return out


def _transform(two, a, b, c, d):
    """(ab|cd) with a, b, c, d given as orbital coefficients."""
    half = _half(two, a, b)
    return np.einsum("abkl,kc,ld->abcd", half[:, :, two.where], c, d, optimize=True)


def orbital_integrals(result: Solution, *, frozen: int = 0, active: int | None = None, orbitals=None) -> dict[str, Any]:
    """One- and two-electron integrals (chemists' order) in spatial orbitals, with the frozen electrons folded in.

    Uses the spin-up orbitals, which are the same as the spin-down ones for a closed shell.
    """
    _check(result, frozen)
    c = result.orbitals[0] if orbitals is None else np.asarray(orbitals, float)
    last = c.shape[1] if active is None else frozen + active
    if not frozen < last <= c.shape[1] or result.occupied[0] > last:
        raise ValidationError("the active space must hold all electrons that are not frozen and fit into the basis set")
    two = _Repulsion(result.ints["repulsion"], len(result.basis_functions))
    h = result.ints["kinetic"] + result.ints["attraction"]
    core = c[:, :frozen]
    constant = result.report["nuclear_energy"]
    if frozen:
        field = 2 * two.coulomb(core @ core.T) - two.exchange(core)
        constant += float(np.sum((core @ core.T) * (2 * h + field)))
        h = h + field
    kept = c[:, frozen:last]
    if kept.shape[1] > 60:
        raise ResourceLimitExceeded("at most 60 orbitals can be transformed at once; freeze the core or use a smaller basis set")
    return {"one": kept.T @ h @ kept, "two": _transform(two, kept, kept, kept, kept), "constant": constant, "orbitals": kept,
            "alpha": result.occupied[0] - frozen, "beta": result.occupied[1] - frozen}


def _spin_orbitals(result, frozen):
    """Fock matrix and antisymmetrised integrals, occupied orbitals first."""
    _check(result, frozen)
    n = len(result.basis_functions)
    blocks = [result.orbitals[k][:, frozen:] for k in range(2)]
    size = blocks[0].shape[1]
    if 2 * size > 76:
        raise ResourceLimitExceeded(f"{2 * size} spin orbitals; coupled cluster supports 76. Freeze the core or use a smaller basis set.")
    two = _Repulsion(result.ints["repulsion"], n)
    occ = [m - frozen for m in result.occupied]
    order = [(0, p) for p in range(occ[0])] + [(1, p) for p in range(occ[1])] + [(0, p) for p in range(occ[0], size)] + [(1, p) for p in range(occ[1], size)]
    spin, place = np.array([s for s, _ in order]), np.array([p for _, p in order])
    g = np.zeros((2 * size,) * 4)  # <pq|rs> = (pr|qs)
    halves = [_half(two, b, b)[:, :, two.where] for b in blocks]
    for s in range(2):
        for t in range(2):
            part = np.einsum("abkl,kc,ld->abcd", halves[s], blocks[t], blocks[t], optimize=True)
            i, j = np.nonzero(spin == s)[0], np.nonzero(spin == t)[0]
            g[np.ix_(i, j, i, j)] = part[np.ix_(place[i], place[i], place[j], place[j])].transpose(0, 2, 1, 3)
    g = g - g.transpose(0, 1, 3, 2)
    e = np.array([result.orbital_energies[s][p + frozen] for s, p in order])
    return e, g, sum(occ)


class _Spin:
    """Four-index tensor of a closed shell, <pq|w|rs> with p and r (q and s) of equal spin in ``direct`` and p and s in ``crossed``.

    For equal spins of all four the value is the sum of both. This holds the same data as a tensor over spin orbitals in a
    sixteenth of the space, and the same equations can be written for both.
    """

    def __init__(self, direct, crossed):
        self.direct, self.crossed = direct, crossed

    def __add__(self, other):
        return _Spin(self.direct + other.direct, self.crossed + other.crossed)

    def __sub__(self, other):
        return _Spin(self.direct - other.direct, self.crossed - other.crossed)

    def __mul__(self, c):
        return _Spin(self.direct * c, self.crossed * c)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __truediv__(self, d):
        return _Spin(self.direct / d, self.crossed / d)

    def transpose(self, *axes):
        parts = [self.direct.transpose(axes), self.crossed.transpose(axes)]
        # Which index shares its spin with the first one after the change of order?
        first = {(0, 2): 0, (2, 0): 0, (1, 3): 0, (3, 1): 0, (0, 3): 1, (3, 0): 1, (1, 2): 1, (2, 1): 1}
        return _Spin(parts[first[axes[0], axes[2]]], parts[first[axes[0], axes[3]]])

    def ravel(self):
        return np.r_[self.direct.ravel(), self.crossed.ravel()]


def _spin_sum(text, *tensors):
    """``einsum`` over spin orbitals for closed-shell tensors; two-index tensors are plain arrays."""
    inside, out = text.split("->")
    names = inside.split(",")
    free = sorted(set("".join(names)) - set(out))
    size = {x: n for name, v in zip(names, tensors) for x, n in zip(name, (v if len(name) == 2 else v.direct).shape)}

    def total(spins):
        parts: dict[tuple, float] = {}
        for k in range(1 << len(free)):
            s = {**spins, **{x: k >> i & 1 for i, x in enumerate(free)}}
            pick = []
            for name in names:
                v = [s[x] for x in name]
                if len(v) == 2:
                    kind = "one" if v[0] == v[1] else None
                elif v[0] == v[1] == v[2] == v[3]:
                    kind = "same"
                else:
                    kind = "direct" if v[0] == v[2] and v[1] == v[3] else "crossed" if v[0] == v[3] and v[1] == v[2] else None
                if kind is None:
                    break
                pick.append(kind)
            else:
                parts[tuple(pick)] = parts.get(tuple(pick), 0) + 1
        value = np.zeros([size[x] for x in out])
        for pick, count in parts.items():
            data = [x if k == "one" else x.direct + x.crossed if k == "same" else getattr(x, k) for k, x in zip(pick, tensors)]
            value = value + count * np.einsum(text, *data, optimize=True)
        return value
    if len(out) == 4:
        return _Spin(total(dict(zip(out, (0, 1, 0, 1)))), total(dict(zip(out, (0, 1, 1, 0)))))
    return total(dict.fromkeys(out, 0))


def _closed_shell(result, frozen):
    """Orbital energies and antisymmetrised integrals of a closed shell as a :class:`_Spin` tensor."""
    m = orbital_integrals(result, frozen=frozen)
    g = m["two"].transpose(0, 2, 1, 3)
    return result.orbital_energies[0][frozen:], g, m["alpha"]


def _pairs_needed(o, v):
    if not o or not v:
        raise ValidationError("the molecule needs occupied and empty orbitals outside the frozen core")


def mp2(result: Solution, *, frozen: int = 0) -> dict[str, Any]:
    """Second-order correlation energy."""
    _check(result, frozen)
    if result.restricted:
        e, g, o = _closed_shell(result, frozen)
        _pairs_needed(o, len(e) - o)
        x = g[:o, :o, o:, o:]
        c = float(np.sum(x * (2 * x - x.transpose(0, 1, 3, 2)) / (e[:o, None, None, None] + e[None, :o, None, None] - e[None, None, o:, None] - e[None, None, None, o:])))
        return {"energy": result.energy + c, "correlation": c, "frozen": frozen}
    e, g, o = _spin_orbitals(result, frozen)
    _pairs_needed(o, len(e) - o)
    d = e[:o, None, None, None] + e[None, :o, None, None] - e[None, None, o:, None] - e[None, None, None, o:]
    c = 0.25 * float(np.sum(g[:o, :o, o:, o:] ** 2 / d))
    return {"energy": result.energy + c, "correlation": c, "frozen": frozen}


def ccsd(result: Solution, *, frozen: int = 0, triples: bool = True, max_iterations: int = 200, tolerance: float = 1e-9, spin_orbitals: bool = False) -> dict[str, Any]:
    """Coupled cluster with singles and doubles, and with ``triples`` also the CCSD(T) energy.

    A closed shell uses spatial orbitals (up to 60); ``spin_orbitals`` asks for the general form, which gives the same energies.
    """
    _check(result, frozen)
    closed = result.restricted and not spin_orbitals
    e, g, o = (_closed_shell if closed else _spin_orbitals)(result, frozen)
    v = len(e) - o
    _pairs_needed(o, v)
    O, V = slice(0, o), slice(o, None)
    if closed:
        E = _spin_sum
        cut = lambda a, b, c, d: _Spin(g[a, b, c, d], -g[a, b, d, c].transpose(0, 1, 3, 2))
    else:
        E = lambda text, *x: np.einsum(text, *x, optimize=True)
        cut = lambda a, b, c, d: g[a, b, c, d]
    oovv, ovov, oooo, ooov, ovvv, vvvv = cut(O, O, V, V), cut(O, V, O, V), cut(O, O, O, O), cut(O, O, O, V), cut(O, V, V, V), cut(V, V, V, V)
    eo, ev = e[O], e[V]
    d1 = eo[:, None] - ev[None]
    d2 = eo[:, None, None, None] + eo[None, :, None, None] - ev[None, None, :, None] - ev[None, None, None, :]
    t1, t2 = np.zeros((o, v)), oovv / d2
    energy = lambda a, b: 0.25 * float(E("ijab,ijab->", oovv, b)) + 0.5 * float(E("ijab,ia,jb->", oovv, a, a))
    second = energy(t1, t2)
    last, converged, kept, errors = 0.0, False, [], []
    for iteration in range(1, max_iterations + 1):
        pair = E("ia,jb->ijab", t1, t1)
        pair = pair - pair.transpose(0, 1, 3, 2)
        near, tau = t2 + pair * 0.5, t2 + pair
        fae = E("mf,mafe->ae", t1, ovvv) - 0.5 * E("mnaf,mnef->ae", near, oovv)
        fmi = E("ne,mnie->mi", t1, ooov) + 0.5 * E("inef,mnef->mi", near, oovv)
        fme = E("nf,mnef->me", t1, oovv)
        x = E("je,mnie->mnij", t1, ooov)
        wmnij = oooo + x - x.transpose(0, 1, 3, 2) + 0.25 * E("ijef,mnef->mnij", tau, oovv)
        x = E("mb,maef->abef", t1, ovvv)
        ladder = 0.5 * E("ijef,abef->ijab", tau, vvvv + x - x.transpose(1, 0, 2, 3)) + 0.125 * E("ijef,mnef,mnab->ijab", tau, oovv, tau)
        # W_mbej with <mb||ej> = -<mb||je> and <mn||ej> = -<mn||je>
        wmbej = -ovov.transpose(0, 1, 3, 2) + E("jf,mbef->mbej", t1, ovvv) + E("nb,mnje->mbej", t1, ooov) - E("jnfb,mnef->mbej", 0.5 * t2 + E("jf,nb->jnfb", t1, t1), oovv)
        r1 = E("ie,ae->ia", t1, fae) - E("ma,mi->ia", t1, fmi) + E("imae,me->ia", t2, fme) - E("nf,naif->ia", t1, ovov) \
            - 0.5 * E("imef,maef->ia", t2, ovvv) - 0.5 * E("mnae,nmei->ia", t2, -ooov.transpose(0, 1, 3, 2))
        r2 = oovv + 0.5 * E("mnab,mnij->ijab", tau, wmnij) + ladder
        x = E("ijae,be->ijab", t2, fae - 0.5 * E("mb,me->be", t1, fme))
        r2 = r2 + x - x.transpose(0, 1, 3, 2)
        x = E("imab,mj->ijab", t2, fmi + 0.5 * E("je,me->mj", t1, fme))
        r2 = r2 - x + x.transpose(1, 0, 2, 3)
        x = E("imae,mbej->ijab", t2, wmbej) - E("ie,ma,mbej->ijab", t1, t1, -ovov.transpose(0, 1, 3, 2))
        x = x - x.transpose(1, 0, 2, 3)
        r2 = r2 + x - x.transpose(0, 1, 3, 2)
        x = E("ie,jeab->ijab", t1, ovvv)
        r2 = r2 - x + x.transpose(1, 0, 2, 3)
        x = E("ma,ijmb->ijab", t1, ooov)
        r2 = r2 - x + x.transpose(0, 1, 3, 2)
        n1, n2 = r1 / d1, r2 / d2
        kept.append(np.r_[n1.ravel(), n2.ravel()])
        errors.append(kept[-1] - np.r_[t1.ravel(), t2.ravel()])
        kept, errors = kept[-7:], errors[-7:]
        size = float(np.linalg.norm(errors[-1]))
        m = len(kept)
        if m > 1:
            b = np.full((m + 1, m + 1), -1.0)
            b[m, m] = 0
            b[:m, :m] = np.array(errors) @ np.array(errors).T
            b[:m, :m] /= max(b[:m, :m].max(), 1e-300)
            c = np.linalg.lstsq(b, np.r_[np.zeros(m), -1.0], rcond=None)[0][:m]
            new = c @ np.array(kept)
            n1, n2 = new[:o * v].reshape(o, v), new[o * v:]
            n2 = _Spin(*n2.reshape(2, o, o, v, v)) if closed else n2.reshape(o, o, v, v)
        t1, t2 = n1, n2
        now = energy(t1, t2)
        if size < max(1e-7, tolerance) and abs(now - last) < tolerance:
            converged = True
            break
        last = now
    correlation = energy(t1, t2)
    out = {"energy": result.energy + correlation, "correlation": correlation, "mp2_correlation": second, "converged": converged, "iterations": iteration,
           "frozen": frozen, "t1": t1, "t2": t2.direct if closed else t2, "spatial": closed, "t1_size": float(np.linalg.norm(t1) / math.sqrt(o))}
    if triples:
        if converged:
            out["triples"] = _closed_triples(eo, ev, t1, t2.direct, g, o) if closed else _triples(eo, ev, t1, t2, oovv, ooov, ovvv)
        else:
            out["triples"] = None
        out["energy_t"] = out["energy"] + out["triples"] if converged else None
    return out


def _closed_triples(eo, ev, t1, t2, g, o):
    """(T) for a closed shell from <pq|rs> over spatial orbitals; the six orders of (ia), (jb), (kc) are added up."""
    O, V = slice(0, o), slice(o, None)
    move = g[O, V, V, V].transpose(0, 2, 1, 3)  # (ia|bd)
    stay = g[O, O, V, O].transpose(0, 2, 1, 3)  # (ia|jl)
    pair = g[O, O, V, V].transpose(0, 2, 1, 3)  # (ia|jb)
    d = ev[:, None, None] + ev[None, :, None] + ev[None, None, :]
    total = 0.0
    for i in range(o):
        for j in range(i + 1):
            for k in range(j + 1):
                w = 0.0
                for (p, q, r), back in (((i, j, k), (0, 1, 2)), ((i, k, j), (0, 2, 1)), ((j, i, k), (1, 0, 2)), ((j, k, i), (2, 0, 1)), ((k, i, j), (1, 2, 0)), ((k, j, i), (2, 1, 0))):
                    x = np.tensordot(move[p], t2[r, q], (2, 1)) - np.tensordot(stay[p, :, q], t2[:, r], (1, 0))  # [a of p, b of q, c of r]
                    w = w + x.transpose(back)
                v = w + t1[i][:, None, None] * pair[j, :, k][None] + t1[j][None, :, None] * pair[i, :, k][:, None] + t1[k][None, None] * pair[i, :, j][:, :, None]
                weight = 1.0 if i == j == k else 3.0 if i == j or j == k else 6.0
                # All orders of i, j, k give the same sum when the empty orbitals are summed over every order as well.
                z = 0.0
                for back in ((0, 1, 2), (1, 0, 2), (2, 1, 0), (0, 2, 1), (1, 2, 0), (2, 0, 1)):
                    a, b = w.transpose(back), v.transpose(back)
                    z += float(np.sum((4 * a + a.transpose(2, 0, 1) + a.transpose(1, 2, 0)) * (b - b.transpose(2, 1, 0)) / (eo[i] + eo[j] + eo[k] - d)))
                total += weight * z / 6
    return total / 3


def _triples(eo, ev, t1, t2, oovv, ooov, ovvv):
    total = 0.0
    d = ev[:, None, None] + ev[None, :, None] + ev[None, None, :]
    turn = lambda x: x - x.transpose(1, 0, 2) - x.transpose(2, 1, 0)  # P(a/bc)
    for i, j, k in combinations(range(len(eo)), 3):
        loose = joined = 0.0
        for sign, p, q, r in ((1, i, j, k), (-1, j, i, k), (-1, k, j, i)):
            loose = loose + sign * np.einsum("a,bc->abc", t1[p], oovv[q, r])
            joined = joined + sign * (np.einsum("ad,dbc->abc", t2[q, r], -ovvv[p], optimize=True) - np.einsum("mbc,ma->abc", t2[p], ooov[q, r], optimize=True))
        loose, joined = turn(loose), turn(joined)
        total += float(np.sum(joined * (joined + loose) / (eo[i] + eo[j] + eo[k] - d))) / 6
    return total


# ------------------------------------------------------------------ determinants
class Determinants:
    """All determinants with given numbers of electrons of each spin, and products with the Hamiltonian."""

    def __init__(self, one, two, alpha: int, beta: int, *, constant: float = 0.0, limit: int = 400_000):
        self.one, self.two, self.constant = np.asarray(one, float), np.asarray(two, float), float(constant)
        n = len(self.one)
        if not (0 <= alpha <= n and 0 <= beta <= n and alpha + beta):
            raise ValidationError("the electrons do not fit into the orbitals")
        self.shape = (math.comb(n, alpha), math.comb(n, beta))
        if self.shape[0] * self.shape[1] > limit:
            raise ResourceLimitExceeded(f"{self.shape[0] * self.shape[1]:,} determinants exceed the limit of {limit:,}. Freeze the core or choose fewer orbitals.")
        self.n, self.alpha, self.beta = n, alpha, beta
        self.up, self.down = self._strings(alpha), self._strings(beta)
        self.moves = [self._moves(s) for s in (self.up, self.down)]
        self.effective = self.one - 0.5 * np.einsum("prrq->pq", self.two)

    def _strings(self, k):
        return [sum(1 << q for q in c) for c in combinations(range(self.n), k)]

    def _moves(self, strings):
        """a_p+ a_q as two sparse matrices: one gives all n^2 results of a state, the other adds up n^2 states."""
        from scipy.sparse import csr_matrix
        where = {s: i for i, s in enumerate(strings)}
        rows = []
        for i, s in enumerate(strings):
            for q in range(self.n):
                if s >> q & 1:
                    rest = s ^ 1 << q
                    for p in range(self.n):
                        if not rest >> p & 1:
                            sign = (rest & ((1 << q) - 1)).bit_count() + (rest & ((1 << p) - 1)).bit_count()
                            rows.append((p * self.n + q, i, where[rest | 1 << p], 1.0 - 2 * (sign & 1)))
        pq, i, j, sign = np.array(rows, dtype=float).reshape(-1, 4).T
        pq, i, j, m = pq.astype(int), i.astype(int), j.astype(int), len(strings)
        return csr_matrix((sign, (pq * m + j, i)), (self.n ** 2 * m, m)), csr_matrix((sign, (j, pq * m + i)), (m, self.n ** 2 * m))

    def __len__(self):
        return self.shape[0] * self.shape[1]

    def excite(self, c, spins=(0, 1)):
        """a_p+ a_q c for all p, q, summed over the given spins; the shape is (n^2, determinants of each spin)."""
        n2, (na, nb) = self.n ** 2, self.shape
        out = np.zeros((n2, na, nb))
        if 0 in spins:
            out += (self.moves[0][0] @ c).reshape(n2, na, nb)
        if 1 in spins:
            out += (self.moves[1][0] @ c.T).reshape(n2, nb, na).transpose(0, 2, 1)
        return out

    def apply(self, c):
        """Hamiltonian times a state."""
        c = np.asarray(c, float).reshape(self.shape)
        n2, (na, nb) = self.n ** 2, self.shape
        g = 0.5 * (self.two.reshape(n2, n2) @ self.excite(c).reshape(n2, -1)).reshape(n2, na, nb) + self.effective.reshape(n2, 1, 1) * c
        return self.constant * c + self.moves[0][1] @ g.reshape(n2 * na, nb) + (self.moves[1][1] @ g.transpose(0, 2, 1).reshape(n2 * nb, na)).T

    def diagonal(self):
        j, k = np.einsum("ppqq->pq", self.two), np.einsum("pqqp->pq", self.two)
        fill = [np.array([[s >> q & 1 for q in range(self.n)] for s in x], float).reshape(len(x), self.n) for x in (self.up, self.down)]
        h = np.diag(self.one)
        own = [f @ h + 0.5 * np.einsum("ip,pq,iq->i", f, j - k, f) for f in fill]
        return self.constant + own[0][:, None] + own[1][None] + fill[0] @ j @ fill[1].T

    def lowest(self, count: int = 1, *, tolerance: float = 1e-8, max_iterations: int = 200):
        """Lowest energies and states (Davidson's method; small spaces are solved directly)."""
        size = len(self)
        if type(count) is not int or not 1 <= count <= min(size, 20):
            raise ValidationError("the number of states must be between 1 and 20 and not above the number of determinants")
        if size <= 400:
            m = np.array([self.apply(row).ravel() for row in np.eye(size)])
            e, v = np.linalg.eigh((m + m.T) / 2)
            return e[:count], v[:, :count].T.reshape((count,) + self.shape), True
        d = self.diagonal().ravel()
        start = np.argsort(d, kind="stable")[:max(4 * count, 12)]
        small = np.array([self.apply(np.eye(1, size, k)).ravel()[start] for k in start])
        v = np.zeros((min(len(start), 2 * count + 2), size))
        v[:, start] = np.linalg.eigh((small + small.T) / 2)[1][:, :len(v)].T
        hv = np.array([self.apply(x).ravel() for x in v])
        for _ in range(max_iterations):
            e, u = np.linalg.eigh(v @ hv.T)
            x, hx = u[:, :count].T @ v, u[:, :count].T @ hv
            rest = hx - e[:count, None] * x
            size_r = np.linalg.norm(rest, axis=1)
            if size_r.max() < math.sqrt(tolerance) * 0.1:
                return e[:count], x.reshape((count,) + self.shape), True
            if len(v) > 12 * count + 20:
                keep = u[:, :3 * count].T
                v, hv = keep @ v, keep @ hv
            for r, level in zip(rest[size_r > math.sqrt(tolerance) * 0.1], e[:count][size_r > math.sqrt(tolerance) * 0.1]):
                gap = level - d
                new = r / np.where(abs(gap) < 1e-3, 1e-3, gap)
                for _ in range(2):
                    new = new - v.T @ (v @ new)
                norm = np.linalg.norm(new)
                if norm > 1e-10:
                    v = np.vstack([v, new / norm])
                    hv = np.vstack([hv, self.apply(new / norm).ravel()])
        return e[:count], x.reshape((count,) + self.shape), False

    def lowest_of_spin(self, unpaired: int):
        """Energy, state and success for the lowest state whose total spin belongs to ``unpaired`` electrons.

        A stretched singlet can lie above a triplet; the lowest state of all would then answer another question.
        """
        want = unpaired / 2 * (unpaired / 2 + 1)
        for count in (1, 3, 6, 12):
            count = min(count, len(self))
            e, v, ok = self.lowest(count)
            for k in range(count):
                if abs(self.spin_square(v[k]) - want) < 1e-3:
                    return float(e[k]), v[k], ok
            if count == len(self):
                break
        raise ValidationError(f"no state with {unpaired} unpaired electrons was found among the lowest ones")

    def spin_square(self, c) -> float:
        """Expectation value of the squared total spin."""
        c = np.asarray(c).reshape(self.shape)
        a, b = self.excite(c, (0,)), self.excite(c, (1,))
        z = (self.alpha - self.beta) / 2
        return float(z * (z + 1) + self.beta - np.sum(a * b))

    def density(self, c) -> np.ndarray:
        """Spin-summed one-electron density matrix in the orbitals."""
        c = np.asarray(c).reshape(self.shape)
        return (self.excite(c).reshape(self.n ** 2, -1) @ c.ravel()).reshape(self.n, self.n)


def fci(result: Solution, *, frozen: int = 0, active: int | None = None, states: int = 1, limit: int = 400_000) -> dict[str, Any]:
    """Exact energies within the basis set (or an active space) for the electrons that are not frozen."""
    m = orbital_integrals(result, frozen=frozen, active=active)
    space = Determinants(m["one"], m["two"], m["alpha"], m["beta"], constant=m["constant"], limit=limit)
    e, v, ok = space.lowest(states)
    return {"energy": float(e[0]), "correlation": float(e[0]) - result.energy, "energies": e, "states": v, "converged": ok, "determinants": len(space),
            "spin_square": [space.spin_square(x) for x in v], "frozen": frozen, "orbitals": space.n, "space": space, "integrals": m}


# ------------------------------------------------------------------ excited states
def eom_ccsd(result: Solution, *, frozen: int = 0, states: int = 4, limit: int = 3000) -> dict[str, Any]:
    """Excitation energies of EOM-CCSD, from the transformed Hamiltonian in the space of all determinants.

    Exact to the definition of the method but meant for small molecules: the cost is that of full configuration interaction.
    """
    cc = ccsd(result, frozen=frozen, triples=False, tolerance=1e-10, spin_orbitals=True)
    if not cc["converged"]:
        raise ValidationError("the coupled-cluster equations did not converge")
    if not result.restricted:
        raise ValidationError("excited states need a closed-shell reference")
    m = orbital_integrals(result, frozen=frozen)
    space = Determinants(m["one"], m["two"], m["alpha"], m["beta"], constant=m["constant"], limit=limit)
    size = len(space)
    if type(states) is not int or not 1 <= states < size:
        raise ValidationError("states must be a positive number below the number of determinants")
    from scipy.sparse import csr_matrix, identity, kron
    h = np.array([space.apply(row).ravel() for row in np.eye(size)]).T
    o, v = cc["t1"].shape  # up before down, for occupied and for empty spin orbitals
    half, empty = o // 2, v // 2

    def move(spin, i, a):
        rows, part = space.moves[spin][0], space.shape[spin]
        at = (half + a) * space.n + i
        one = rows[at * part:(at + 1) * part]
        return csr_matrix(kron(one, identity(space.shape[1])) if spin == 0 else kron(identity(space.shape[0]), one))
    moves = {(i, a): move(i // half, i % half, a % empty) for i in range(o) for a in range(v) if i // half == a // empty}
    t = sum(cc["t1"][k] * x for k, x in moves.items())
    keys = list(moves)
    for n, (i, a) in enumerate(keys):
        # Pairs of equal spin occur twice, as (ia)(jb) and (ib)(ja).
        inner = [(cc["t2"][i, j, a, b] * (0.5 if i // half == j // half else 1.0), moves[j, b]) for j, b in keys[n + 1:]]
        inner = [w * x for w, x in inner if abs(w) > 1e-13]
        if inner:
            t = t + moves[i, a] @ sum(inner)
    t = np.asarray(t.todense())
    left, right, term = np.eye(size), np.eye(size), np.eye(size)
    minus = np.eye(size)
    for k in range(1, o + 2):  # T raises the number of excited electrons, so the series ends
        term, minus = term @ t / k, minus @ (-t) / k
        right, left = right + term, left + minus
    bar = left @ h @ right
    ref = [(1 << m["alpha"]) - 1, (1 << m["beta"]) - 1]
    rank = np.array([[(a & ~ref[0]).bit_count() + (b & ~ref[1]).bit_count() for b in space.down] for a in space.up]).ravel()
    keep = np.nonzero(rank <= 2)[0]
    values, vectors = np.linalg.eig(bar[np.ix_(keep, keep)])
    order = np.argsort(values.real)
    values, vectors = values[order], vectors[:, order]
    ground = cc["energy"]
    near = int(np.argmin(abs(values - ground)))
    chosen = [k for k in range(len(values)) if k != near][:states]
    spin = []
    for k in chosen:
        x = np.zeros(size)
        x[keep] = vectors[:, k].real
        full = right @ x
        full /= np.linalg.norm(full)
        spin.append(space.spin_square(full))
    return {"ground": ground, "excitation": values[chosen].real - ground, "spin_square": spin, "largest_imaginary_part": float(abs(values[chosen].imag).max()),
            "ground_check": float(abs(values[near] - ground)), "determinants": size, "space": len(keep)}


__all__ = ["Determinants", "ccsd", "core_orbitals", "eom_ccsd", "fci", "mp2", "orbital_integrals"]
