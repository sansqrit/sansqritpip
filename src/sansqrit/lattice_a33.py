"""Ground states of spins on a square grid with two kinds of tensor networks, for grids whose full state does not fit in memory.

* ``tree_ground_state``: a binary tree of tensors, improved one tensor after the other. The energy is an upper bound of the true one.
* ``Peps``: one tensor per site, linked like the grid. ``cool`` lowers the energy step by step (simple update), ``energy`` contracts the grid
  row by row with a limited bond. Both limits are approximations: raise ``bond`` and ``boundary`` until the result stops moving.

The model is  sum over neighbours of zz Z Z + xx X X + yy Y Y,  plus  hx X + hz Z  on every site, with open edges. Every result carries the
label ``approximation`` and the limits used. ``exact_ground_energy`` gives the reference up to 16 sites.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import expm

from .errors import ResourceLimitExceeded, ValidationError

_P = {"X": np.array([[0, 1], [1, 0]], complex), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0 + 0j, -1])}


@dataclass(frozen=True)
class Grid:
    """``rows`` by ``columns`` spins. Site (r, c) has the number r * columns + c."""

    rows: int
    columns: int
    zz: float = 0.0
    xx: float = 0.0
    yy: float = 0.0
    hx: float = 0.0
    hz: float = 0.0

    def __post_init__(self):
        if min(self.rows, self.columns) < 1 or self.sites > 400 or self.sites < 2 or not all(map(math.isfinite, (self.zz, self.xx, self.yy, self.hx, self.hz))):
            raise ValidationError("a grid of 2 to 400 sites with finite couplings is needed")

    @property
    def sites(self) -> int:
        return self.rows * self.columns

    def bonds(self) -> list[tuple[int, int]]:
        n, m = self.columns, self.rows
        return [(r * n + c, r * n + c + 1) for r in range(m) for c in range(n - 1)] + [(r * n + c, r * n + n + c) for r in range(m - 1) for c in range(n)]

    def terms(self) -> list[tuple[float, dict[int, str]]]:
        """Weight and letters of every term."""
        out = [(v, {a: s, b: s}) for a, b in self.bonds() for s, v in (("Z", self.zz), ("X", self.xx), ("Y", self.yy)) if v]
        return out + [(v, {k: s}) for k in range(self.sites) for s, v in (("X", self.hx), ("Z", self.hz)) if v]


def exact_ground_energy(grid: Grid) -> float:
    """Lowest energy from the full state, up to 16 sites."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    n = grid.sites
    if n > 16:
        raise ResourceLimitExceeded("the full state is used up to 16 sites")
    k = np.arange(1 << n)
    diag, flips = np.zeros(1 << n), {}
    for w, letters in grid.terms():
        x = sum(1 << q for q, s in letters.items() if s in "XY")
        z = sum(1 << q for q, s in letters.items() if s in "YZ")
        sign = np.ones(1 << n)
        for q in letters:
            if z >> q & 1:
                sign = sign * (1 - 2.0 * (k >> q & 1))
        sign = sign * w * (-1.0 if [*letters.values()] == ["Y", "Y"] else 1.0)  # Y Y = - (X Z)(X Z) here up to the order, which gives -1
        if x:
            flips[x] = flips.get(x, 0) + sign
        else:
            diag += sign

    def apply(v):
        v = v.reshape(-1)
        out = diag * v
        for x, sign in flips.items():
            out = out + (sign * v)[k ^ x]
        return out
    if n <= 3:
        return float(np.linalg.eigvalsh(np.stack([apply(e) for e in np.eye(1 << n)], axis=1))[0])
    start = np.random.default_rng(0).normal(size=1 << n)
    return float(eigsh(LinearOperator((1 << n,) * 2, matvec=apply, dtype=float), k=1, which="SA", v0=start, tol=1e-10)[0][0])


# ------------------------------------------------------------------ tree
@dataclass
class _Node:
    sites: list[int]
    left: "_Node | None" = None
    right: "_Node | None" = None
    up: "_Node | None" = None
    t: Any = None  # (left, right, up)
    size: int = 2  # of the link to the parent
    ops: dict = field(default_factory=dict)  # term number -> matrix on the link to the parent
    sums: Any = None  # all terms that lie completely below


def _halve(rows, columns, r0=0, c0=0, wide=0):
    """Split the grid into halves along its longer side, again and again."""
    if rows * columns == 1:
        return _Node([r0 * wide + c0])
    if columns >= rows:
        a, b = _halve(rows, columns // 2, r0, c0, wide), _halve(rows, columns - columns // 2, r0, c0 + columns // 2, wide)
    else:
        a, b = _halve(rows // 2, columns, r0, c0, wide), _halve(rows - rows // 2, columns, r0 + rows // 2, c0, wide)
    n = _Node(a.sites + b.sites, a, b)
    a.up = b.up = n
    return n


def tree_ground_state(grid: Grid, *, bond: int = 8, sweeps: int = 12, tolerance: float = 1e-8, seed: int = 0) -> dict[str, Any]:
    """Lowest energy found by a tree of tensors with links of at most ``bond``. Never below the true lowest energy (up to rounding)."""
    if not 1 <= bond <= 64 or sweeps < 1:
        raise ValidationError("bond is 1 to 64 and sweeps at least 1")
    from scipy.sparse.linalg import LinearOperator, eigsh
    rng, root, terms = np.random.default_rng(seed), _halve(grid.rows, grid.columns, wide=grid.columns), grid.terms()
    inner, leaves = [], []

    def visit(n):
        if n.left is None:
            leaves.append(n)
            return
        visit(n.left)
        visit(n.right)
        n.size = 1 if n.up is None else min(bond, n.left.size * n.right.size)
        t = rng.normal(size=(n.left.size * n.right.size, n.size)) + 0j
        n.t = np.linalg.qr(t)[0].reshape(n.left.size, n.right.size, n.size)
        inner.append(n)
    visit(root)
    for n in leaves:
        k = n.sites[0]
        n.sums = sum((w * _P[s[k]] for w, s in terms if set(s) == {k}), np.zeros((2, 2), complex))
        n.ops = {j: _P[s[k]] for j, (w, s) in enumerate(terms) if len(s) == 2 and k in s}

    def lift(n, a, b):
        """An operator on the two children, written on the link to the parent. None is the identity."""
        x = n.t if a is None else np.einsum("ab,bcd->acd", a, n.t)
        x = x if b is None else np.einsum("cb,abd->acd", b, x)
        return np.tensordot(n.t.conj(), x, axes=([0, 1], [0, 1]))

    def raise_(n):
        a, b = n.left, n.right
        both = a.ops.keys() & b.ops.keys()
        n.sums = lift(n, a.sums, None) + lift(n, None, b.sums) + sum((terms[j][0] * lift(n, a.ops[j], b.ops[j]) for j in both), 0)
        n.ops = {j: lift(n, a.ops[j], None) for j in a.ops.keys() - both} | {j: lift(n, None, b.ops[j]) for j in b.ops.keys() - both}
    for n in inner:
        raise_(n)

    def improve(n, above):
        """Best tensor for the surroundings ``above`` = (sum, operators) on the link to the parent; then go down into both children."""
        shape, (top, tops) = n.t.shape, above
        a, b = n.left, n.right
        both = a.ops.keys() & b.ops.keys()

        def h(v):
            t = v.reshape(shape)
            out = np.einsum("ab,bcd->acd", a.sums, t) + np.einsum("cb,abd->acd", b.sums, t)
            for j in both:
                out += terms[j][0] * np.einsum("ab,bed,ce->acd", a.ops[j], t, b.ops[j], optimize=True)
            if top is not None:
                out += np.einsum("acb,db->acd", t, top)
                for j, o in tops.items():
                    x = np.einsum("acb,db->acd", t, o)
                    out += terms[j][0] * (np.einsum("ab,bcd->acd", a.ops[j], x) if j in a.ops else np.einsum("cb,abd->acd", b.ops[j], x))
            return out.reshape(-1)
        size = n.t.size
        if size <= 40:
            _, u = np.linalg.eigh(np.stack([h(e) for e in np.eye(size, dtype=complex)], axis=1))
        else:
            _, u = eigsh(LinearOperator((size, size), matvec=h, dtype=complex), k=1, which="SA", v0=n.t.reshape(-1), tol=1e-7)
        n.t = u[:, 0].reshape(shape)  # now the only tensor that is not an isometry
        for child, other in ((a, b), (b, a)):
            if child.left is None:
                continue
            # move the centre into the child: n becomes an isometry towards it
            first = child is a
            m = n.t.transpose(1, 2, 0) if first else n.t.transpose(0, 2, 1)
            q, r = np.linalg.qr(m.reshape(-1, m.shape[2]))
            iso = q.reshape(*m.shape[:2], -1)  # with few outside states the link becomes narrower; nothing is lost
            child.t = np.einsum("abd,cd->abc", child.t, r)
            new = np.einsum("ade,ab,bdf->ef", iso.conj(), other.sums, iso, optimize=True)
            ops = {}
            if top is not None:
                new = new + np.einsum("ade,db,abf->ef", iso.conj(), top, iso, optimize=True)
                for j, o in tops.items():
                    if j in other.ops:
                        new = new + terms[j][0] * np.einsum("ade,ab,dc,bcf->ef", iso.conj(), other.ops[j], o, iso, optimize=True)
                    elif j in child.ops:
                        ops[j] = np.einsum("ade,db,abf->ef", iso.conj(), o, iso, optimize=True)
            for j in both:
                ops[j] = np.einsum("ade,ab,bdf->ef", iso.conj(), other.ops[j], iso, optimize=True)
            improve(child, (new, ops))
            # and back: the child becomes an isometry towards n
            l, r_, u_ = child.t.shape
            q, r = np.linalg.qr(child.t.reshape(l * r_, u_))
            child.t, child.size = q.reshape(l, r_, -1), q.shape[1]
            back = np.einsum("adb,cb->adc", iso, r)  # (other child, up, child)
            n.t = back.transpose(2, 0, 1) if first else back.transpose(0, 2, 1)
            raise_(child)
    history: list[float] = []
    for _ in range(sweeps):
        improve(root, (None, {}))
        raise_(root)
        now = float((root.sums[0, 0] / np.vdot(root.t, root.t)).real)
        history.append(now)
        if len(history) > 1 and abs(history[-2] - now) < tolerance * max(1, abs(now)):
            break
    return {"energy": history[-1], "energy_per_site": history[-1] / grid.sites, "history": history, "bond": bond, "sweeps": len(history), "numbers": int(sum(n.t.size for n in inner)),
            "approximation": f"variational: a binary tree with links of at most {bond}; the energy is an upper bound"}


# ------------------------------------------------------------------ PEPS
class Peps:
    """One tensor for every site with links (up, left, down, right, spin). Starts with all spins in one state, close to ``start``."""

    def __init__(self, grid: Grid, *, start: tuple[complex, complex] = (1.0, 0.0), alternate: bool = False):
        a = np.array(start, complex)
        if a.shape != (2,) or not np.linalg.norm(a) > 0:
            raise ValidationError("start is a state of one spin")
        a, self.grid, self.bond = a / np.linalg.norm(a), grid, 1
        other = np.array([-a[1].conj(), a[0].conj()])
        self.t = {(r, c): (other if alternate and (r + c) % 2 else a).reshape(1, 1, 1, 1, 2).copy() for r in range(grid.rows) for c in range(grid.columns)}
        self.w = {}  # weights on the links: ("h", r, c) to the right of (r, c), ("v", r, c) below it
        for r in range(grid.rows):
            for c in range(grid.columns):
                if c + 1 < grid.columns:
                    self.w["h", r, c] = np.ones(1)
                if r + 1 < grid.rows:
                    self.w["v", r, c] = np.ones(1)

    def _around(self, r, c, skip=None):
        """The tensor with the weights of its links, except one."""
        t = self.t[r, c]
        for axis, key in enumerate((("v", r - 1, c), ("h", r, c - 1), ("v", r, c), ("h", r, c))):
            if key in self.w and key != skip:
                t = t * self.w[key].reshape([-1 if k == axis else 1 for k in range(5)])
        return t

    def _bond_gate(self, a, b, key, gate, bond):
        axis = 3 if key[0] == "h" else 2
        ta, tb = self._around(*a, skip=key), self._around(*b, skip=key)
        back = {3: 1, 2: 0}[axis]
        ma, mb = np.moveaxis(ta, axis, 3), np.moveaxis(tb, back, 3)  # (three links, link, spin)
        sa, sb = ma.shape[:3], mb.shape[:3]
        qa, ra = np.linalg.qr(ma.reshape(math.prod(sa), -1))
        qb, rb = np.linalg.qr(mb.reshape(math.prod(sb), -1))
        link = len(self.w[key])
        ra, rb = ra.reshape(-1, link, 2), rb.reshape(-1, link, 2)
        pair = np.einsum("xls,l,ylt,uvst->xuyv", ra, self.w[key], rb, gate, optimize=True)
        x, _, y, _ = pair.shape
        u, s, v = np.linalg.svd(pair.reshape(x * 2, y * 2), full_matrices=False)
        keep = max(1, min(bond, int((s > 1e-12 * s[0]).sum())))
        lost = float((s[keep:] ** 2).sum() / (s**2).sum())
        s = s[:keep] / np.linalg.norm(s[:keep])
        na = np.tensordot(qa, u[:, :keep].reshape(x, 2, keep), axes=(1, 0)).reshape(*sa, 2, keep)
        nb = np.tensordot(qb, v[:keep].T.reshape(y, 2, keep), axes=(1, 0)).reshape(*sb, 2, keep)
        na, nb = np.moveaxis(np.moveaxis(na, 4, 3), 3, axis), np.moveaxis(np.moveaxis(nb, 4, 3), 3, back)
        self.w[key] = s
        for site, t in ((a, na), (b, nb)):  # take the outer weights out again
            for ax, k in enumerate((("v", site[0] - 1, site[1]), ("h", site[0], site[1] - 1), ("v", *site), ("h", *site))):
                if k in self.w and k != key:
                    t = t / self.w[k].reshape([-1 if j == ax else 1 for j in range(5)])
            self.t[site] = t / np.abs(t).max()
        return lost

    def cool(self, *, bond: int, steps: tuple[tuple[float, int], ...] = ((0.1, 60), (0.03, 80), (0.01, 100), (0.003, 100))) -> float:
        """Imaginary time steps (length, count) with links of at most ``bond``. Returns the largest weight thrown away in the last round."""
        if not 1 <= bond <= 8:
            raise ValidationError("bond is 1 to 8")
        g, eye, lost = self.grid, np.eye(2), 0.0
        links = {(r, c): sum(k in self.w for k in (("v", r - 1, c), ("h", r, c - 1), ("v", r, c), ("h", r, c))) for r, c in self.t}
        single = g.hx * _P["X"] + g.hz * _P["Z"]
        pairs = [(key, key[1:], (key[1], key[2] + 1) if key[0] == "h" else (key[1] + 1, key[2])) for key in sorted(self.w, key=lambda k: (k[0], k[2] % 2 if k[0] == "h" else k[1] % 2, k))]
        for length, count in steps:
            gates = {}
            for key, a, b in pairs:
                kind = links[a], links[b]
                if kind not in gates:
                    h = g.zz * np.kron(_P["Z"], _P["Z"]) + g.xx * np.kron(_P["X"], _P["X"]) + g.yy * np.kron(_P["Y"], _P["Y"]) + np.kron(single / kind[0], eye) + np.kron(eye, single / kind[1])
                    gates[kind] = expm(-length / 2 * h).reshape(2, 2, 2, 2)
            for _ in range(count):
                lost = 0.0
                for key, a, b in [*pairs, *pairs[::-1]]:  # there and back: second order in the step
                    lost = max(lost, self._bond_gate(a, b, key, gates[links[a], links[b]], bond))
        self.bond = bond
        return lost

    def _site(self, r, c):
        """The tensor with the square root of every weight around it."""
        t = self.t[r, c]
        for axis, key in enumerate((("v", r - 1, c), ("h", r, c - 1), ("v", r, c), ("h", r, c))):
            if key in self.w:
                t = t * np.sqrt(self.w[key]).reshape([-1 if k == axis else 1 for k in range(5)])
        return t

    def means(self, terms: list[tuple[float, dict[int, str]]], *, boundary: int) -> tuple[float, float]:
        """Sum of the means of terms on one site or on neighbours, and the largest relative weight cut away at the boundary."""
        rows, columns = self.grid.rows, self.grid.columns
        if boundary < 1:
            raise ValidationError("boundary must be positive")
        sites = {k: self._site(*k) for k in self.t}

        def double(r, c, op=None):
            t = sites[r, c]
            u = t if op is None else np.einsum("abcds,zs->abcdz", t, _P[op])
            m = np.einsum("abcds,efghs->aebfcgdh", u, t.conj(), optimize=True)
            s = t.shape
            return m.reshape(s[0] ** 2, s[1] ** 2, s[2] ** 2, s[3] ** 2)
        plain = {k: double(*k) for k in self.t}
        cut = [0.0]

        def squeeze(row, state):
            """Put a row of tensors (up, left, down, right) under a chain (left, up, right) and shorten its links."""
            new = [np.einsum("aub,uldr->aldbr", s, t, optimize=True).reshape(s.shape[0] * t.shape[1], t.shape[2], s.shape[2] * t.shape[3]) for s, t in zip(state, row)]
            for k in range(len(new) - 1):
                a, d, b = new[k].shape
                q, r = np.linalg.qr(new[k].reshape(a * d, b))
                new[k], new[k + 1] = q.reshape(a, d, -1), np.tensordot(r, new[k + 1], axes=(1, 0))
            for k in range(len(new) - 1, 0, -1):
                a, d, b = new[k].shape
                u, s, v = np.linalg.svd(new[k].reshape(a, d * b), full_matrices=False)
                keep = min(boundary, max(1, int((s > 1e-14 * s[0]).sum())))
                cut[0] = max(cut[0], float((s[keep:] ** 2).sum() / (s**2).sum()))
                new[k], new[k - 1] = v[:keep].reshape(keep, d, b), np.tensordot(new[k - 1], u[:, :keep] * s[:keep], axes=(2, 0))
            new[0] = new[0] / np.linalg.norm(new[0])  # every mean is a ratio, so sizes do not matter
            return new
        first = [np.ones((1, 1, 1), complex)] * columns
        above, below = [first], [first]
        for r in range(rows):
            above.append(squeeze([plain[r, c] for c in range(columns)], above[-1]))
        for r in range(rows - 1, -1, -1):
            below.append(squeeze([plain[r, c].transpose(2, 1, 0, 3) for c in range(columns)], below[-1]))
        below = below[::-1]

        def strip(top, bottom, layers):
            """Contract the rows ``layers`` between the chain above and the chain below."""
            env = np.ones((1,) * (len(layers) + 2), complex)
            for c in range(columns):
                x = np.tensordot(env, top[c], axes=(0, 0))  # links of layers..., bottom, up, new top link
                x = np.moveaxis(x, (-2, -1), (0, 1))  # up, top link, layers..., bottom
                for j, row in enumerate(layers):  # up joins (up, left) of the layer
                    x = np.tensordot(row[c], x, axes=([0, 1], [0, 2 + j]))  # down, right, top link, done..., rest..., bottom
                    x = np.moveaxis(x, 1, 2 + j)
                x = np.tensordot(x, bottom[c], axes=([0, x.ndim - 1], [1, 0]))
                env = x
            return complex(env.reshape(-1)[0])
        total, norms = 0.0, {}
        for w, letters in terms:
            at = {divmod(k, columns): s for k, s in letters.items()}
            r0, r1 = min(r for r, _ in at), max(r for r, _ in at)
            if len(at) > 2 or r1 - r0 > 1:
                raise ValidationError("terms act on one site or on two neighbours")
            layers = [[double(r, c, at[r, c]) if (r, c) in at else plain[r, c] for c in range(columns)] for r in range(r0, r1 + 1)]
            if (r0, r1) not in norms:
                norms[r0, r1] = strip(above[r0], below[r1 + 1], [[plain[r, c] for c in range(columns)] for r in range(r0, r1 + 1)])
            total += w * (strip(above[r0], below[r1 + 1], layers) / norms[r0, r1]).real
        return total, cut[0]

    def energy(self, *, boundary: int = 16) -> dict[str, Any]:
        """Energy with chains of at most ``boundary`` links. It is no upper bound if that is too small."""
        e, cut = self.means(self.grid.terms(), boundary=boundary)
        return {"energy": e, "energy_per_site": e / self.grid.sites, "bond": self.bond, "boundary": boundary, "largest_cut": cut, "numbers": int(sum(t.size for t in self.t.values())),
                "approximation": f"simple update with links of at most {self.bond}, contracted with chains of at most {boundary} links"}


__all__ = ["Grid", "exact_ground_energy", "tree_ground_state", "Peps"]
