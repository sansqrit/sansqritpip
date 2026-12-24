"""States as a Clifford circuit applied to a tensor train: cheap where one of the two is cheap.

    state = StabilizerTrain.from_circuit(circuit)      # hundreds of qubits, any number of Clifford gates, tens of T gates
    state.expectation("Z0 Z7")
    state.sample(100, seed=1)
    state.report()["bond"]                             # what the T gates have cost

The state is U |v>. The Clifford part U is kept as the images of all Pauli operators, so Clifford gates never touch the train |v>.
Another rotation exp(-i a/2 P) becomes a rotation about the image of P on the train. If that image flips a site that is still |0>,
a Clifford gate moves the rotation onto this one site and the train does not grow; so the first n independent rotations are free.
The same trick makes most measurements as cheap as in a stabilizer simulator.

References: https://arxiv.org/abs/2403.08724 (stabilizer tensor networks), https://arxiv.org/abs/2412.17209 (rotations without growth).
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError
from .structures_a29 import _PAULI, MovingTrain

Image = tuple[int, int, int]  # (x, z, p) stands for i^p X^x Z^z, with one bit per qubit in x and z


def multiply(a: Image, b: Image) -> Image:
    return a[0] ^ b[0], a[1] ^ b[1], (a[2] + b[2] + 2 * (a[1] & b[0]).bit_count()) & 3


def read_pauli(text: str | Mapping[int, str], n: int) -> Image:
    """``"Z0 X3"`` or ``{0: "Z", 3: "X"}`` as an image."""
    try:
        items = [(int(k), v) for k, v in text.items()] if isinstance(text, Mapping) else [(int(w[1:]), w[0]) for w in text.split() if w != "I"]
    except (ValueError, AttributeError):
        raise ValidationError("write a Pauli operator as 'Z0 X3'") from None
    x = z = p = 0
    for q, name in items:
        if not 0 <= q < n or name not in ("X", "Y", "Z") or (x | z) >> q & 1:
            raise ValidationError(f"{name}{q} does not fit to {n} qubits, or the qubit is named twice")
        x |= (name != "Z") << q
        z |= (name != "X") << q
        p += name == "Y"
    return x, z, p & 3


class StabilizerTrain:
    """A state on ``n`` qubits, at first |0...0>. ``error`` bounds the distance that shortening the train has caused."""

    def __init__(self, n: int, *, max_bond: int = 256, tolerance: float = 1e-12, exact: bool = False):
        if type(n) is not int or not 1 <= n <= 4096:
            raise ValidationError("the number of qubits must be between 1 and 4096")
        self.n, self.train = n, MovingTrain(n, max_bond=max_bond, tolerance=tolerance, exact=exact)
        self.x: list[Image] = [(1 << q, 0, 0) for q in range(n)]  # images of X_q
        self.z: list[Image] = [(0, 1 << q, 0) for q in range(n)]
        self.free = (1 << n) - 1  # sites that are |0> and not entangled
        self.rotations = self.free_rotations = 0

    @classmethod
    def from_circuit(cls, circuit: Any, *, max_bond: int = 256, tolerance: float = 1e-12, exact: bool = False) -> "StabilizerTrain":
        """Run a circuit of gates. ``exact`` raises an error where the train would have to be shortened."""
        from .interop import as_ir
        c = as_ir(circuit)
        s = cls(c.n_qubits, max_bond=max_bond, tolerance=tolerance, exact=exact)
        s.run(c)
        return s

    def run(self, circuit: Any) -> "StabilizerTrain":
        from .interop import as_ir
        from .magic_a33 import primitives
        from .qir_a29 import lower_gates
        c = as_ir(circuit)
        if c.n_qubits != self.n:
            raise ValidationError(f"the circuit has {c.n_qubits} qubits and the state {self.n}")
        for name, *a in primitives(lower_gates(c, {"H", "X", "Y", "Z", "S", "Sdg", "T", "Tdg", "SX", "SXdg", "CNOT", "CZ", "SWAP", "Rx", "Ry", "Rz", "Phase"}))[0]:
            if name == "R":
                self.rotate(self.z[a[0]], a[1])
            else:
                self._clifford(name, *a)
        return self

    def copy(self) -> "StabilizerTrain":
        s = object.__new__(type(self))
        s.__dict__.update(self.__dict__)
        s.x, s.z = list(self.x), list(self.z)
        s.train = object.__new__(MovingTrain)
        s.train.__dict__.update(self.train.__dict__)
        s.train.cores = list(self.train.cores)
        return s

    # ------------------------------------------------------------- Clifford gates
    def _clifford(self, name: str, a: int, b: int = 0) -> None:
        x, z = self.x, self.z
        if name == "H":
            x[a], z[a] = z[a], x[a]
        elif name == "S":  # b times
            if b % 2:
                x[a] = multiply(x[a], z[a])
            x[a] = (*x[a][:2], (x[a][2] - b) & 3 if b % 2 else (x[a][2] + b) & 3)
        elif name == "X":
            z[a] = (*z[a][:2], z[a][2] ^ 2)
        elif name == "CX":
            x[a], z[b] = multiply(x[a], x[b]), multiply(z[a], z[b])
        elif name == "CZ":
            x[a], x[b] = multiply(x[a], z[b]), multiply(z[a], x[b])
        else:
            raise ValidationError(f"{name} is not a Clifford gate here")

    def image(self, pauli: str | Mapping[int, str] | Image) -> Image:
        """The operator that acts on the train as the given one acts on the state."""
        x, z, p = pauli if isinstance(pauli, tuple) else read_pauli(pauli, self.n)
        out: Image = (0, 0, p)
        for q in _bits(x | z):
            if x >> q & 1:
                out = multiply(out, self.x[q])
            if z >> q & 1:
                out = multiply(out, self.z[q])
        return out

    def _absorb(self, j: int, rest: Image) -> None:
        """U -> U V for V = |0><0| + |1><1| Q with site j as control. V changes nothing while site j is |0>."""
        one, qx, qz = 1 << j, rest[0], rest[1]
        for rows in (self.x, self.z):
            for k, (x, z, p) in enumerate(rows):
                a, b, ax, az = x & one, z & one, x & ~one, z & ~one
                turned = ((ax & qz).bit_count() + (az & qx).bit_count()) & 1  # Q A Q = -A
                if a or turned:  # i^p X^a Z^b A becomes i^p (X Q)^a Z^b Z^turned A
                    out: Image = (a, 0, p)
                    if a:
                        out = multiply(out, rest)
                    if b:
                        out = multiply(out, (0, one, 0))
                    if turned:
                        out = multiply(out, (0, one, 0))
                    rows[k] = multiply(out, (ax, az, 0))

    # ------------------------------------------------------------- the train
    def _shift(self, image: Image) -> tuple[Image, int | None, Image]:
        """Without what does nothing on free sites; and a free site that the operator flips, with the rest of the operator."""
        x, z, p = image
        flips = x & self.free
        if not flips:
            return (x, z & ~self.free, p), None, image
        j = flips.bit_length() - 1
        one = 1 << j
        # i^p X^x Z^z = (i^e X_j Z_j^b) (i^(p-e) rest), with e = 1 for Y so that both factors are Hermitian
        e = z >> j & 1
        return image, j, (x & ~one, z & ~one, (p - e) & 3)

    def _apply(self, a: complex, b: complex, image: Image) -> None:
        """a + b P on the train."""
        x, z, p = image
        support = x | z
        sign = (p - (x & z).bit_count()) & 3
        if sign & 1:
            raise ValidationError("the operator is not Hermitian")
        b = -b if sign else b
        if not support:
            c = self.train.cores
            c[self.train.center] = c[self.train.center] * (a + b)
            return
        name = lambda q: _PAULI["IXZY"[(x >> q & 1) + 2 * (z >> q & 1)]]  # noqa: E731
        sites = [self.n - 1 - q for q in range(support.bit_length() - 1, _low(support) - 1, -1)]
        eye = _PAULI["I"]
        if len(sites) == 1:
            tensors = [(a * eye + b * name(self.n - 1 - sites[0])).reshape(1, 2, 2, 1)]
        else:
            tensors = []
            for k, s in enumerate(sites):
                m = name(self.n - 1 - s)
                if k == 0:
                    t = np.stack([a * eye, b * m], axis=-1)[None]
                elif k == len(sites) - 1:
                    t = np.stack([eye, m])[..., None]
                else:
                    t = np.zeros((2, 2, 2, 2), complex)
                    t[0, :, :, 0], t[1, :, :, 1] = eye, m
                tensors.append(t)
        self.train.apply_cores(sites[0], sites[-1], tensors)

    def rotate(self, image: Image, angle: float) -> None:
        """exp(-i angle/2 P) for the image of P."""
        if not isinstance(angle, (int, float)) or not math.isfinite(angle):
            raise ValidationError("the angle is not a number")
        self.rotations += 1
        image, j, rest = self._shift(image)
        c, s = math.cos(angle / 2), -1j * math.sin(angle / 2)
        if j is None:
            self._apply(c, s, image)
            return
        self.free_rotations += 1
        one = 1 << j
        self._absorb(j, rest)
        self._apply(c, s, (one, image[1] & one, 1 if image[1] & one else 0))
        self.free &= ~one

    # ------------------------------------------------------------- numbers
    def _mean(self, image: Image) -> float:
        image, j, _ = self._shift(image)
        if j is not None:
            return 0.0
        x, z, p = image
        sign = -1.0 if (p - (x & z).bit_count()) & 2 else 1.0
        support = x | z
        if not support:
            return sign
        lo, hi, t = self.n - support.bit_length(), self.n - 1 - _low(support), self.train
        t.move_to(min(max(t.center, lo), hi))  # then everything outside of lo..hi is orthogonal and drops out
        e = np.eye(t.cores[lo].shape[0], dtype=complex)
        for k in range(lo, hi + 1):
            q, core = self.n - 1 - k, t.cores[k]
            m = _PAULI["IXZY"[(x >> q & 1) + 2 * (z >> q & 1)]]
            e = np.einsum("ab,axc,xy,byd->cd", e, core.conj(), m, core, optimize=True)
        return float(sign * np.trace(e).real)

    def expectation(self, pauli: str | Mapping[int, str]) -> float:
        """The mean value of a product of Pauli operators."""
        return self._mean(self.image(pauli))

    def measure(self, qubit: int, *, value: int | None = None, rng: Any = None) -> tuple[int, float]:
        """Measure a qubit, or project it onto ``value``. Returns the outcome and its probability; the state changes."""
        if type(qubit) is not int or not 0 <= qubit < self.n or value not in (None, 0, 1):
            raise ValidationError("no such qubit or outcome")
        image, j, rest = self._shift(self.z[qubit])
        p1 = 0.5 if j is not None else min(1.0, max(0.0, (1 - self._mean(image)) / 2))
        if value is None:
            value = int((rng or np.random.default_rng()).random() < p1)
        p = p1 if value else 1 - p1
        if p < 1e-14:
            raise ValidationError("this outcome cannot occur")
        if j is None:
            self._apply(0.5, -0.5 if value else 0.5, image)
            t = self.train
            t.cores[t.center] = t.cores[t.center] / np.linalg.norm(t.cores[t.center])
            return value, p
        # (1 +- X_j Q) |0> is V (1 +- X_j) |0>: another Clifford gate, and the site is |0> again
        self._absorb(j, rest)
        self._local(j, bool(image[1] >> j & 1), value)
        return value, p

    def _local(self, j: int, y: bool, value: int) -> None:
        """U -> U W, where W |0> has X = (-1)^value on site j, or Y = (-1)^value."""
        one = 1 << j
        # W = Z^value H for X and S Z^value H for Y; so W†ZW = X, and W†XW = (-1)^value Z or (-1)^value Y
        wz: Image = (one, 0, 0)
        wx: Image = (one, one, (1 + 2 * value) & 3) if y else (0, one, 2 * value)
        for rows in (self.x, self.z):
            for k, (x, z, p) in enumerate(rows):
                if (x | z) & one:
                    out: Image = (0, 0, p)
                    if x & one:
                        out = multiply(out, wx)
                    if z & one:
                        out = multiply(out, wz)
                    rows[k] = multiply(out, (x & ~one, z & ~one, 0))

    @property
    def error(self) -> float:
        """A bound on the distance that shortening the train has caused; 0 if nothing was cut."""
        return self.train.error

    def probability(self, bits: str | int) -> float:
        """The probability of one outcome of measuring all qubits, qubit 0 on the right."""
        if isinstance(bits, str):
            if len(bits) != self.n or set(bits) - {"0", "1"}:
                raise ValidationError(f"give {self.n} bits")
            bits = int(bits, 2)
        if type(bits) is not int or not 0 <= bits < 1 << self.n:
            raise ValidationError(f"give an outcome of {self.n} bits")
        s, p = self.copy(), 1.0
        for q in range(self.n):
            try:
                p *= s.measure(q, value=bits >> q & 1)[1]
            except ValidationError:
                return 0.0
        return p

    def sample(self, shots: int, *, seed: int | None = None) -> dict[str, int]:
        """Counts of measuring all qubits. Shots that agree so far share their work."""
        if type(shots) is not int or not 1 <= shots <= 100_000:
            raise ValidationError("give 1 to 100,000 shots")
        rng, counts, todo = np.random.default_rng(seed), {}, [(self.copy(), 0, shots, 0)]
        while todo:
            state, q, m, bits = todo.pop()
            if q == self.n:
                key = format(bits, f"0{self.n}b")
                counts[key] = counts.get(key, 0) + m
                continue
            mean = state._mean(state.z[q])
            ones = int(rng.binomial(m, min(1.0, max(0.0, (1 - mean) / 2))))
            for value, part in ((0, m - ones), (1, ones)):
                if part:
                    s = state.copy() if 0 < ones < m and value == 0 else state
                    s.measure(q, value=value)
                    todo.append((s, q + 1, part, bits | value << q))
        return dict(sorted(counts.items()))

    def report(self) -> dict[str, Any]:
        """How large the state has become. ``free_rotations`` did not make the train larger."""
        t = self.train
        return {"qubits": self.n, "rotations": self.rotations, "free_rotations": self.free_rotations, "bond": max(c.shape[2] for c in t.cores), "largest_bond": t.peak,
                "bytes": sum(c.nbytes for c in t.cores) + 2 * self.n * (2 * ((self.n + 7) // 8) + 1), "error_bound": t.error}


def _low(x: int) -> int:
    return (x & -x).bit_length() - 1


def _bits(x: int):
    while x:
        k = _low(x)
        yield k
        x &= x - 1


__all__ = ["StabilizerTrain", "multiply", "read_pauli"]
