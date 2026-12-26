"""Does a compressed form pay off? Bytes, time to build, time per use and error next to the ordinary way, on this computer.

    for line in study():
        print(line)

The ordinary way is always the better one of a plain array and SciPy's compressed rows (or NumPy and Python where these fit).
A form that is larger or slower is listed as such. Results that leave their proven limit raise an error.
"""
from __future__ import annotations

import math
import time
import tracemalloc
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from .errors import ValidationError, VerificationError
from .quantum.circuit_ir import CircuitIR


@dataclass(frozen=True)
class FormLine:
    """One comparison. ``pays_after`` is the number of uses after which building and using the form took less time than the ordinary way; infinity if never."""

    form: str
    case: str
    bytes: int
    plain_bytes: int
    build_seconds: float
    use_seconds: float
    plain_seconds: float
    peak_bytes: int
    error: float  # largest difference of the results, relative to the largest entry
    limit: float  # what the form promises; 0 for exact forms, whose results may differ by rounding of the use only
    round_trip: bool | None  # True: reading back gives the same numbers

    @property
    def smaller(self) -> float:
        return self.plain_bytes / max(1, self.bytes)

    @property
    def faster(self) -> float:
        return self.plain_seconds / self.use_seconds

    @property
    def pays_after(self) -> float:
        gain = self.plain_seconds - self.use_seconds
        return math.ceil(self.build_seconds / gain) if gain > 0 else math.inf

    def __str__(self) -> str:
        after = "never faster" if math.isinf(self.pays_after) else f"pays after {self.pays_after} uses"
        kind = "exact" if self.round_trip else f"error {self.error:.0e} (limit {self.limit:.0e})"
        return f"{self.form:<22} {self.case:<34} {self.smaller:9.3g} x smaller  {self.faster:9.3g} x faster  {after:<24} {kind}"


def _best(f: Callable[[], Any], repeats: int) -> tuple[float, Any]:
    """Shortest time; quick functions run several times per measurement."""
    t = time.perf_counter()
    out = f()
    first = time.perf_counter() - t
    many = max(1, min(1000, int(2e-4 / max(first, 1e-7))))
    best = first
    for _ in range(repeats):
        t = time.perf_counter()
        for _ in range(many):
            f()
        best = min(best, (time.perf_counter() - t) / many)
    return best, out


def measure(form: str, case: str, build: Callable[[], Any], use: Callable[[Any], Any], plain: Sequence[tuple[Any, Callable[[Any], Any], int]], *, original: Any = None, back: Callable[[Any], Any] | None = None, limit: float | Callable[[Any], float] = 0.0, size: Callable[[Any], int] | None = None, repeats: int = 5) -> FormLine:
    """Compare one form with one or more ordinary ways ``(object, use, bytes)``; the smallest and the fastest of these count, even if they are different ones.

    ``limit`` is the allowed largest difference relative to the largest entry of the result. With ``back`` and ``original`` the form must give back the same numbers."""
    if not plain or repeats < 1:
        raise ValidationError("at least one ordinary way and one repetition are needed")
    build_seconds, f = _best(build, 1)
    running = tracemalloc.is_tracing()
    if not running:
        tracemalloc.start()
    tracemalloc.reset_peak()
    before = tracemalloc.get_traced_memory()[0]
    build()
    peak = max(0, tracemalloc.get_traced_memory()[1] - before)
    if not running:
        tracemalloc.stop()
    seconds, got = _best(lambda: use(f), repeats)
    times = [_best(lambda o=o, u=u: u(o), repeats) for o, u, _ in plain]
    want = np.asarray(times[0][1])
    got = np.asarray(got)
    if got.shape != want.shape:
        raise VerificationError(f"{form}: the results have different shapes")
    scale = float(abs(want).max(initial=0)) or 1.0
    error = float(abs(got - want).max(initial=0) / scale) if want.dtype != bool else float((got != want).any())
    allowed = float(limit(f)) if callable(limit) else float(limit)
    if not error <= allowed + 1e-11 * bool(want.dtype.kind in "fc"):
        raise VerificationError(f"{form}, {case}: the error {error:.2e} is above the limit {allowed:.2e}")
    same = None
    if back is not None:
        a, b = np.asarray(back(f)), np.asarray(original)
        same = a.shape == b.shape and bool((a == b).all())
        if not same:
            raise VerificationError(f"{form}, {case}: reading back gave other numbers")
    return FormLine(form, case, int(size(f) if size else f.bytes), min(b for *_, b in plain), build_seconds, seconds, min(t for t, _ in times), int(peak), error, allowed, same)


def _csr_bytes(m: Any) -> int:
    return m.data.nbytes + m.indices.nbytes + m.indptr.nbytes


def measure_matrix(form: str, case: str, matrix: Any, build: Callable[[Any], Any], *, exact: bool = False, limit: float | Callable[[Any], float] = 0.0, seed: int = 0, repeats: int = 5) -> FormLine:
    """A form with ``@`` and ``bytes`` against the plain array and compressed rows, for the product with one vector."""
    a = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
    x, rows = np.random.default_rng(seed).normal(size=a.shape[1]), sparse.csr_matrix(a)
    ways = [(a, lambda m: m @ x, a.nbytes), (rows, lambda m: m @ x, _csr_bytes(rows))]
    return measure(form, case, lambda: build(a), lambda f: f @ x, ways, original=a if exact else None, back=(lambda f: f.dense()) if exact else None, limit=limit, repeats=repeats)


def crossover(sizes: Sequence[int], line: Callable[[int], FormLine]) -> dict[str, Any]:
    """The same case in growing sizes: from which size on is the form smaller, and from which on faster, for all larger sizes that were measured?"""
    lines = [line(n) for n in sizes]

    def since(good):
        out = None
        for n, x in zip(sizes, lines):
            out = (n if out is None else out) if good(x) else None
        return out
    return {"lines": lines, "smaller_from": since(lambda x: x.smaller > 1), "faster_from": since(lambda x: x.faster > 1)}


# ------------------------------------------------------------------ products of approximate operators
class Chain:
    """A product of operators, first one applied first, whose approximations share one budget.

    ``parts`` are functions that take a tolerance and give (form, limit of the spectral-norm error, limit of the spectral norm). The tolerance is made
    smaller until the proven limit of the whole product is below ``budget``."""

    def __init__(self, parts: Sequence[Callable[[float], tuple[Any, float, float]]], budget: float):
        if not parts or not budget > 0:
            raise ValidationError("at least one part and a positive budget are needed")
        self.tolerance = budget / len(parts)
        for _ in range(20):
            built = [p(self.tolerance) for p in parts]
            self.error_bound = math.prod(n + e for _, e, n in built) - math.prod(n for *_, n in built)
            if self.error_bound <= budget:
                self.forms = [f for f, *_ in built]
                return
            self.tolerance *= min(0.5, 0.9 * budget / self.error_bound)
        raise ValidationError("the budget cannot be kept with these parts")

    @property
    def bytes(self) -> int:
        return sum(f.bytes for f in self.forms)

    def __matmul__(self, x: Any) -> np.ndarray:
        for f in self.forms:
            x = f @ x
        return x


# ------------------------------------------------------------------ growth of a cut
def split_growth(qubits: int = 10, crossings: Sequence[int] = (0, 1, 2, 3, 4), *, depth: int = 4, seed: int = 0) -> list[dict[str, float]]:
    """How an operator that is cut in the middle grows with the number of CNOT gates across the cut, against the ordinary state simulation of the same circuit."""
    from .lowrank_a35 import split_operator
    from .quantum.simulator import apply_matrix, circuit_unitary, instruction_matrix
    if not 2 <= qubits <= 12 or qubits % 2:
        raise ValidationError("an even number of 2 to 12 qubits is needed")
    rng, half, out = np.random.default_rng(seed), qubits // 2, []
    x = rng.normal(size=1 << qubits) + 1j * rng.normal(size=1 << qubits)
    x /= np.linalg.norm(x)
    for k in crossings:
        c = CircuitIR(qubits)

        def layer():
            for _ in range(depth):
                for q in range(qubits):
                    c.append("Ry", [q], [float(rng.uniform(0, 6))]).append("Rz", [q], [float(rng.uniform(0, 6))])
                for q in (*range(half - 1), *range(half, qubits - 1)):
                    c.cx(q, q + 1)
        layer()
        for _ in range(k):
            c.cx(half - 1, half)
            layer()
        u = circuit_unitary(c)

        def simulate():
            y = x
            for i in c:
                y = apply_matrix(y, qubits, instruction_matrix(i), i.qubits)
            return y
        line = measure("operator in two halves", f"{k} CNOTs across", lambda: split_operator(u, half), lambda s: s @ x, [(u, lambda m: m @ x, u.nbytes)], limit=1e-10)
        s = split_operator(u, half)
        plain, want = _best(simulate, 3)
        out.append({"crossings": k, "rank": s.rank, "largest_rank": min(2**k, 4**half), "bytes": s.bytes, "matrix_bytes": u.nbytes, "peak_bytes": line.peak_bytes, "split_seconds": line.use_seconds, "simulation_seconds": plain,
                    "matrix_seconds": line.plain_seconds, "difference": float(np.linalg.norm(s @ x - want)), "gates": len(c)})
    return out


# ------------------------------------------------------------------ the whole list
def study(*, size: int = 1024, repeats: int = 5, seed: int = 0, only: Sequence[str] | None = None) -> list[FormLine]:
    """All forms of this release on matrices that suit them and on one that does not. ``size`` is the side of the matrices, a power of two from 256."""
    from . import exactforms_a35 as e, layouts_a35 as y, lowrank_a35 as r
    from .quantum.circuit_ir import qft_circuit
    from .quantum.simulator import circuit_unitary
    if size < 256 or size & (size - 1):
        raise ValidationError("the size is a power of two from 256")
    rng, n, bits = np.random.default_rng(seed), size, size.bit_length() - 1
    lines: list[FormLine] = []
    want = lambda name: only is None or name in only
    one = {"repeats": repeats, "seed": seed}
    noise = rng.normal(size=(n, n))
    points = np.linspace(0, 1, n)
    kernel = 1 / (1 + 25 * (points[:, None] - points) ** 2)
    x = rng.normal(size=n)

    def matrix(name, *cases, **options):
        if want(name):
            lines.extend(measure_matrix(name, case, a, build, **{**one, **options}) for case, a, build in cases)

    def other(name, *args, **options):
        if want(name):
            lines.append(measure(name, *args, repeats=repeats, **options))

    frobenius = lambda a, bound: bound * float(np.linalg.norm(x)) / float(abs(a @ x).max())  # an error of the matrix as an error of the product
    entry = lambda a: lambda i, j: a[i, j]
    for case, a in (("smooth kernel", kernel), ("noise", noise)):
        matrix("hierarchical blocks", (case, a, lambda m: r.HMatrix.of(entry(m), points, tolerance=1e-8, max_rank=32)), limit=lambda f, a=a: frobenius(a, f.error_bound))
        matrix("nested blocks", (case, a, lambda m: r.HSS.of(m, tolerance=1e-8)), limit=lambda f, a=a: frobenius(a, f.error_bound))
    halves = np.kron(rng.normal(size=(n // 16, n // 16)), rng.normal(size=(16, 16))) + np.kron(rng.normal(size=(n // 16, n // 16)), rng.normal(size=(16, 16)))
    for case, a in (("two products", halves), ("noise", noise)):
        matrix("operator in two parts", (case, a, lambda m: r.split_operator(m, 4)), limit=lambda f, a=a: frobenius(a, f.error_bound))
    parts = [rng.normal(size=(16, 16)), rng.normal(size=(n // 16, n // 16))]
    add = np.kron(parts[0], np.eye(n // 16)) + np.kron(np.eye(16), parts[1])
    matrix("Kronecker sum", ("two parts", add, lambda m: y.KroneckerSum(parts)))
    words = {"".join(rng.choice(list("IXYZ"), bits)): float(rng.normal()) for _ in range(12)}
    if want("function in place of a matrix"):
        op = y.pauli_operator(words)
        pauli = np.stack([op @ v for v in np.eye(n)], axis=1)
        matrix("function in place of a matrix", ("12 Pauli words", pauli, lambda m: y.pauli_operator(words)))

    # tensors: the use is the contraction with one vector per direction
    shape = (32, 32, 32)
    axes = np.meshgrid(*(np.linspace(0, 1, 32),) * 3, indexing="ij")
    smooth, vectors = np.exp(-axes[0] * axes[1]) / (1 + axes[2] + axes[0]), [rng.normal(size=32) for _ in shape]
    terms = np.einsum("ir,jr,kr->ijk", *(rng.normal(size=(32, 4)) for _ in shape))
    contract = lambda t: np.asarray(np.einsum("ijk,i,j,k->", t, *vectors, optimize=True))
    spread = lambda t, bound: bound * math.prod(float(np.linalg.norm(v)) for v in vectors) / abs(float(contract(t)))
    for name, t, build in (("Tucker form", smooth, lambda: r.tucker_fit(smooth, tolerance=1e-8)), ("sum of products", terms, lambda: r.product_sum(terms, 4)), ("tree of cores", smooth, lambda: r.TreeTensor.of(smooth, tolerance=1e-8))):
        def limit(f, t=t):
            return spread(t, f.error_bound) if hasattr(f, "error_bound") else spread(t, float(np.linalg.norm(f.dense() - t)) * (1 + 1e-9) + 1e-13 * float(np.linalg.norm(t)))
        other(name, "32 x 32 x 32", build, lambda f: np.asarray(f.contract(vectors)), [(t, contract, t.nbytes)], limit=limit)
    wave = lambda i: np.exp(-3 * i[:, 0] / 64) * np.sin(i[:, 1] / 9 + i[:, 2] / 20) + 1.5
    grid = wave(np.stack(np.meshgrid(*(np.arange(64),) * 3, indexing="ij"), axis=-1).reshape(-1, 3)).reshape((64,) * 3)
    other("train from samples", "64 x 64 x 64, sum of all", lambda: r.cross_train(wave, (64,) * 3), lambda f: np.asarray(f.total()), [(grid, lambda t: np.asarray(t.sum()), grid.nbytes)], limit=1e-7)
    fine = 1 << 18
    at = np.arange(fine) / fine
    curve = np.sin(9 * at) * np.exp(-at)
    other("train of binary digits", "2^18 points, sum of all", lambda: r.function_train(lambda v: np.sin(9 * v) * np.exp(-v), 0.0, 1.0, 18), lambda f: np.asarray(f.total()), [(curve, lambda t: np.asarray(t.sum()), curve.nbytes)], limit=1e-7)

    # exact forms
    fourier = circuit_unitary(qft_circuit(bits))
    steps = CircuitIR(bits)
    for q in range(4):
        steps.h(q).t(q).cx(q, q + 4)
    clifford = circuit_unitary(steps)
    matrix("dictionary of values", ("H, T and CNOT gates", clifford, e.ValueBook.of), ("Fourier transform", fourier, e.ValueBook.of), ("noise", noise, e.ValueBook.of), exact=True)
    eighths = rng.integers(-7, 8, (n, n)) / 8
    if want("dyadic numbers"):
        small = rng.integers(-3, 4, (n, 8)) / 4
        a, b = e.DyadicMatrix.of(eighths), e.DyadicMatrix.of(small)
        lines.append(measure("dyadic numbers", "multiples of 1/8, times 8 vectors", lambda: e.DyadicMatrix.of(eighths), lambda f: f.dot(b).dense().real, [(eighths, lambda m: m @ small, eighths.nbytes)], original=eighths, back=lambda f: f.dense().real, repeats=repeats))
    tiles = np.kron(np.eye(n // 64), rng.normal(size=(8, 8, 8, 8)).transpose(0, 2, 1, 3).reshape(64, 64))
    matrix("dictionary of blocks", ("equal blocks", tiles, lambda m: e.BlockBook(8).store(m)), ("noise", noise, lambda m: e.BlockBook(8).store(m)), exact=True)
    if want("grammar"):
        text = rng.choice([0.0, 0.0, 1.5, -2.0], (n // 32, n // 4))
        table = text[rng.integers(0, len(text), n // 4)]
        matrix("grammar", ("rows from a small set", table, e.GrammarMatrix), exact=True)
    if want("matrix for all angles"):
        from .quantum.parameters import Parameter
        a, b = Parameter("a"), Parameter("b")
        c = CircuitIR(5)
        for q in range(5):
            c.h(q).append("Rx", [q], [a]) if q % 2 else c.append("Rz", [q], [b]).h(q)
            c.cx(q, (q + 1) % 5)
        rows = rng.uniform(-3, 3, (200, 2))
        order = [list(e.AngleMatrix.of(c).names).index(k) for k in "ab"]
        sorted_rows = rows[:, np.argsort(order)]
        other("matrix for all angles", "5 qubits, 200 pairs of angles", lambda: e.AngleMatrix.of(c), lambda f: f.at(sorted_rows), [(c, lambda c: np.stack([circuit_unitary(c.bind({a: u, b: v})) for u, v in rows]), 200 * 16 * 32 * 32)])

    # layouts
    banded = sparse.diags([rng.normal(size=n - abs(k)) for k in range(-3, 4)], range(-3, 4)).tocsr()
    matrix("Z curve", ("seven diagonals", banded, y.MortonMatrix), ("noise", noise, y.MortonMatrix), exact=True)
    first, second = np.arange(200_000) * 2, np.unique(rng.integers(0, 400_000, 150_000))
    p, q = y.Bitmap(first), y.Bitmap(second)
    other("compressed bitmap", "common numbers of two sets", lambda: y.Bitmap(first), lambda f: (f & q).array(), [(first.astype(np.uint32), lambda s: np.intersect1d(s, second, assume_unique=True).astype(np.int64), 4 * len(first))], original=first, back=lambda f: f.array())
    keys = np.unique(rng.integers(0, 1 << 62, 100_000)).astype(np.uint64)
    if want("perfect hashing"):
        table = {k: i for i, k in enumerate(keys.tolist())}
        import sys
        index = y.PerfectIndex(keys)
        sorted_way = keys, lambda s: np.sort(np.searchsorted(s, keys)), keys.nbytes
        lines.append(measure("perfect hashing", "100000 keys", lambda: y.PerfectIndex(keys), lambda f: np.sort(f.find(keys)), [sorted_way, (table, lambda d: np.sort(np.fromiter((d[k] for k in keys.tolist()), np.int64)), sys.getsizeof(table))], repeats=repeats))
        assert index.n == len(keys)
    if want("versions with shared tiles"):
        places = rng.integers(0, n, (50, 2)).tolist()

        def versions():
            out = [y.VersionedMatrix.of(noise)]
            for i, j in places:
                out.append(out[-1].set(i, j, 1.0))
            return out
        copies = [noise]
        for i, j in places:
            copies.append(copies[-1].copy())
            copies[-1][i, j] = 1.0
        lines.append(measure("versions with shared tiles", "51 versions, product with the last", versions, lambda f: f[-1] @ x, [(copies, lambda c: c[-1] @ x, 51 * noise.nbytes)], size=y.total_bytes, original=copies[-1], back=lambda f: f[-1].dense(), repeats=repeats))
        del copies
    zeros = rng.integers(0, 2, (n, n), np.uint8)
    other("bits in words", "product modulo 2", lambda: y.BitMatrix(zeros), lambda f: (f @ f).dense().astype(np.int64), [(zeros.astype(np.float32), lambda m: (m @ m).astype(np.int64) % 2, zeros.nbytes)], original=zeros, back=lambda f: f.dense())
    if want("families of sets"):
        words_of_two = [(i, j) for i in range(60) for j in range(i)]
        plain = set(words_of_two)
        ask = [tuple(s) for s in rng.integers(0, 60, (500, 2)).tolist()]

        def family():
            s = y.SetFamily()
            s.root = s.of(words_of_two)
            return s
        lines.append(measure("families of sets", "all pairs of 60 elements", family, lambda s: np.array([s.contains(s.root, a) and a[0] != a[1] for a in ask]), [(plain, lambda t: np.array([(max(a), min(a)) in t for a in ask]), 2 * len(plain))], size=lambda s: s.bytes(s.root), repeats=repeats))
    pieces = sparse.block_diag([rng.normal(size=(k, k)) for k in [16] * (n // 16)]).toarray()
    mixed = rng.permutation(n)
    pieces = pieces[mixed][:, mixed]
    pieces = pieces + pieces.T
    if want("independent blocks"):
        eig = lambda m: np.linalg.eigvalsh(m)
        lines.append(measure("independent blocks", "eigenvalues, blocks of 16", lambda: y.independent_blocks(pieces), lambda f: f.eigenvalues(), [(pieces, eig, pieces.nbytes), (sparse.csr_matrix(pieces), lambda m: eig(m.toarray()), _csr_bytes(sparse.csr_matrix(pieces)))], original=pieces, back=lambda f: f.dense(), limit=1e-10, repeats=max(1, repeats // 2)))
    if want("sectors of a symmetry"):
        ring = {}
        for q in range(bits):
            for letter in "XYZ":
                w = ["I"] * bits
                w[q] = w[(q + 1) % bits] = letter
                ring["".join(w)] = 1.0
        op, states = y.pauli_operator(ring), np.arange(n)
        spins = np.stack([op @ v for v in np.eye(n)], axis=1).real
        ones = np.array([int(b).bit_count() for b in states])
        shift = (states << 1 | states >> (bits - 1)) & (n - 1)
        lines.append(measure("sectors of a symmetry", "eigenvalues of a ring of spins", lambda: y.sectors(spins, ones, shift=shift), lambda f: f.eigenvalues(), [(spins, lambda m: np.linalg.eigvalsh(m), spins.nbytes), (sparse.csr_matrix(spins), lambda m: np.linalg.eigvalsh(m.toarray()), _csr_bytes(sparse.csr_matrix(spins)))], limit=1e-10, repeats=max(1, repeats // 2)))
    matrix("mixed precision", ("noise", noise, lambda m: y.MixedMatrix(m, tolerance=1e-3)), limit=lambda f: frobenius(noise, f.error_bound))
    if only is not None and set(only) - {line.form for line in lines}:
        raise ValidationError(f"unknown forms: {', '.join(sorted(set(only) - {line.form for line in lines}))}")
    return lines


__all__ = ["FormLine", "measure", "measure_matrix", "crossover", "Chain", "split_growth", "study"]
