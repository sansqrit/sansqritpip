"""Where numbers are kept: sets of positions, indices, versions, bits, blocks of a symmetry and precision.

    a = Bitmap(rows) & Bitmap(other)                 # sets of 32-bit numbers, file format of Roaring
    m2 = VersionedMatrix.of(m).set(3, 4, 1.0)        # both versions stay, only changed tiles are new
    sectors(hamiltonian, charges).eigenvalues()      # each block of a symmetry by itself

All forms are exact except :class:`MixedMatrix`, whose error has a proven limit.
"""
from __future__ import annotations

import math
import struct
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse

from .errors import ResourceLimitExceeded, ValidationError
from .quantum.circuit_ir import CircuitIR


# ------------------------------------------------------------------ sets of numbers
def _popcount(words: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(words).astype(np.int64)
    return np.unpackbits(words.view(np.uint8)).reshape(*words.shape, 64).sum(axis=-1).astype(np.int64)


class Bitmap:
    """A set of whole numbers from 0 to 2^32 - 1. Every block of 65536 numbers is a sorted list, a bit field or a list of runs, whichever is smallest (Roaring)."""

    def __init__(self, numbers: Any = ()):
        v = np.unique(np.asarray(list(numbers) if not isinstance(numbers, np.ndarray) else numbers).astype(np.int64))
        if len(v) and (v[0] < 0 or v[-1] >= 1 << 32):
            raise ValidationError("numbers from 0 to 2^32 - 1")
        high = v >> 16
        cuts = np.flatnonzero(np.diff(high)) + 1
        self._parts: dict[int, tuple[str, np.ndarray]] = {int(p[0] >> 16): self._best((p & 0xFFFF).astype(np.uint16)) for p in np.split(v, cuts)} if len(v) else {}

    @staticmethod
    def _best(low: np.ndarray) -> tuple[str, np.ndarray]:
        n = len(low)
        breaks = np.flatnonzero(np.diff(low.astype(np.int64)) != 1)
        runs = len(breaks) + 1
        plain = 2 * n if n <= 4096 else 8192
        if 2 + 4 * runs < plain:
            start = np.concatenate([[0], breaks + 1])
            end = np.concatenate([breaks, [n - 1]])
            return "runs", np.stack([low[start], low[end] - low[start]], axis=1).astype(np.uint16)
        return ("list", low) if n <= 4096 else ("bits", Bitmap._bits("list", low))

    @staticmethod
    def _bits(kind: str, data: np.ndarray) -> np.ndarray:
        if kind == "bits":
            return data
        flags = np.zeros(65536, np.uint8)
        if kind == "list":
            flags[data] = 1
        else:
            step = np.zeros(65537, np.int32)
            step[data[:, 0]] += 1
            step[data[:, 0].astype(int) + data[:, 1] + 1] -= 1
            flags = np.cumsum(step[:-1]).astype(np.uint8)
        return np.packbits(flags, bitorder="little").view(np.uint64)

    @staticmethod
    def _list(kind: str, data: np.ndarray) -> np.ndarray:
        if kind == "list":
            return data
        return np.flatnonzero(np.unpackbits(Bitmap._bits(kind, data).view(np.uint8), bitorder="little")).astype(np.uint16)

    def __len__(self) -> int:
        return sum(len(d) if k == "list" else int(d[:, 1].astype(np.int64).sum()) + len(d) if k == "runs" else int(_popcount(d).sum()) for k, d in self._parts.values())

    def array(self) -> np.ndarray:
        """All numbers in order."""
        return np.concatenate([(h << 16) + self._list(*p).astype(np.int64) for h, p in sorted(self._parts.items())]) if self._parts else np.zeros(0, np.int64)

    def contains(self, numbers: Any) -> np.ndarray:
        v = np.asarray(numbers, np.int64)
        out = np.zeros(v.shape, bool)
        for h in np.unique(v >> 16):
            if int(h) in self._parts:
                kind, d = self._parts[int(h)]
                at = (v >> 16) == h
                low = v[at] & 0xFFFF
                if kind == "bits":
                    out[at] = (d[low >> 6] >> (low & 63).astype(np.uint64)) & np.uint64(1)
                elif kind == "list":
                    k = np.minimum(np.searchsorted(d, low), len(d) - 1)
                    out[at] = d[k] == low
                else:
                    k = np.maximum(np.searchsorted(d[:, 0], low, side="right") - 1, 0)
                    out[at] = (d[k, 0] <= low) & (low <= d[k, 0].astype(np.int64) + d[k, 1])
        return out

    def _with(self, other: "Bitmap", lists: Callable, bits: Callable, keys: Iterable[int]) -> "Bitmap":
        out = Bitmap()
        for h in keys:
            a, b = self._parts.get(h, ("list", np.zeros(0, np.uint16))), other._parts.get(h, ("list", np.zeros(0, np.uint16)))
            if a[0] == b[0] == "list":
                low = lists(a[1], b[1])
            else:
                low = self._list("bits", bits(self._bits(*a), self._bits(*b)))
            if len(low):
                out._parts[h] = self._best(low.astype(np.uint16))
        return out

    def __and__(self, other: "Bitmap") -> "Bitmap":
        return self._with(other, lambda a, b: np.intersect1d(a, b, assume_unique=True), np.bitwise_and, self._parts.keys() & other._parts.keys())

    def __or__(self, other: "Bitmap") -> "Bitmap":
        return self._with(other, np.union1d, np.bitwise_or, self._parts.keys() | other._parts.keys())

    def __xor__(self, other: "Bitmap") -> "Bitmap":
        return self._with(other, lambda a, b: np.setxor1d(a, b, assume_unique=True), np.bitwise_xor, self._parts.keys() | other._parts.keys())

    def __sub__(self, other: "Bitmap") -> "Bitmap":
        return self._with(other, lambda a, b: np.setdiff1d(a, b, assume_unique=True), lambda a, b: a & ~b, self._parts.keys())

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Bitmap) and self.to_bytes() == other.to_bytes()

    __hash__ = None  # type: ignore[assignment]

    def to_bytes(self) -> bytes:
        """The portable format of the Roaring libraries (32 bit)."""
        parts = sorted(self._parts.items())
        n, any_runs = len(parts), any(k == "runs" for _, (k, _) in parts)
        flags = np.packbits([k == "runs" for _, (k, _) in parts], bitorder="little").tobytes() if n else b""
        head = struct.pack("<I", 12347 | (n - 1) << 16) + flags if any_runs else struct.pack("<II", 12346, n)
        one = Bitmap()
        for h, p in parts:
            one._parts = {0: p}
            head += struct.pack("<HH", h, len(one) - 1)
        body = [(struct.pack("<H", len(d)) if k == "runs" else b"") + d.astype(d.dtype.newbyteorder("<")).tobytes() for _, (k, d) in parts]
        if not any_runs or n >= 4:
            at = len(head) + 4 * n
            for b in body:
                head += struct.pack("<I", at)
                at += len(b)
        return head + b"".join(body)

    @classmethod
    def from_bytes(cls, data: bytes) -> "Bitmap":
        try:
            cookie, = struct.unpack_from("<I", data)
            runs, at = np.zeros(0, np.uint8), 4
            if cookie & 0xFFFF == 12347:
                n = (cookie >> 16) + 1
                runs = np.unpackbits(np.frombuffer(data, np.uint8, (n + 7) // 8, 4), bitorder="little")
                at += (n + 7) // 8
            elif cookie == 12346:
                n, = struct.unpack_from("<I", data, 4)
                at = 8
            else:
                raise ValueError("unknown start")
            if n > 65536:
                raise ValueError("too many blocks")
            head = [struct.unpack_from("<HH", data, at + 4 * k) for k in range(n)]
            at += 4 * n + (4 * n if not len(runs) or n >= 4 else 0)
            out, last = cls(), -1
            for k, (h, c) in enumerate(head):
                if len(runs) and runs[k]:
                    m, = struct.unpack_from("<H", data, at)
                    p, at = ("runs", np.frombuffer(data, "<u2", 2 * m, at + 2).reshape(-1, 2).astype(np.uint16)), at + 2 + 4 * m
                elif c + 1 <= 4096:
                    p, at = ("list", np.frombuffer(data, "<u2", c + 1, at).astype(np.uint16)), at + 2 * c + 2
                else:
                    p, at = ("bits", np.frombuffer(data, "<u8", 1024, at).astype(np.uint64)), at + 8192
                low = cls._list(*p) if p[0] != "runs" else p[1][:, 0]
                if h <= last or (np.diff(low.astype(np.int64)) <= 0).any():
                    raise ValueError("not in order")
                out._parts[h], last = cls._best(cls._list(*p)), h
                one = cls()
                one._parts = {0: p}
                if len(one) != c + 1:
                    raise ValueError("wrong count")
            if at != len(data):
                raise ValueError("wrong length")
        except (struct.error, ValueError, IndexError) as exc:
            raise ValidationError(f"this is not a Roaring bitmap: {exc}") from None
        return out

    @property
    def bytes(self) -> int:
        return len(self.to_bytes())


# ------------------------------------------------------------------ perfect hashing
def _mix(x: np.ndarray, seed: int) -> np.ndarray:
    """A well-known mixer of 64-bit numbers (splitmix)."""
    with np.errstate(over="ignore"):
        x = x + np.uint64((seed * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


class PerfectIndex:
    """Gives n different 64-bit keys the numbers 0 to n - 1 without storing the keys, with about 3 to 4 bits per key.

    A key that is not in the set gets some number too, or -1. With ``check_bits`` (8, 16 or 32) a short mark is kept per key, and a strange key passes only with a chance of 2^-check_bits."""

    def __init__(self, keys: Any, *, check_bits: int = 0, space: float = 1.5):
        k = np.asarray(keys, np.uint64)
        if k.ndim != 1 or check_bits not in (0, 8, 16, 32) or not 1 <= space <= 10:
            raise ValidationError("a row of keys, a mark of 0, 8, 16 or 32 bits and a space factor from 1 to 10 are needed")
        if len(np.unique(k)) != len(k):
            raise ValidationError("the keys must be different")
        self.n, self._levels, rest = len(k), [], k
        while len(rest) and len(self._levels) < 60:
            size = max(64, math.ceil(space * len(rest) / 64) * 64)
            at = (_mix(rest, len(self._levels) + 1) % np.uint64(size)).astype(np.int64)
            alone = np.bincount(at, minlength=size) == 1
            self._levels.append(np.packbits(alone, bitorder="little").view(np.uint64))
            rest = rest[~alone[at]]
        self._last = np.sort(rest)
        self._sizes = np.cumsum([0] + [64 * len(w) for w in self._levels])
        words = np.concatenate(self._levels) if self._levels else np.zeros(0, np.uint64)
        self._words = words
        self._rank = np.concatenate([[0], np.cumsum(np.add.reduceat(_popcount(words), np.arange(0, len(words), 8)))]).astype(np.uint32) if len(words) else np.zeros(1, np.uint32)
        self._marks = None
        if check_bits:
            marks = np.zeros(self.n, {8: np.uint8, 16: np.uint16, 32: np.uint32}[check_bits])
            marks[self._find(k)] = self._mark(k, marks.dtype)
            self._marks = marks

    @staticmethod
    def _mark(k: np.ndarray, kind: Any) -> np.ndarray:
        return (_mix(k, 1000) >> np.uint64(64 - 8 * np.dtype(kind).itemsize)).astype(kind)

    def _find(self, k: np.ndarray) -> np.ndarray:
        out, left = np.full(len(k), -1, np.int64), np.arange(len(k))
        for level, w in enumerate(self._levels):
            at = (_mix(k[left], level + 1) % np.uint64(64 * len(w))).astype(np.int64)
            hit = (w[at >> 6] >> (at & 63).astype(np.uint64) & np.uint64(1)).astype(bool)
            place = at[hit] + self._sizes[level]
            word, block = place >> 6, place >> 9
            count = self._rank[block].astype(np.int64)
            row = np.arange(8) + 8 * block[:, None]
            full = np.where(row < word[:, None], _popcount(self._words[np.minimum(row, len(self._words) - 1)]), 0).sum(axis=1) if len(place) else count
            below = _popcount(self._words[word] & ((np.uint64(1) << (place & 63).astype(np.uint64)) - np.uint64(1)))
            out[left[hit]] = count + full + below
            left = left[~hit]
            if not len(left):
                break
        if len(self._last) and len(left):
            j = np.minimum(np.searchsorted(self._last, k[left]), len(self._last) - 1)
            good = self._last[j] == k[left]
            out[left[good]] = self.n - len(self._last) + j[good]
        return out

    def find(self, keys: Any) -> np.ndarray:
        k = np.atleast_1d(np.asarray(keys, np.uint64))
        out = self._find(k)
        if self._marks is not None:
            ok = out >= 0
            ok[ok] = self._marks[out[ok]] == self._mark(k[ok], self._marks.dtype)
            out[~ok] = -1
        return out

    @property
    def bytes(self) -> int:
        return self._words.nbytes + self._rank.nbytes + self._last.nbytes + self._sizes.nbytes + (0 if self._marks is None else self._marks.nbytes)


# ------------------------------------------------------------------ versions
@dataclass(frozen=True)
class VersionedMatrix:
    """A matrix that is never changed: ``set`` gives a new one that shares all tiles it did not touch (a tree with four branches)."""

    shape: tuple[int, int]
    tile: int
    depth: int
    root: Any  # None for zeros, an array at the lowest level, otherwise a tuple of four
    kind: str = "complex128"

    @classmethod
    def of(cls, matrix: Any, *, tile: int = 16) -> "VersionedMatrix":
        a = np.asarray(matrix)
        a = a.astype(complex if np.iscomplexobj(a) else float)
        if a.ndim != 2 or not a.size or tile < 1:
            raise ValidationError("a matrix and tiles of at least 1 are needed")
        depth = max(0, math.ceil(math.log2(max(1, math.ceil(max(a.shape) / tile)))))

        def build(i, j, d):
            size = tile << d
            part = a[i:i + size, j:j + size]
            if not part.size or not part.any():
                return None
            if d == 0:
                t = np.zeros((tile, tile), a.dtype)
                t[:part.shape[0], :part.shape[1]] = part
                t.setflags(write=False)
                return t
            h = size // 2
            return tuple(build(i + x, j + y, d - 1) for x in (0, h) for y in (0, h))
        return cls(a.shape, tile, depth, build(0, 0, depth), a.dtype.name)

    def _inside(self, i: int, j: int) -> None:
        if not (0 <= i < self.shape[0] and 0 <= j < self.shape[1]):
            raise ValidationError(f"({i}, {j}) is outside of the matrix")

    def at(self, i: int, j: int) -> Any:
        self._inside(i, j)
        node = self.root
        for d in range(self.depth, 0, -1):
            if node is None:
                break
            h = self.tile << (d - 1)
            node, i, j = node[2 * (i >= h) + (j >= h)], i % h, j % h
        return np.dtype(self.kind).type(0) if node is None else node[i, j]

    def set(self, i: int, j: int, value: Any) -> "VersionedMatrix":
        self._inside(i, j)
        if not np.isfinite(value) or (np.imag(value) and self.kind == "float64"):
            raise ValidationError("a finite number of the kind of the matrix is needed")

        def change(node, i, j, d):
            if d == 0:
                t = np.zeros((self.tile, self.tile), self.kind) if node is None else node.copy()
                t[i, j] = value
                if not t.any():
                    return None
                t.setflags(write=False)
                return t
            h, k = self.tile << (d - 1), 2 * (i >= self.tile << (d - 1)) + (j >= self.tile << (d - 1))
            four = list(node or (None,) * 4)
            four[k] = change(four[k], i % h, j % h, d - 1)
            return tuple(four) if any(x is not None for x in four) else None
        return VersionedMatrix(self.shape, self.tile, self.depth, change(self.root, i, j, self.depth), self.kind)

    def _tiles(self) -> Iterable[tuple[int, int, np.ndarray]]:
        stack = [(self.root, 0, 0, self.depth)]
        while stack:
            node, i, j, d = stack.pop()
            if node is None:
                continue
            if d == 0:
                yield i, j, node
                continue
            h = self.tile << (d - 1)
            stack += [(c, i + h * (k >> 1), j + h * (k & 1), d - 1) for k, c in enumerate(node)]

    def dense(self) -> np.ndarray:
        n = self.tile << self.depth
        out = np.zeros((n, n), self.kind)
        for i, j, t in self._tiles():
            out[i:i + self.tile, j:j + self.tile] = t
        return out[:self.shape[0], :self.shape[1]]

    def __matmul__(self, x: Any) -> np.ndarray:
        x = np.asarray(x)
        if x.shape != (self.shape[1],):
            raise ValidationError("the vector has the wrong length")
        n = self.tile << self.depth
        long, out = np.zeros(n, x.dtype), np.zeros(n, np.result_type(x, np.dtype(self.kind)))
        long[:len(x)] = x
        for i, j, t in self._tiles():
            out[i:i + self.tile] += t @ long[j:j + self.tile]
        return out[:self.shape[0]]

    def changed(self, other: "VersionedMatrix") -> list[tuple[int, int]]:
        """Upper left corners of the tiles that differ. Shared branches are skipped without a look inside."""
        if (self.shape, self.tile, self.kind) != (other.shape, other.tile, other.kind):
            raise ValidationError("these are not versions of one matrix")
        out, stack = [], [(self.root, other.root, 0, 0, self.depth)]
        while stack:
            a, b, i, j, d = stack.pop()
            if a is b:
                continue
            if d == 0:
                if a is None or b is None or not np.array_equal(a, b):
                    out.append((i, j))
                continue
            h = self.tile << (d - 1)
            stack += [(p, q, i + h * (k >> 1), j + h * (k & 1), d - 1) for k, (p, q) in enumerate(zip(a or (None,) * 4, b or (None,) * 4))]
        return sorted(out)

    @property
    def bytes(self) -> int:
        return total_bytes([self])


def total_bytes(versions: Iterable[VersionedMatrix]) -> int:
    """Memory of several versions together; shared tiles count once. Branches count as four addresses."""
    seen: set[int] = set()
    total, stack = 0, [v.root for v in versions]
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, np.ndarray):
            total += node.nbytes
        else:
            total += 32
            stack += node
    return total


# ------------------------------------------------------------------ order along a Z curve
def _spread(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    for shift, mask in ((16, 0x0000FFFF0000FFFF), (8, 0x00FF00FF00FF00FF), (4, 0x0F0F0F0F0F0F0F0F), (2, 0x3333333333333333), (1, 0x5555555555555555)):
        x = (x | x << np.uint64(shift)) & np.uint64(mask)
    return x


def _gather(x: np.ndarray) -> np.ndarray:
    x = x & np.uint64(0x5555555555555555)
    for shift, mask in ((1, 0x3333333333333333), (2, 0x0F0F0F0F0F0F0F0F), (4, 0x00FF00FF00FF00FF), (8, 0x0000FFFF0000FFFF), (16, 0x00000000FFFFFFFF)):
        x = (x | x >> np.uint64(shift)) & np.uint64(mask)
    return x.astype(np.int64)


class MortonMatrix:
    """Entries in the order of a Z curve, positions as differences with 1 to 10 bytes. Every aligned square is one connected piece of the list."""

    STEP = 256

    def __init__(self, matrix: Any):
        m = sparse.coo_matrix(matrix)
        m.sum_duplicates()
        if max(m.shape) > 1 << 32 or not np.isfinite(m.data).all():
            raise ValidationError("finite entries and at most 2^32 rows and columns are needed")
        code = _spread(m.row) << np.uint64(1) | _spread(m.col)
        order = np.argsort(code)
        code, self.values, self.shape = code[order], m.data[order], m.shape
        self.starts = code[::self.STEP].copy()  # a full position now and then
        gap = np.diff(code, prepend=code[:1])
        gap[::self.STEP] = 0
        size = np.ones(len(gap), np.int64)
        for k in range(1, 10):
            size += gap >= np.uint64(1) << np.uint64(7 * k)
        at = np.cumsum(size) - size
        data = np.zeros(int(size.sum()), np.uint8)
        for k in range(int(size.max(initial=0))):
            here = size > k
            data[at[here] + k] = (gap[here] >> np.uint64(7 * k) & np.uint64(127)).astype(np.uint8) | ((size[here] > k + 1) << 7)
        self.data, self.places = data, at[::self.STEP].copy()

    @property
    def bytes(self) -> int:
        return self.data.nbytes + self.values.nbytes + self.starts.nbytes + self.places.nbytes

    def _codes(self, first: int, last: int) -> np.ndarray:
        """Positions of the pieces ``first`` to ``last`` (not included)."""
        a, b = self.places[first], self.places[last] if last < len(self.places) else len(self.data)
        d = self.data[a:b]
        end = d < 128
        number = np.concatenate([[0], np.cumsum(end)[:-1]]) if len(d) else np.zeros(0, int)
        begin = np.concatenate([[0], np.flatnonzero(end)[:-1] + 1]) if len(d) else np.zeros(0, int)
        shift = 7 * (np.arange(len(d)) - begin[number])
        gap = np.zeros(int(end.sum()), np.uint64)
        np.add.at(gap, number, (d & 127).astype(np.uint64) << shift.astype(np.uint64))
        total = np.cumsum(gap)
        piece = np.arange(len(gap)) // self.STEP
        return total - total[piece * self.STEP] + self.starts[first + piece]

    def entries(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = self._codes(0, len(self.places)) if len(self.values) else np.zeros(0, np.uint64)
        return _gather(c >> np.uint64(1)), _gather(c), self.values

    def dense(self) -> np.ndarray:
        r, c, v = self.entries()
        out = np.zeros(self.shape, v.dtype)
        out[r, c] = v
        return out

    def __matmul__(self, x: Any) -> np.ndarray:
        x = np.asarray(x)
        r, c, v = self.entries()
        out = np.zeros(self.shape[0], np.result_type(v, x))
        np.add.at(out, r, v * x[c])
        return out

    def square(self, row: int, column: int, size: int) -> tuple[np.ndarray, int]:
        """The aligned square of ``size`` (a power of two) with this corner, and how many entries were decoded for it."""
        if size < 1 or size & (size - 1) or row % size or column % size or row < 0 or column < 0:
            raise ValidationError("the size is a power of two and the corner a multiple of it")
        low = int(_spread(np.array([row]))[0]) << 1 | int(_spread(np.array([column]))[0])
        first = max(0, int(np.searchsorted(self.starts, np.uint64(low), side="right")) - 1)
        last = int(np.searchsorted(self.starts, np.uint64(low + size * size - 1), side="right"))
        out = np.zeros((size, size), self.values.dtype)
        if not len(self.values) or last <= first:
            return out, 0
        c = self._codes(first, last)
        at = (c >= np.uint64(low)) & (c <= np.uint64(low + size * size - 1))
        v = self.values[first * self.STEP:first * self.STEP + len(c)][at]
        out[_gather(c[at] >> np.uint64(1)) - row, _gather(c[at]) - column] = v
        return out, len(c)


# ------------------------------------------------------------------ bits
class BitMatrix:
    """A matrix of 0 and 1 with arithmetic modulo 2, 64 entries per machine word."""

    def __init__(self, matrix: Any):
        a = np.asarray(matrix)
        if a.ndim != 2 or not np.isin(a, (0, 1)).all():
            raise ValidationError("a matrix of 0 and 1 is needed")
        self.shape = a.shape
        wide = np.zeros((a.shape[0], (a.shape[1] + 63) // 64 * 64), np.uint8)
        wide[:, :a.shape[1]] = a
        self.words = np.packbits(wide, axis=1, bitorder="little").view(np.uint64).reshape(a.shape[0], -1).copy()

    @classmethod
    def _of(cls, words: np.ndarray, shape: tuple[int, int]) -> "BitMatrix":
        out = cls.__new__(cls)
        out.words, out.shape = words, shape
        return out

    @property
    def bytes(self) -> int:
        return self.words.nbytes

    def dense(self) -> np.ndarray:
        return np.unpackbits(self.words.view(np.uint8), axis=1, bitorder="little")[:, :self.shape[1]]

    @property
    def T(self) -> "BitMatrix":
        return BitMatrix(self.dense().T)

    def __xor__(self, other: "BitMatrix") -> "BitMatrix":
        if self.shape != other.shape:
            raise ValidationError("the sizes do not fit")
        return BitMatrix._of(self.words ^ other.words, self.shape)

    def __matmul__(self, other: "BitMatrix") -> "BitMatrix":
        """Eight rows at a time: all their 256 sums are looked up in a table (method of four Russians)."""
        if self.shape[1] != other.shape[0]:
            raise ValidationError("the sizes do not fit")
        out = np.zeros((self.shape[0], other.words.shape[1]), np.uint64)
        pick = self.words.view(np.uint8).reshape(self.shape[0], -1)
        for k in range((self.shape[1] + 7) // 8):
            rows = other.words[8 * k:8 * k + 8]
            table = np.zeros((1, rows.shape[1]), np.uint64)
            for r in rows:
                table = np.concatenate([table, table ^ r])
            out ^= table[pick[:, k]]
        return BitMatrix._of(out, (self.shape[0], other.shape[1]))

    def reduced(self) -> tuple["BitMatrix", list[int]]:
        """Reduced row form and the columns of its leading ones."""
        w, row, lead = self.words.copy(), 0, []
        for c in range(self.shape[1]):
            col = w[:, c >> 6] >> np.uint64(c & 63) & np.uint64(1)
            below = np.flatnonzero(col[row:])
            if not len(below):
                continue
            p = row + int(below[0])
            if p != row:
                w[[row, p]] = w[[p, row]]
                col[[row, p]] = col[[p, row]]
            col[row] = 0
            w[col.astype(bool)] ^= w[row]
            lead.append(c)
            row += 1
            if row == self.shape[0]:
                break
        return BitMatrix._of(w, self.shape), lead

    @property
    def rank(self) -> int:
        return len(self.reduced()[1])

    def solve(self, b: Any) -> np.ndarray | None:
        """One x with (matrix) x = b, or ``None`` if there is none."""
        r, lead = BitMatrix(np.hstack([self.dense(), np.asarray(b, np.uint8).reshape(-1, 1)])).reduced()
        n = self.shape[1]
        if n in lead:
            return None
        x = np.zeros(n, np.uint8)
        x[lead] = r.dense()[:len(lead), n]
        return x


def bit_run(circuit: CircuitIR, inputs: Any) -> np.ndarray:
    """A circuit of X, CNOT, SWAP, CCX, CSWAP and MCX on many inputs at once: rows are inputs, column q is qubit q. 64 inputs share a machine word."""
    a = np.asarray(inputs)
    if a.ndim != 2 or a.shape[1] != circuit.n_qubits or not np.isin(a, (0, 1)).all():
        raise ValidationError("rows of 0 and 1, one column per qubit, are needed")
    w = BitMatrix(a.T).words
    for x in circuit:
        q = x.qubits
        if x.name == "X":
            w[q[0]] = ~w[q[0]]
        elif x.name in ("CNOT", "Toffoli", "CCX", "MCX"):
            w[q[-1]] ^= np.bitwise_and.reduce(w[list(q[:-1])], axis=0)
        elif x.name == "SWAP":
            w[[q[0], q[1]]] = w[[q[1], q[0]]]
        elif x.name in ("Fredkin", "CSWAP"):
            t = w[q[0]] & (w[q[1]] ^ w[q[2]])
            w[q[1]] ^= t
            w[q[2]] ^= t
        elif x.name not in ("barrier", "I"):
            raise ValidationError(f"{x.name} does not map 0 and 1 to 0 and 1")
    return BitMatrix._of(w, (circuit.n_qubits, len(a))).dense().T


# ------------------------------------------------------------------ families of sets
class SetFamily:
    """Families of sets as zero-suppressed decision diagrams: elements that a set does not contain cost nothing.

    Elements are whole numbers from 0; a basis state is the set of its ones. All families of one :class:`SetFamily` share their nodes."""

    EMPTY, UNIT = 0, 1  # no set at all; only the empty set

    def __init__(self, *, max_nodes: int = 1_000_000):
        self.nodes: list[tuple[int, int, int]] = [(1 << 62, 0, 0), (1 << 62, 1, 1)]  # element, without it, with it
        self._table: dict[tuple[int, int, int], int] = {}
        self._memo: dict[tuple[str, int, int], int] = {}
        self.max_nodes = max_nodes

    def _node(self, v: int, low: int, high: int) -> int:
        if high == 0:
            return low
        key = (v, low, high)
        if key not in self._table:
            if len(self.nodes) >= self.max_nodes:
                raise ResourceLimitExceeded(f"more than {self.max_nodes} nodes")
            self._table[key] = len(self.nodes)
            self.nodes.append(key)
        return self._table[key]

    def of(self, sets: Iterable[Iterable[int]]) -> int:
        """The family of these sets, as a number."""
        rows = sorted({tuple(sorted(set(int(x) for x in s))) for s in sets})
        if any(r and r[0] < 0 for r in rows):
            raise ValidationError("elements are whole numbers from 0")

        def build(rows, k):
            if not rows:
                return 0
            here = rows[0] if len(rows[0]) > k else None
            if here is None and len(rows) == 1:
                return 1
            v = min(r[k] for r in rows if len(r) > k)
            return self._node(v, build([r for r in rows if len(r) <= k or r[k] != v], k), build([r for r in rows if len(r) > k and r[k] == v], k + 1))
        import sys
        old = sys.getrecursionlimit()
        sys.setrecursionlimit(max(old, 4 * len({x for r in rows for x in r}) + 1000))
        try:
            return build(rows, 0)
        finally:
            sys.setrecursionlimit(old)

    def _apply(self, op: str, a: int, b: int) -> int:
        if op == "or" and (a == 0 or b == 0 or a == b):
            return a or b
        if op == "and" and (a == 0 or b == 0 or a == b):
            return a if a == b else 0
        if op == "minus" and (a == 0 or b == 0 or a == b):
            return 0 if a == b else a
        if op != "minus" and a > b:
            a, b = b, a
        key = (op, a, b)
        if key not in self._memo:
            (v, l, h), (w, m, k) = self.nodes[a], self.nodes[b]
            if v < w:
                out = self._node(v, self._apply(op, l, b), h if op != "and" else 0)
            elif w < v:
                out = self._node(w, self._apply(op, a, m), k) if op == "or" else self._apply(op, a, m)
            else:
                out = self._node(v, self._apply(op, l, m), self._apply(op, h, k))
            self._memo[key] = out
        return self._memo[key]

    def union(self, a: int, b: int) -> int:
        return self._apply("or", a, b)

    def intersection(self, a: int, b: int) -> int:
        return self._apply("and", a, b)

    def difference(self, a: int, b: int) -> int:
        return self._apply("minus", a, b)

    def _reach(self, a: int) -> list[int]:
        seen, stack = {a}, [a]
        while stack:
            for c in self.nodes[stack.pop()][1:]:
                if c not in seen:
                    seen.add(c)
                    stack.append(c)
        return sorted(seen)  # children come first

    def count(self, a: int) -> int:
        """How many sets the family has, without listing them."""
        n: dict[int, int] = {}
        for k in self._reach(a):
            n[k] = k if k < 2 else n[self.nodes[k][1]] + n[self.nodes[k][2]]
        return n[a]

    def sets(self, a: int, *, limit: int = 1_000_000) -> list[tuple[int, ...]]:
        if self.count(a) > limit:
            raise ResourceLimitExceeded(f"more than {limit} sets")
        out, stack = [], [(a, ())]
        while stack:
            k, s = stack.pop()
            if k == 1:
                out.append(s)
            elif k:
                v, low, high = self.nodes[k]
                stack += [(low, s), (high, (*s, v))]
        return sorted(out)

    def contains(self, a: int, wanted: Iterable[int]) -> bool:
        left = sorted(set(wanted), reverse=True)
        while a > 1:
            v, low, high = self.nodes[a]
            if left and left[-1] < v:
                return False
            if left and left[-1] == v:
                left.pop()
                a = high
            else:
                a = low
        return a == 1 and not left

    def size(self, a: int) -> int:
        """Nodes of this family, without the two ends."""
        return len(self._reach(a)) - len({0, 1} & set(self._reach(a)))

    def bytes(self, a: int) -> int:
        """12 bytes per node: element and two addresses."""
        return 12 * self.size(a)


# ------------------------------------------------------------------ blocks and symmetries
@dataclass
class Blocks:
    """A matrix as independent blocks. ``bases[k]`` has the columns that carry block k; for plain blocks these are unit vectors."""

    n: int
    blocks: list[np.ndarray]
    bases: list[Any]
    labels: list[Any] = field(default_factory=list)

    @property
    def bytes(self) -> int:
        return sum(b.nbytes for b in self.blocks) + sum(b.nbytes if isinstance(b, np.ndarray) else b.data.nbytes + b.indices.nbytes + b.indptr.nbytes for b in self.bases)

    def _map(self, function: Callable[[np.ndarray], np.ndarray]) -> "Blocks":
        return Blocks(self.n, [function(b) for b in self.blocks], self.bases, self.labels)

    def __matmul__(self, x: Any) -> np.ndarray:
        x = np.asarray(x)
        out = np.zeros(x.shape, np.result_type(x, *self.blocks, *(b.dtype for b in self.bases if not isinstance(b, np.ndarray))))
        for b, v in zip(self.blocks, self.bases):
            if isinstance(v, np.ndarray):
                out[v] += b @ x[v]
            else:
                out += v @ (b @ (v.conj().T @ x))
        return out

    def dense(self) -> np.ndarray:
        return self @ np.eye(self.n)

    def eigenvalues(self) -> np.ndarray:
        """Of a Hermitian matrix, in order."""
        if any(not np.allclose(b, b.conj().T, atol=1e-10) for b in self.blocks):
            raise ValidationError("the matrix is not Hermitian")
        return np.sort(np.concatenate([np.linalg.eigvalsh(b) for b in self.blocks]))

    def exp(self, factor: complex = 1) -> "Blocks":
        """exp(factor * matrix)."""
        from scipy.linalg import expm
        return self._map(lambda b: expm(factor * b))

    def inverse(self) -> "Blocks":
        try:
            return self._map(np.linalg.inv)
        except np.linalg.LinAlgError:
            raise ValidationError("the matrix is singular") from None


def independent_blocks(matrix: Any) -> Blocks:
    """The finest blocks that a new order of the indices can give (connected parts of the pattern). A matrix without zeros is one block."""
    m = sparse.csr_matrix(matrix)
    if m.shape[0] != m.shape[1]:
        raise ValidationError("a square matrix is needed")
    m.eliminate_zeros()
    count, label = sparse.csgraph.connected_components(m, directed=False)
    order = np.argsort(label, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(label, minlength=count))[:-1])
    return Blocks(m.shape[0], [m[g][:, g].toarray() for g in groups], groups)


def sectors(matrix: Any, charges: Any = None, *, shift: Any = None, tolerance: float = 1e-10, max_block: int = 4096) -> Blocks:
    """Blocks of a conserved quantity and of a symmetry that moves basis states.

    ``charges[b]`` is the conserved value of basis state b (for example the number of ones). ``shift[b]`` is the state that b goes to, for example all spins moved by one place;
    blocks then belong to the phases that a shift gives. Both are checked against the matrix: a quantity that is not conserved is refused."""
    m = sparse.csr_matrix(matrix)
    n = m.shape[0]
    if m.shape != (n, n):
        raise ValidationError("a square matrix is needed")
    size = abs(m.data).max(initial=0.0)
    charge = np.zeros(n, int) if charges is None else np.unique(np.asarray(charges), return_inverse=True)[1].reshape(-1)
    names = [None] if charges is None else np.unique(np.asarray(charges)).tolist()
    if len(charge) != n:
        raise ValidationError("one value per basis state is needed")
    c = m.tocoo()
    if (abs(c.data[charge[c.row] != charge[c.col]]) > tolerance * size).any():
        raise ValidationError("the matrix changes this quantity")
    out = Blocks(n, [], [], [])
    if shift is None:
        for k, name in enumerate(names):
            at = np.flatnonzero(charge == k)
            if len(at) > max_block:
                raise ResourceLimitExceeded(f"a block of {len(at)} is larger than {max_block}")
            out.blocks.append(m[at][:, at].toarray())
            out.bases.append(at)
            out.labels.append(name)
        return out
    p = np.asarray(shift, np.int64)
    if p.shape != (n,) or not np.array_equal(np.sort(p), np.arange(n)):
        raise ValidationError("the shift must be a permutation of the basis states")
    if (charge[p] != charge).any():
        raise ValidationError("the shift changes the charge")
    moved = sparse.csr_matrix((c.data, (p[c.row], p[c.col])), shape=(n, n))
    if abs((moved - m).data).max(initial=0.0) > tolerance * size:
        raise ValidationError("the shift is not a symmetry of the matrix")
    first, place, length = np.full(n, -1), np.zeros(n, int), {}
    for b in range(n):
        if first[b] < 0:
            x, k = b, 0
            while first[x] < 0:
                first[x], place[x] = b, k
                x, k = int(p[x]), k + 1
            length[b] = k
    order = math.lcm(*set(length.values()))
    starts = np.array(sorted(length))
    lengths = np.array([length[int(b)] for b in starts])
    for k, name in enumerate(names):
        for phase in range(order):
            own = starts[(charge[starts] == k) & (phase * lengths % order == 0)]
            if not len(own):
                continue
            if len(own) > max_block:
                raise ResourceLimitExceeded(f"a block of {len(own)} is larger than {max_block}")
            column = np.full(n, -1)
            column[own] = np.arange(len(own))
            rows = np.flatnonzero(column[first] >= 0)
            size_of = np.array([length[int(first[r])] for r in rows])
            v = sparse.csr_matrix((np.exp(-2j * np.pi * phase * place[rows] / order) / np.sqrt(size_of), (rows, column[first[rows]])), shape=(n, len(own)))
            b = (v.conj().T @ (m @ v)).toarray()
            out.blocks.append(b.real.copy() if not np.iscomplexobj(m) and 2 * phase % order == 0 else b)
            out.bases.append(v)
            out.labels.append((name, phase / order))
    return out


# ------------------------------------------------------------------ sums over factors
class KroneckerSum:
    """A x 1 x 1 + 1 x B x 1 + 1 x 1 x C ...: independent parts next to each other. Exponential, solution and eigenvalues come from the parts alone."""

    def __init__(self, parts: Sequence[Any]):
        self.parts = [np.asarray(p) for p in parts]
        if not self.parts or any(p.ndim != 2 or p.shape[0] != p.shape[1] or not np.isfinite(p).all() for p in self.parts):
            raise ValidationError("square finite matrices are needed")
        self.sizes = [len(p) for p in self.parts]
        self.n = math.prod(self.sizes)

    @property
    def bytes(self) -> int:
        return sum(p.nbytes for p in self.parts)

    def _each(self, x: Any, matrices: Sequence[np.ndarray], add: bool) -> np.ndarray:
        x = np.asarray(x)
        if x.shape != (self.n,):
            raise ValidationError("the vector has the wrong length")
        t = x.reshape(self.sizes)
        out = 0 if add else t
        for k, m in enumerate(matrices):
            y = np.moveaxis(np.tensordot(m, t if add else out, axes=(1, k)), 0, k)
            out = out + y if add else y
        return out.reshape(-1)

    def __matmul__(self, x: Any) -> np.ndarray:
        return self._each(x, self.parts, True)

    def exp_apply(self, factor: complex, x: Any) -> np.ndarray:
        """exp(factor * sum) x, exactly the product of the small exponentials."""
        from scipy.linalg import expm
        return self._each(x, [expm(factor * p) for p in self.parts], False)

    def eigenvalues(self) -> np.ndarray:
        if any(not np.allclose(p, p.conj().T, atol=1e-10) for p in self.parts):
            raise ValidationError("the parts are not Hermitian")
        out = np.zeros(1)
        for p in self.parts:
            out = np.add.outer(out, np.linalg.eigvalsh(p)).reshape(-1)
        return np.sort(out)

    def solve(self, b: Any) -> np.ndarray:
        """x with (sum) x = b for Hermitian parts."""
        if any(not np.allclose(p, p.conj().T, atol=1e-10) for p in self.parts):
            raise ValidationError("the parts are not Hermitian")
        w, v = zip(*(np.linalg.eigh(p) for p in self.parts))
        total = np.zeros(1)
        for e in w:
            total = np.add.outer(total, e).reshape(-1)
        if abs(total).min() <= 1e-14 * abs(total).max():
            raise ValidationError("the sum is singular")
        return self._each(self._each(b, [u.conj().T for u in v], False) / total, v, False)

    def dense(self) -> np.ndarray:
        if self.n > 4096:
            raise ResourceLimitExceeded("too large to write out")
        return np.stack([self @ e for e in np.eye(self.n)], axis=1)


@dataclass
class Operator:
    """A matrix given only by what it does to a vector. ``bytes`` is what the function has to keep."""

    shape: tuple[int, int]
    function: Callable[[np.ndarray], np.ndarray]
    bytes: int = 0

    def __matmul__(self, x: Any) -> np.ndarray:
        x = np.asarray(x)
        if x.shape != (self.shape[1],):
            raise ValidationError("the vector has the wrong length")
        y = np.asarray(self.function(x))
        if y.shape != (self.shape[0],):
            raise ValidationError("the function gave a vector of the wrong length")
        return y

    def check(self, matrix: Any, *, tries: int = 5, seed: int = 0) -> float:
        """Largest relative difference to a matrix on random vectors, and a test that the function is linear."""
        rng, worst = np.random.default_rng(seed), 0.0
        for _ in range(tries):
            x, y = rng.normal(size=(2, self.shape[1]))
            want = matrix @ x
            worst = max(worst, float(np.linalg.norm(self @ x - want) / max(np.linalg.norm(want), 1e-300)))
            both = self @ (x + 2 * y)
            if np.linalg.norm(both - (self @ x) - 2 * (self @ y)) > 1e-9 * max(np.linalg.norm(both), 1e-300):
                raise ValidationError("the function is not linear")
        return worst


def pauli_operator(terms: Mapping[str, complex]) -> Operator:
    """A sum of Pauli words as an operator without a matrix. Qubit 0 is the last letter."""
    n = len(next(iter(terms), ""))
    if not terms or any(len(w) != n or set(w) - set("IXYZ") for w in terms) or n > 26:
        raise ValidationError("Pauli words of the same length are needed, at most 26 letters")
    rows = [(sum(1 << (n - 1 - q) for q, c in enumerate(w) if c in "XY"), sum(1 << (n - 1 - q) for q, c in enumerate(w) if c in "YZ"), complex(v) * 1j ** w.count("Y")) for w, v in terms.items()]

    def apply(x):
        index = np.arange(1 << n, dtype=np.uint64)
        out = np.zeros(1 << n, complex)
        for flip, sign, v in rows:
            y = x[index ^ np.uint64(flip)]
            if sign:  # the sign belongs to the state before the flip
                y = y * (1 - 2 * (_popcount((index ^ np.uint64(flip)) & np.uint64(sign)) & 1))
            out += v * y
        return out
    return Operator((1 << n, 1 << n), apply, 24 * len(rows))


# ------------------------------------------------------------------ precision
class MixedMatrix:
    """A matrix whose tiles are kept in single precision where a proven limit allows it.

    For every vector the result differs from the exact product by at most ``error_bound`` times the length of the vector. The limit contains the
    rounding of the tiles, of the vector and of all operations; it is usually 10 to 100 times larger than the real error."""

    def __init__(self, matrix: Any, *, tolerance: float = 1e-6, tile: int = 128):
        a = np.asarray(matrix)
        a = a.astype(complex if np.iscomplexobj(a) else float)
        if a.ndim != 2 or not np.isfinite(a).all() or not 0 < tolerance < 1 or tile < 1:
            raise ValidationError("a finite matrix and a tolerance between 0 and 1 are needed")
        self.shape, norm = a.shape, float(np.linalg.norm(a))
        parts = [(i, j, a[i:i + tile, j:j + tile]) for i in range(0, a.shape[0], tile) for j in range(0, a.shape[1], tile)]
        parts = [(i, j, p) for i, j, p in parts if p.any()]
        half = np.complex64 if np.iscomplexobj(a) else np.float32

        def bound(p, u):  # storing both factors, products and sums, for complex numbers too
            return 2 * (p.shape[1] + 8) * u * float(np.linalg.norm(p))
        double, single = np.finfo(float).eps / 2, np.finfo(np.float32).eps / 2
        fixed = sum(bound(p, double) ** 2 for *_, p in parts)
        room = max(0.0, (tolerance * norm) ** 2 - 4 * fixed)
        self.tiles, used = [], fixed
        for i, j, p in sorted(parts, key=lambda t: np.linalg.norm(t[2])):
            cost, sizes = bound(p, single) ** 2, abs(p[p != 0].view(float)) if np.iscomplexobj(p) else abs(p[p != 0])
            sizes = sizes[sizes > 0]
            if cost <= room and sizes.min() > 1e-30 and sizes.max() < 1e30:  # far from the limits of single precision
                room, used = room - cost, used + cost
                p = p.astype(half)
            self.tiles.append((i, j, np.ascontiguousarray(p)))
        self.error_bound = math.sqrt(used) + 8 * double * norm * math.sqrt(len(parts) + 1)
        self.single_share = sum(p.size for *_, p in self.tiles if p.dtype == half) / max(1, sum(p.size for *_, p in self.tiles))

    @property
    def bytes(self) -> int:
        return sum(p.nbytes + 16 for *_, p in self.tiles)

    def __matmul__(self, x: Any) -> np.ndarray:
        x = np.asarray(x)
        kind = complex if np.iscomplexobj(x) or any(np.iscomplexobj(p) for *_, p in self.tiles) else float
        scale = float(np.linalg.norm(x))
        out = np.zeros(self.shape[0], kind)
        if not scale:
            return out
        if not np.isfinite(scale):
            raise ValidationError("the vector is not finite")
        y = x / scale  # so that single precision neither overflows nor vanishes
        small = y.astype(np.complex64 if np.iscomplexobj(y) else np.float32)
        for i, j, p in self.tiles:
            out[i:i + p.shape[0]] += p @ (small if p.dtype in (np.float32, np.complex64) else y)[j:j + p.shape[1]]
        return out * scale


def refined_solve(matrix: Any, b: Any, *, steps: int = 30) -> dict[str, Any]:
    """Factor in single precision, then correct in double precision until the residual is as small as double precision allows.

    Falls back to a double-precision factorization, and says so, if the corrections do not converge (badly conditioned matrices)."""
    from scipy.linalg import LinAlgError, lu_factor, lu_solve
    a, b = np.asarray(matrix), np.asarray(b)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or b.shape != (len(a),) or not np.isfinite(a).all():
        raise ValidationError("a square finite matrix and one right side are needed")
    kind = complex if np.iscomplexobj(a) or np.iscomplexobj(b) else float
    a, b = a.astype(kind), b.astype(kind)
    norm = np.linalg.norm(a, np.inf)
    goal = lambda x: len(a) * np.finfo(float).eps * (norm * np.linalg.norm(x, np.inf) + np.linalg.norm(b, np.inf))
    import warnings
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            f = lu_factor(a.astype(np.complex64 if kind is complex else np.float32))
            x = lu_solve(f, b.astype(f[0].dtype)).astype(kind)
            for k in range(steps):
                r = b - a @ x
                size = np.linalg.norm(r, np.inf)
                if not np.isfinite(size):
                    break
                if size <= goal(x):
                    return {"x": x, "steps": k, "factored_in": "single", "backward_error": float(size / (norm * np.linalg.norm(x, np.inf) + np.linalg.norm(b, np.inf) or 1))}
                x = x + lu_solve(f, r.astype(f[0].dtype))
        except (LinAlgError, ValueError):
            pass
        try:
            x = np.linalg.solve(a, b)
        except np.linalg.LinAlgError:
            raise ValidationError("the matrix is singular") from None
    return {"x": x, "steps": 0, "factored_in": "double", "backward_error": float(np.linalg.norm(b - a @ x, np.inf) / (norm * np.linalg.norm(x, np.inf) + np.linalg.norm(b, np.inf) or 1))}


__all__ = ["Bitmap", "PerfectIndex", "VersionedMatrix", "total_bytes", "MortonMatrix", "BitMatrix", "bit_run", "SetFamily", "Blocks", "independent_blocks", "sectors", "KroneckerSum", "Operator", "pauli_operator", "MixedMatrix", "refined_solve"]
