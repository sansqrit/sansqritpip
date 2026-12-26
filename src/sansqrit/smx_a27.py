"""One versioned file format for matrices, read in parts, without loss, and with a digest for every part.

    info = write_smx("u.smx", matrix, layout="auto", codec="auto")
    with SmxFile("u.smx") as f:
        f.entry(3, 5); f.rows(100, 120); f.apply(vector); f.read()

Layouts: ``coo``, ``csr``, ``csc``, ``bsr`` (small dense blocks), ``bitmap`` (tiles with one bit per position) and ``dense``.
Positions may have up to 500 bits. Codecs reorder bytes or bits of equal weight before compression.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import mmap
import os
import struct
import zlib
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError
from .matrix_engine import SparseMatrix

MAGIC, VERSION = b"SMX6", 1
LAYOUTS = ("coo", "csr", "csc", "bsr", "bitmap", "dense")
MAX_BITS = 500
try:
    from compression import zstd as _zstd  # Python 3.14 and later
except ImportError:
    _zstd = None
CODECS = ("raw", "zlib", "shuffle+zlib", "bitshuffle+zlib") + (("zstd", "shuffle+zstd", "bitshuffle+zstd") if _zstd else ())


class SmxError(ValidationError):
    """The file is damaged, was changed, or is not a file of this format."""


# ------------------------------------------------------------------ codecs
def _bits(n: int) -> int:
    return max(1, ((n - 1).bit_length() + 7) // 8)


def compress(raw: bytes, codec: str, item: int = 1) -> bytes:
    """``shuffle`` puts byte k of all items together, ``bitshuffle`` bit k. Both only reorder, so nothing is lost."""
    *order, packer = codec.split("+")
    if order and item > 0 and raw:
        a = np.frombuffer(raw, dtype=np.uint8)
        whole = len(a) // item * item
        a, rest = a[:whole].reshape(-1, item), raw[whole:]
        if order[0] == "bitshuffle":
            full = len(a) // 8 * 8
            head = np.packbits(np.unpackbits(a[:full], axis=1).T, axis=1).tobytes()
            raw = head + a[full:].T.tobytes() + rest
        else:
            raw = a.T.tobytes() + rest
    if packer == "zlib":
        return zlib.compress(raw, 6)
    if packer == "zstd":
        if _zstd is None:
            raise FeatureNotAvailableError("Zstandard is part of Python 3.14 and later")
        return _zstd.compress(raw, 3)
    if packer != "raw":
        raise ValidationError(f"codecs are {CODECS}")
    return raw


def decompress(data: bytes, codec: str, item: int, size: int) -> bytes:
    """Undo ``compress``. Never produces more than ``size`` + 1 bytes, and fails if the result is not exactly ``size`` long."""
    *order, packer = codec.split("+")
    try:
        if packer == "zlib":
            d = zlib.decompressobj()
            raw = d.decompress(data, size + 1)
            ended = d.eof and not d.unused_data
        elif packer == "zstd":
            if _zstd is None:
                raise FeatureNotAvailableError("this part was packed with Zstandard, which is part of Python 3.14 and later")
            z = _zstd.ZstdDecompressor()
            raw = z.decompress(data, max_length=size + 1)
            ended = z.eof and not z.unused_data
        elif packer == "raw":
            raw, ended = bytes(data), True
        else:
            raise SmxError(f"unknown codec {codec!r}")
    except (zlib.error, EOFError) as exc:
        raise SmxError("a part cannot be unpacked") from exc
    except Exception as exc:
        if _zstd is not None and isinstance(exc, _zstd.ZstdError):
            raise SmxError("a part cannot be unpacked") from exc
        raise
    if len(raw) != size or not ended:
        raise SmxError("a part has the wrong length")
    if order and size:
        a = np.frombuffer(raw, dtype=np.uint8)
        n = size // item
        whole, rest = a[:n * item], raw[n * item:]
        if order[0] == "bitshuffle":
            full = n // 8 * 8
            head = np.packbits(np.unpackbits(whole[:full * item].reshape(item * 8, -1), axis=1)[:, :full].T, axis=1) if full else np.empty((0, item), np.uint8)
            raw = head.tobytes() + whole[full * item:].reshape(item, -1).T.tobytes() + rest
        elif order[0] == "shuffle":
            raw = whole.reshape(item, n).T.tobytes() + rest
        else:
            raise SmxError(f"unknown codec {codec!r}")
    return raw


# ------------------------------------------------------------------ positions and values
def _pack(values: Any, width: int) -> bytes:
    if width <= 8:
        return np.asarray(values, dtype="<u8").reshape(-1, 1).view(np.uint8)[:, :width].tobytes()
    return b"".join(int(v).to_bytes(width, "little") for v in values)


def _unpack(raw: bytes, width: int) -> np.ndarray:
    n = len(raw) // width
    if width <= 8:
        a = np.zeros((n, 8), np.uint8)
        a[:, :width] = np.frombuffer(raw, np.uint8).reshape(n, width)
        a = a.reshape(-1).view("<u8")
        if n and int(a.max()) >= 1 << 63:
            raise SmxError("a position is too large")
        return a.astype(np.int64)
    out = np.empty(n, dtype=object)
    out[:] = [int.from_bytes(raw[k * width:(k + 1) * width], "little") for k in range(n)]
    return out


def _coo(matrix: Any) -> tuple[tuple[int, int], np.ndarray, np.ndarray, np.ndarray]:
    """Shape, rows, columns and values, sorted by row and column, without stored zeros."""
    if isinstance(matrix, SparseMatrix):
        kind = np.int64 if max(matrix.shape) <= 1 << 62 else object
        r, c = np.empty(matrix.nnz, kind), np.empty(matrix.nnz, kind)
        r[:], c[:] = [e[0] for e in matrix.entries], [e[1] for e in matrix.entries]
        return matrix.shape, r, c, np.array([e[2] for e in matrix.entries], dtype="<c16")
    if hasattr(matrix, "tocsr"):
        m = matrix.tocsr(copy=True)
        m.sum_duplicates()
        m.eliminate_zeros()
        m = m.tocoo()
        return tuple(map(int, m.shape)), m.row.astype(np.int64), m.col.astype(np.int64), _exact(m.data)
    a = np.asarray(matrix)
    if a.ndim != 2 or not a.size:
        raise ValidationError("a matrix with two dimensions is needed")
    r, c = np.nonzero(a)
    return a.shape, r, c, _exact(a[r, c])


def _exact(v: np.ndarray) -> np.ndarray:
    if v.dtype.kind not in "biufc" or v.dtype.kind in "iu" and v.size and max(abs(int(v.min())), abs(int(v.max()))) > 1 << 53 or v.dtype.itemsize > 16 or v.dtype.kind == "f" and v.dtype.itemsize > 8:
        raise ValidationError(f"values of type {v.dtype} cannot be stored exactly as complex numbers of double precision")
    return v.astype("<c16")


def _value_streams(v: np.ndarray, real: bool) -> list[tuple[int, bytes]]:
    """Values as they are, or a table of different values and their numbers, whichever is smaller. Compared bit by bit."""
    raw = (v.real if real else v).astype("<f8" if real else "<c16").tobytes()
    item = 8 if real else 16
    if not len(v):
        return [(1, b""), (8, b"")]
    table, ids = np.unique(np.frombuffer(raw, dtype=f"V{item}"), return_inverse=True)
    width = _bits(len(table))
    if len(table) * item + len(v) * width < len(raw):
        return [(width, _pack(ids.reshape(-1), width)), (8, table.tobytes())]
    return [(1, b""), (8, raw)]


def _values(ids: bytes, table: bytes, width: int, n: int, real: bool) -> np.ndarray:
    a = np.frombuffer(table, dtype="<f8" if real else "<c16")
    if ids:
        k = _unpack(ids, width)
        if len(k) != n or k.size and int(k.max()) >= len(a):
            raise SmxError("a value number is outside its table")
        a = a[k]
    if len(a) != n:
        raise SmxError("a part has the wrong number of values")
    return a.astype(np.complex128)


# ------------------------------------------------------------------ layouts: each part covers a rectangle of the matrix
def _runs(n: int, size: int) -> Iterator[slice]:
    for k in range(0, n, size):
        yield slice(k, min(k + size, n))


def _parts(layout: str, shape, r, c, v, real: bool, size: int, block: int) -> Iterator[dict[str, Any]]:
    """Dictionaries with the rectangle ``at`` (row, end, column, end), the count ``n`` and the byte ``streams`` with item sizes."""
    if layout == "csc":
        order = np.lexsort((r, c)) if r.dtype != object else np.array(sorted(range(len(r)), key=lambda k: (c[k], r[k])), dtype=np.intp)
        for p in _parts("csr", shape[::-1], c[order], r[order], v[order], real, size, block):
            a, b, x, y = p["at"]
            yield {**p, "at": (x, y, a, b)}
        return
    if layout in ("coo", "csr"):
        for s in _runs(len(r), size):
            a, b, x, y = int(r[s.start]), int(r[s.stop - 1]) + 1, int(min(c[s])), int(max(c[s])) + 1
            cols = (_bits(y - x), _pack(c[s] - x, _bits(y - x)))
            if layout == "coo":
                first = (_bits(b - a), _pack(r[s] - a, _bits(b - a)))
            else:
                if b - a > 16 * size + 64:
                    raise ResourceLimitExceeded("row pointers would be larger than the entries; use coo")
                first = (4, np.cumsum(np.concatenate(([0], np.bincount((r[s] - a).astype(np.int64), minlength=b - a)))).astype("<u4").tobytes())
            yield {"at": (a, b, x, y), "n": s.stop - s.start, "streams": [first, cols, *_value_streams(v[s], real)]}
        return
    if layout == "dense":
        if shape[0] * shape[1] > 1 << 26:
            raise ResourceLimitExceeded("too large for the dense layout")
        full = np.zeros(shape, "<c16")
        full[r.astype(np.int64), c.astype(np.int64)] = v
        for s in _runs(shape[0], max(1, size // shape[1])):
            part = full[s].reshape(-1)
            yield {"at": (s.start, s.stop, 0, shape[1]), "n": len(part), "streams": [(1, b""), (1, b""), *_value_streams(part, real)]}
        return
    side = block if layout == "bsr" else max(8, min(256, int(math.sqrt(size)) // 8 * 8))
    br, bc = r // side, c // side
    starts = [0] if len(r) else []
    order = np.lexsort((c, r, bc, br)) if r.dtype != object else np.array(sorted(range(len(r)), key=lambda k: (br[k], bc[k], r[k], c[k])), dtype=np.intp)
    r, c, v, br, bc = r[order], c[order], v[order], br[order], bc[order]
    starts += [k for k in range(1, len(r)) if br[k] != br[k - 1] or bc[k] != bc[k - 1]] if r.dtype == object else (np.flatnonzero((np.diff(br) != 0) | (np.diff(bc) != 0)) + 1).tolist()
    ends = starts[1:] + [len(r)]
    if layout == "bitmap":
        for a, b in zip(starts, ends):
            y, x = int(br[a]) * side, int(bc[a]) * side
            bits = np.zeros(side * side, np.uint8)
            bits[((r[a:b] - y) * side + (c[a:b] - x)).astype(np.int64)] = 1
            yield {"at": (y, min(y + side, shape[0]), x, min(x + side, shape[1])), "n": b - a, "side": side, "streams": [(1, np.packbits(bits).tobytes()), (1, b""), *_value_streams(v[a:b], real)]}
        return
    per = max(1, size // (side * side))
    for s in _runs(len(starts), per):
        rows, cols = [int(br[a]) for a in starts[s]], [int(bc[a]) for a in starts[s]]
        y, x = rows[0], min(cols)
        dense = np.zeros((len(rows), side * side), "<c16")
        for k, (a, b) in enumerate(zip(starts[s], ends[s])):
            dense[k, ((r[a:b] % side) * side + c[a:b] % side).astype(np.int64)] = v[a:b]
        w = _bits(rows[-1] - y + 1), _bits(max(cols) - x + 1)
        yield {"at": (y * side, min((rows[-1] + 1) * side, shape[0]), x * side, min((max(cols) + 1) * side, shape[1])), "n": dense.size, "side": side,
               "streams": [(w[0], _pack([q - y for q in rows], w[0])), (w[1], _pack([q - x for q in cols], w[1])), *_value_streams(dense.reshape(-1), real)]}


def _decode(layout: str, p: Mapping[str, Any], s: list[bytes], real: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows, columns and values of a part, sorted by row and column."""
    (a, b, x, y), n = p["at"], p["n"]
    items = p["items"]
    v = _values(s[2], s[3], items[2], n, real)
    if layout == "csc":
        c, r, v = _decode("csr", {**p, "at": (x, y, a, b)}, s, real)
        order = np.lexsort((c, r)) if r.dtype != object and c.dtype != object else np.array(sorted(range(len(r)), key=lambda k: (r[k], c[k])), dtype=np.intp)
        return r[order], c[order], v[order]
    if layout in ("coo", "csr"):
        c = _unpack(s[1], items[1])
        if layout == "coo":
            r = _unpack(s[0], items[0])
        else:
            ptr = np.frombuffer(s[0], "<u4").astype(np.int64)
            if len(ptr) != b - a + 1 or ptr[0] or ptr[-1] != n or (np.diff(ptr) < 0).any():
                raise SmxError("the row pointers of a part are wrong")
            r = np.repeat(np.arange(b - a), np.diff(ptr))
        if len(r) != n or len(c) != n or n and (int(max(r)) >= b - a or int(max(c)) >= y - x):
            raise SmxError("a position lies outside its part")
        wide = max(b, y) > 1 << 62
        r, c = (r.astype(object) + a, c.astype(object) + x) if wide else (r + a, c + x)
        if n > 1 and any((r[1:] < r[:-1]) | ((r[1:] == r[:-1]) & (c[1:] <= c[:-1]))):
            raise SmxError("positions of a part are not in order")
        return r, c, v
    if layout == "dense":
        if n != (b - a) * (y - x):
            raise SmxError("a dense part has the wrong size")
        k = np.flatnonzero(v)
        return k // (y - x) + a, k % (y - x) + x, v[k]
    side = p["side"]
    if layout == "bitmap":
        if len(s[0]) != side * side // 8:
            raise SmxError("a bitmap has the wrong size")
        k = np.flatnonzero(np.unpackbits(np.frombuffer(s[0], np.uint8)))
        if len(k) != n:
            raise SmxError("a bitmap has the wrong number of positions")
        r, c = k // side, k % side
    else:
        br, bc = _unpack(s[0], items[0]), _unpack(s[1], items[1])
        if len(br) != len(bc) or len(br) * side * side != n:
            raise SmxError("a part has the wrong number of blocks")
        k = np.flatnonzero(v)
        q, i = k // (side * side), k % (side * side)
        r, c, v = br[q] * side + i // side, bc[q] * side + i % side, v[k]
    if len(r) and (int(max(r)) >= b - a or int(max(c)) >= y - x):
        raise SmxError("a position lies outside its part")
    r, c = (r.astype(object) + a, c.astype(object) + x) if max(b, y) > 1 << 62 else (r + a, c + x)
    order = np.lexsort((c, r)) if r.dtype != object else np.array(sorted(range(len(r)), key=lambda k: (r[k], c[k])), dtype=np.intp)
    return r[order], c[order], v[order]


# ------------------------------------------------------------------ writing
def _json(x: Any) -> bytes:
    return json.dumps(x, sort_keys=True, separators=(",", ":")).encode()


def encode_smx(matrix: Any, *, layout: str = "auto", codec: str = "auto", part_entries: int = 4096, block: int = 4, optimize: str = "size", meta: Mapping[str, str] | None = None) -> tuple[bytes, dict[str, Any]]:
    """The file as bytes, and a report. ``auto`` really encodes the candidates and takes the one with the fewest bytes, or with
    ``optimize="access"`` the one that unpacks the fewest bytes to read one entry."""
    shape, r, c, v = _coo(matrix)
    if max(shape) > 1 << MAX_BITS:
        raise ResourceLimitExceeded(f"positions may have at most {MAX_BITS} bits")
    if not np.isfinite(v).all():
        raise ValidationError("infinite values and NaN are not stored")
    if type(part_entries) is not int or not 16 <= part_entries <= 1 << 20 or type(block) is not int or not 2 <= block <= 64 or optimize not in ("size", "access") or layout not in (*LAYOUTS, "auto") or codec not in (*CODECS, "auto"):
        raise ValidationError(f"layouts are {LAYOUTS}, codecs {CODECS}, or 'auto'; parts have 16 to {1 << 20} entries and blocks 2 to 64 rows")
    meta = dict(meta or {})
    if any(not isinstance(k, str) or not isinstance(x, str) for k, x in meta.items()):
        raise ValidationError("meta holds texts")
    real = not np.any(np.frombuffer(v.imag.astype("<f8").tobytes(), "<u8"))  # a negative zero counts as a value
    tried: dict[str, Any] = {}
    best = None
    codecs = (["raw", "zlib", "shuffle+zlib", "bitshuffle+zlib"] if codec == "auto" else [codec])  # zstd only on request: it needs Python 3.14
    for name in (LAYOUTS if layout == "auto" else (layout,)):
        try:
            if layout == "auto" and name == "dense" and shape[0] * shape[1] > 64 * max(len(v), 64):
                raise ResourceLimitExceeded("mostly zeros")
            parts = list(_parts(name, shape, r, c, v, real, part_entries, block))
        except ResourceLimitExceeded as exc:
            if layout != "auto":
                raise
            tried[name] = f"not possible: {exc}"
            continue
        plain = sum(len(s) for p in parts for _, s in p["streams"])
        touched = max((sum(len(s) for _, s in p["streams"]) for p in parts), default=0)
        for how in codecs:
            index, blobs, at = [], [], 0
            for p in parts:
                packed = [compress(s, how, item) for item, s in p["streams"]]
                blob = b"".join(packed)
                index.append({"at": [format(q, "x") for q in p["at"]], "n": p["n"], "side": p.get("side", 0), "items": [i for i, _ in p["streams"]], "raw": [len(s) for _, s in p["streams"]], "packed": [len(s) for s in packed],
                              "offset": at, "sha256": hashlib.sha256(blob).hexdigest()})
                blobs.append(blob)
                at += len(blob)
            head = _json({"version": VERSION, "shape": [format(q, "x") for q in shape], "nnz": len(v), "real": real, "layout": name, "codec": how, "parts": index, "meta": meta})
            data = MAGIC + struct.pack("<I", len(head)) + hashlib.sha256(head).digest() + head + b"".join(blobs)
            tried[f"{name} {how}"] = len(data)
            score = (len(data), touched) if optimize == "size" else (touched, len(data))
            if best is None or score < best[0]:
                best = (score, data, {"layout": name, "codec": how, "bytes": len(data), "header_bytes": len(head) + 40, "plain_bytes": plain, "parts": len(parts), "largest_part": touched})
    if best is None:
        raise ResourceLimitExceeded("no layout can hold this matrix")
    return best[1], best[2] | {"nnz": len(v), "tried": tried}


def write_smx(path, matrix: Any, **options: Any) -> dict[str, Any]:
    """Write the file completely or not at all."""
    data, report = encode_smx(matrix, **options)
    path = Path(path)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return report


# ------------------------------------------------------------------ reading
class SmxFile:
    """Reads only the parts that a question needs and checks the digest of each. Give a path or the bytes of a file.

    ``max_part`` limits the unpacked size of one part and ``max_header`` the header, before anything is allocated. ``stats``
    counts the bytes read and unpacked. ``mapped=True`` lets the system load the file on demand.
    """

    def __init__(self, source: Any, *, max_part: int = 64 << 20, max_header: int = 16 << 20, mapped: bool = False, keep_parts: int = 1):
        self.max_part, self.keep = max_part, max(0, keep_parts)
        self._cache: dict[int, tuple] = {}
        self._map = None
        self.stats = {"parts": 0, "bytes_read": 0, "bytes_unpacked": 0, "hits": 0}
        if isinstance(source, (bytes, bytearray)):
            self._file, self._bytes, self.size = None, bytes(source), len(source)
        else:
            self._file, self._bytes = open(source, "rb"), None
            self.size = os.fstat(self._file.fileno()).st_size
        try:
            if mapped and self._file is not None and self.size:
                self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._open(max_header)
        except BaseException:
            self.close()
            raise

    def _get(self, start: int, n: int) -> bytes:
        self.stats["bytes_read"] += n
        if self._bytes is not None:
            return self._bytes[start:start + n]
        if self._map is not None:
            return self._map[start:start + n]
        self._file.seek(start)
        return self._file.read(n)

    def _open(self, max_header: int) -> None:
        start = self._get(0, 40)
        if len(start) != 40 or start[:4] != MAGIC:
            raise SmxError("this is not an SMX6 file")
        n = struct.unpack("<I", start[4:8])[0]
        if n > max_header or 40 + n > self.size:
            raise ResourceLimitExceeded("the header is larger than allowed") if n > max_header else SmxError("the file is cut off")
        head = self._get(40, n)
        if hashlib.sha256(head).digest() != start[8:40]:
            raise SmxError("the header was changed or is damaged")
        try:
            h = json.loads(head)
            if h["version"] != VERSION:
                raise SmxError(f"version {h['version']!r} is not known to this release")
            self.shape = tuple(int(x, 16) for x in h["shape"])
            self.nnz, self.real, self.layout, self.codec, self.meta = h["nnz"], h["real"], h["layout"], h["codec"], h["meta"]
            ok = len(self.shape) == 2 and all(1 <= x <= 1 << MAX_BITS for x in self.shape) and type(self.nnz) is int and self.nnz >= 0 and type(self.real) is bool and self.layout in LAYOUTS and isinstance(self.meta, dict)
            self.parts, at, count = [], 0, 0
            for p in h["parts"]:
                q = {**p, "at": tuple(int(x, 16) for x in p["at"])}
                a, b, x, y = q["at"]
                numbers = [q["n"], q["side"], q["offset"], *q["items"], *q["raw"], *q["packed"]]
                ok = ok and all(type(k) is int and k >= 0 for k in numbers) and 0 <= a < b <= self.shape[0] and 0 <= x < y <= self.shape[1] and len(q["items"]) == len(q["raw"]) == len(q["packed"]) == 4 and q["offset"] == at
                ok = ok and all(1 <= i <= 63 for i in q["items"]) and all(k % i == 0 for k, i in zip(q["raw"], q["items"])) and (self.layout not in ("bsr", "bitmap") or 2 <= q["side"] <= 256)
                if not ok:
                    raise ValueError
                at += sum(q["packed"])
                self.parts.append(q)
        except SmxError:
            raise
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            raise SmxError("the header is malformed") from None
        self._base = 40 + n
        if self._base + at != self.size:
            raise SmxError("the file is cut off or has extra content")
        axis = 2 if self.layout == "csc" else 0
        self._axis, self._starts, self._reach = axis, [p["at"][axis] for p in self.parts], []
        for p in self.parts:
            self._reach.append(max(p["at"][axis + 1], self._reach[-1] if self._reach else 0))
        if self._starts != sorted(self._starts):
            raise SmxError("the parts are not in order")

    def part(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rows, columns and values of one part."""
        if k in self._cache:
            self.stats["hits"] += 1
            return self._cache[k]
        p = self.parts[k]
        size = sum(p["raw"])
        if max(size, p["n"] * 16) > self.max_part:
            raise ResourceLimitExceeded(f"a part needs {max(size, p['n'] * 16)} bytes, more than {self.max_part}")
        blob = self._get(self._base + p["offset"], sum(p["packed"]))
        if hashlib.sha256(blob).hexdigest() != p["sha256"]:
            raise SmxError(f"part {k} was changed or is damaged")
        streams, at = [], 0
        for item, raw, packed in zip(p["items"], p["raw"], p["packed"]):
            streams.append(decompress(blob[at:at + packed], self.codec, item, raw))
            at += packed
        self.stats["parts"] += 1
        self.stats["bytes_unpacked"] += size
        out = _decode(self.layout, p, streams, self.real)
        if self.keep:
            while len(self._cache) >= self.keep:
                self._cache.pop(next(iter(self._cache)))
            self._cache[k] = out
        return out

    def _touching(self, a: int, b: int, x: int, y: int) -> list[int]:
        """Parts whose rectangle meets rows a to b and columns x to y, found with the index only."""
        lo, hi = (a, b) if self._axis == 0 else (x, y)
        first, last = bisect.bisect_right(self._reach, lo), bisect.bisect_left(self._starts, hi)
        return [k for k in range(first, last) if self.parts[k]["at"][0] < b and self.parts[k]["at"][1] > a and self.parts[k]["at"][2] < y and self.parts[k]["at"][3] > x]

    def window(self, a: int, b: int, x: int, y: int, *, max_entries: int = 1_000_000) -> dict[tuple[int, int], complex]:
        """Entries in rows a to b and columns x to y (ends not included)."""
        if not (0 <= a <= b <= self.shape[0] and 0 <= x <= y <= self.shape[1]):
            raise ValidationError("the window lies outside the matrix")
        out: dict[tuple[int, int], complex] = {}
        for k in self._touching(a, b, x, y):
            r, c, v = self.part(k)
            keep = np.flatnonzero(((r >= a) & (r < b) & (c >= x) & (c < y)).astype(bool))
            if len(out) + len(keep) > max_entries:
                raise ResourceLimitExceeded(f"more than {max_entries} entries")
            out.update(((int(r[i]), int(c[i])), complex(v[i])) for i in keep)
        return dict(sorted(out.items()))

    def entry(self, i: int, j: int) -> complex:
        return self.window(i, i + 1, j, j + 1).get((i, j), 0j)

    def rows(self, a: int, b: int, **limits: Any) -> dict[tuple[int, int], complex]:
        return self.window(a, b, 0, self.shape[1], **limits)

    def apply(self, vector: Any) -> np.ndarray:
        """Matrix times vector, holding one part at a time."""
        x = np.asarray(vector, dtype=complex)
        if x.shape != (self.shape[1],) or self.shape[0] > 1 << 32:
            raise ValidationError(f"a vector with {self.shape[1]} numbers is needed")
        out = np.zeros(self.shape[0], dtype=complex)
        for k in range(len(self.parts)):
            r, c, v = self.part(k)
            r, products = r.astype(np.int64), v * x[c.astype(np.int64)]
            if len(r):
                lo = int(r[0])
                n = int(r[-1]) - lo + 1
                out[lo:lo + n] += np.bincount(r - lo, products.real, n) + 1j * np.bincount(r - lo, products.imag, n)
        return out

    def read(self, *, max_entries: int = 1_000_000) -> SparseMatrix:
        """The whole matrix. Also checks that the parts hold exactly the number of entries the header names."""
        if self.nnz > max_entries:
            raise ResourceLimitExceeded(f"the matrix has {self.nnz} entries, more than {max_entries}")
        out: list[tuple[int, int, complex]] = []
        for k in range(len(self.parts)):
            r, c, v = self.part(k)
            out += zip(map(int, r), map(int, c), map(complex, v))
            if len(out) > self.nnz:
                break
        if len(out) != self.nnz:
            raise SmxError("the number of entries is not the one in the header")
        return SparseMatrix(self.shape, tuple(sorted(out, key=lambda e: e[:2])))

    def close(self) -> None:
        if self._map is not None:
            self._map.close()
            self._map = None
        if self._file is not None:
            self._file.close()

    def __enter__(self) -> "SmxFile":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


__all__ = ["CODECS", "LAYOUTS", "SmxError", "SmxFile", "compress", "decompress", "encode_smx", "write_smx"]
