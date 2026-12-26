"""Around the SMX6 format: a store that keeps equal content once, short tokens, sweeps, states with a stated loss, catalogues, exchange.

Nothing here approximates unless the name says so: ``shrink_state`` and ``prune_state`` take a quality limit and report the loss.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .errors import ResourceLimitExceeded, SolverUnavailableError, ValidationError
from .matrix_engine import SparseMatrix
from .smx_a27 import SmxError, SmxFile, compress, decompress, encode_smx

_DIGEST = re.compile(r"[0-9a-f]{64}")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(x: Any) -> bytes:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


# ------------------------------------------------------------------ content-addressed blobs
class BlobStore:
    """A folder of files named by their SHA-256. Equal content is stored once; content that does not match its name is refused.

    ``max_bytes`` limits the whole store. ``put`` writes a new file completely before it gets its name, so a crash leaves at most
    a temporary file, which ``clean`` removes.
    """

    def __init__(self, folder, *, max_bytes: int = 1 << 30):
        self.folder, self.max_bytes = Path(folder), max_bytes
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, digest: str) -> Path:
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            raise ValidationError("a digest has 64 hexadecimal digits")
        return self.folder / digest[:2] / digest

    def __contains__(self, digest: str) -> bool:
        return self._path(digest).is_file()

    def files(self) -> list[Path]:
        return sorted(p for p in self.folder.glob("??/*") if _DIGEST.fullmatch(p.name))

    def size(self) -> int:
        total = 0
        for p in self.files():
            try:
                total += p.stat().st_size
            except FileNotFoundError:  # removed by another process in between
                pass
        return total

    def put(self, data: bytes) -> str:
        digest = _sha(data)
        path = self._path(digest)
        if path.is_file():
            if path.stat().st_size == len(data):
                return digest
        elif self.size() + len(data) > self.max_bytes:
            raise ResourceLimitExceeded(f"the store may hold {self.max_bytes} bytes")
        path.parent.mkdir(exist_ok=True)
        temp = path.with_name(f"{digest}.{os.getpid()}.{time.monotonic_ns()}.tmp")
        try:
            with temp.open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.replace(temp, path)
            except PermissionError:  # Windows: another process has the same content open
                if not path.is_file():
                    raise
        finally:
            temp.unlink(missing_ok=True)
        return digest

    def get(self, digest: str, *, max_bytes: int = 256 << 20) -> bytes:
        path = self._path(digest)
        try:
            if path.stat().st_size > max_bytes:
                raise ResourceLimitExceeded(f"the content is larger than {max_bytes} bytes")
            data = path.read_bytes()
        except FileNotFoundError:
            raise ValidationError(f"the content {digest[:12]}... is not in the store") from None
        except PermissionError:  # Windows: another process is just removing it, or this user may not read it
            raise ValidationError(f"the content {digest[:12]}... cannot be read") from None
        if _sha(data) != digest:
            raise SmxError(f"the content {digest[:12]}... was changed or is damaged")
        return data

    def remove(self, digest: str) -> None:
        self._path(digest).unlink(missing_ok=True)

    def clean(self, *, older_than: float = 3600.0) -> int:
        """Remove temporary files of crashed writers."""
        old = [p for p in self.folder.glob("??/*.tmp") if time.time() - p.stat().st_mtime >= older_than]
        for p in old:
            p.unlink(missing_ok=True)
        return len(old)


class MatrixArchive:
    """Matrices whose positions and values are separate blobs, split into parts.

    Matrices with the same positions share them, and equal parts are stored once. ``window`` fetches only the parts it needs.
    After an interrupted ``put`` nothing refers to the incomplete matrix, and repeating it adds only what is missing.
    """

    def __init__(self, store: BlobStore, *, part_entries: int = 1024):
        if type(part_entries) is not int or not 1 <= part_entries <= 1 << 20:
            raise ValidationError("part_entries must be a positive number")
        self.store, self.part_entries, self.fetched = store, part_entries, 0

    def put(self, matrix: SparseMatrix) -> str:
        if not isinstance(matrix, SparseMatrix) or max(matrix.shape) > 1 << 500:
            raise ValidationError("a SparseMatrix with positions of up to 500 bits is needed")
        wr, wc = (max(1, ((n - 1).bit_length() + 7) // 8) for n in matrix.shape)
        parts = []
        for k in range(0, matrix.nnz, self.part_entries):
            e = matrix.entries[k:k + self.part_entries]
            places = b"".join(i.to_bytes(wr, "little") + j.to_bytes(wc, "little") for i, j, _ in e)
            values = np.array([v for _, _, v in e], "<c16").tobytes()
            parts.append([format(e[0][0], "x"), format(e[-1][0], "x"), len(e), self.store.put(compress(places, "shuffle+zlib", wr + wc)), self.store.put(compress(values, "shuffle+zlib", 8))])
        return self.store.put(_json({"format": "sansqrit-matrix-1", "shape": [format(n, "x") for n in matrix.shape], "nnz": matrix.nnz, "parts": parts}))

    def _head(self, key: str) -> dict[str, Any]:
        try:
            h = json.loads(self.store.get(key, max_bytes=64 << 20))
            if h["format"] != "sansqrit-matrix-1":
                raise ValueError
            h["shape"] = tuple(int(x, 16) for x in h["shape"])
            h["parts"] = [(int(a, 16), int(b, 16), n, p, v) for a, b, n, p, v in h["parts"]]
            if len(h["shape"]) != 2 or not all(1 <= n <= 1 << 500 for n in h["shape"]) or any(type(p[2]) is not int or not 1 <= p[2] <= 1 << 20 for p in h["parts"]) or sum(p[2] for p in h["parts"]) != h["nnz"]:
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            if isinstance(exc, ValidationError):
                raise
            raise SmxError("this is not a stored matrix") from None
        return h

    def _part(self, shape, n: int, places: str, values: str) -> list[tuple[int, int, complex]]:
        wr, wc = (max(1, ((k - 1).bit_length() + 7) // 8) for k in shape)
        self.fetched += 1
        raw = decompress(self.store.get(places), "shuffle+zlib", wr + wc, n * (wr + wc))
        v = np.frombuffer(decompress(self.store.get(values), "shuffle+zlib", 8, n * 16), "<c16")
        w = wr + wc
        return [(int.from_bytes(raw[k * w:k * w + wr], "little"), int.from_bytes(raw[k * w + wr:(k + 1) * w], "little"), complex(v[k])) for k in range(n)]

    def get(self, key: str, *, max_entries: int = 1_000_000) -> SparseMatrix:
        h = self._head(key)
        if h["nnz"] > max_entries:
            raise ResourceLimitExceeded(f"the matrix has {h['nnz']} entries")
        return SparseMatrix(h["shape"], tuple(e for _, _, n, p, v in h["parts"] for e in self._part(h["shape"], n, p, v)))

    def window(self, key: str, first: int, end: int) -> dict[tuple[int, int], complex]:
        """Entries of the rows ``first`` to ``end`` (not included)."""
        h = self._head(key)
        return {(i, j): x for a, b, n, p, v in h["parts"] if a < end and b >= first for i, j, x in self._part(h["shape"], n, p, v) if first <= i < end}

    def missing(self, key: str) -> list[str]:
        """Digests of parts that are absent or damaged."""
        out = []
        for _, _, _, p, v in self._head(key)["parts"]:
            for d in (p, v):
                try:
                    self.store.get(d)
                except ValidationError:
                    out.append(d)
        return out


# ------------------------------------------------------------------ short tokens
_B45 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"
QR_LIMIT = 4296  # letters of the largest QR code (version 40, level L) in its mode for capitals and digits


def base45(data: bytes) -> str:
    """RFC 9285: two bytes become three letters that a QR code stores compactly."""
    out = []
    for k in range(0, len(data) - 1, 2):
        n = data[k] * 256 + data[k + 1]
        out += [_B45[n % 45], _B45[n // 45 % 45], _B45[n // 2025]]
    if len(data) % 2:
        out += [_B45[data[-1] % 45], _B45[data[-1] // 45]]
    return "".join(out)


def unbase45(text: str) -> bytes:
    try:
        d = [_B45.index(c) for c in text]
    except ValueError:
        raise ValidationError("the token contains a letter that is not allowed") from None
    if len(d) % 3 == 1:
        raise ValidationError("the token has a wrong length")
    out = bytearray()
    for k in range(0, len(d), 3):
        n = sum(x * 45 ** i for i, x in enumerate(d[k:k + 3]))
        size = 2 if len(d) - k >= 3 else 1
        if n >= 256 ** size:
            raise ValidationError("the token is malformed")
        out += n.to_bytes(size, "big")
    return bytes(out)


def _recipe(kind: str, args: Mapping[str, Any]) -> SparseMatrix:
    """Structured matrices that need only a few numbers, for any width up to 500 where noted."""
    one = {"X": ((0, 1, 1), (1, 0, 1)), "Y": ((0, 1, -1j), (1, 0, 1j)), "Z": ((0, 0, 1), (1, 1, -1)), "I": ((0, 0, 1), (1, 1, 1))}
    try:
        if kind == "pauli":  # a product of Pauli matrices; the first letter belongs to the highest bit
            word = args["word"]
            if not re.fullmatch(r"[IXYZ]{1,12}", word):
                raise ValueError
            e = [(0, 0, complex(1))]
            for w in word:
                e = [(2 * i + a, 2 * j + b, x * complex(v)) for i, j, x in e for a, b, v in one[w]]
            return SparseMatrix.from_entries((1 << len(word),) * 2, {(i, j): x for i, j, x in e})
        if kind == "phase":  # diagonal exp(2 pi i step k / size)
            n, step = args["size"], args["step"]
            if type(n) is not int or type(step) is not int or not 1 <= n <= 4096:
                raise ValueError
            quarter = {0: 1, 1: 1j, 2: -1, 3: -1j}
            return SparseMatrix.from_entries((n, n), {(k, k): quarter[4 * (step * k % n) // n] if 4 * (step * k % n) % n == 0 else complex(math.cos(2 * math.pi * (step * k % n) / n), math.sin(2 * math.pi * (step * k % n) / n)) for k in range(n)})
        if kind == "shift":  # adds ``by`` to a number below 2**bits; only for chosen columns, since the full matrix may be huge
            bits, by, cols = args["bits"], int(args["by"], 16), [int(c, 16) for c in args["columns"]]
            if type(bits) is not int or not 1 <= bits <= 500 or not cols or len(cols) > 4096 or any(not 0 <= c < 1 << bits for c in cols):
                raise ValueError
            return SparseMatrix.from_entries((1 << bits,) * 2, {((c + by) % (1 << bits), c): 1 for c in cols})
    except (KeyError, TypeError, ValueError):
        pass
    raise ValidationError(f"the recipe {str(kind)[:20]!r} is unknown or has wrong arguments")


def to_token(source: SparseMatrix | Mapping[str, Any] | str, *, store: BlobStore | None = None, limit: int = QR_LIMIT) -> tuple[str, dict[str, int]]:
    """A text of capitals and digits for a QR code, with the bytes it takes in both forms.

    A token never carries a matrix. ``source`` is a recipe such as ``{"kind": "pauli", "word": "XZ"}``; the digest of content in a
    ``BlobStore``, which the reader must have as well; or a matrix, which is saved into ``store`` and referred to by its digest.
    A token that would not fit is refused.
    """
    if isinstance(source, SparseMatrix):
        if store is None:
            raise ValidationError("a token refers to a matrix, it does not carry it; pass the store to save it in")
        body = b"B" + bytes.fromhex(store.put(encode_smx(source, codec="zlib", part_entries=1 << 16)[0]))
    elif isinstance(source, str):
        if not _DIGEST.fullmatch(source):
            raise ValidationError("a digest has 64 hexadecimal digits")
        body = b"B" + bytes.fromhex(source)
    else:
        source = dict(source)
        _recipe(source.get("kind"), source)
        body = b"R" + _json(source)
    text = "SQ1:" + base45(body + hashlib.sha256(body).digest()[:6])
    if len(text) > limit:
        raise ResourceLimitExceeded(f"the token needs {len(text)} letters, more than {limit}; store the matrix and make a token of its digest")
    return text, {"binary_bytes": len(body), "text_bytes": len(text)}


def from_token(text: str, *, store: BlobStore | None = None, limit: int = QR_LIMIT, max_entries: int = 100_000) -> SparseMatrix:
    """The matrix of a token. A digest is looked up in ``store`` only; nothing is fetched from a network."""
    if not isinstance(text, str) or len(text) > limit:
        raise ResourceLimitExceeded(f"a token has at most {limit} letters")
    if not text.startswith("SQ1:"):
        raise ValidationError("this is not a matrix token of a known version")
    data = unbase45(text[4:])
    body, check = data[:-6], data[-6:]
    if len(data) < 8 or hashlib.sha256(body).digest()[:6] != check:
        raise ValidationError("the token is damaged")
    if body[:1] == b"C":
        size = struct.unpack("<I", body[1:5].ljust(4, b"\0"))[0]
        if size > 1 << 20:
            raise ResourceLimitExceeded("the token unpacks to more than 1 MB")
        body = decompress(body[5:], "zlib", 1, size)
    if body[:1] == b"M":
        raise ValidationError("this token carries a matrix inside it, which is no longer accepted; make it again with to_token(matrix, store=...)")
    if body[:1] == b"R":
        try:
            r = json.loads(body[1:])
            return _recipe(r["kind"], r)
        except (ValueError, KeyError, TypeError, RecursionError) as exc:
            if isinstance(exc, ValidationError):
                raise
            raise ValidationError("the token holds no recipe") from None
    if body[:1] == b"B" and len(body) == 33:
        if store is None:
            raise ValidationError("this token names content of a store; pass the store that has it")
        data = store.get(body[1:].hex())
        if data[:4] == b"SMX6":
            return SmxFile(data).read(max_entries=max_entries)
        return MatrixArchive(store).get(body[1:].hex(), max_entries=max_entries)
    raise ValidationError("the token has an unknown kind")


# ------------------------------------------------------------------ parameter sweeps
def encode_sweep(snapshots: Sequence[Any], *, key_every: int = 16, codec: str = "bitshuffle+zlib") -> tuple[bytes, dict[str, Any]]:
    """Store arrays of the same shape without loss. Most are stored as the changed bits against the one before.

    Every ``key_every``-th is complete, so reading one needs at most that many steps. A change is stored only where it is smaller. That helps when many numbers stay the same;
    if a parameter changes all of them, nothing is saved. The report compares with storing each alone, without its header.
    """
    if type(key_every) is not int or not 1 <= key_every <= 1024 or not len(snapshots):
        raise ValidationError("at least one snapshot is needed, and key_every must be 1 to 1024")
    arrays = [np.asarray(s) for s in snapshots]
    kind = arrays[0].dtype
    if kind not in (np.dtype("f8"), np.dtype("c16")) or any(a.dtype != kind or a.shape != arrays[0].shape for a in arrays):
        raise ValidationError("snapshots must be arrays of the same shape with the type float64 or complex128")
    kind = kind.newbyteorder("<")
    raws = [a.astype(kind).tobytes() for a in arrays]
    blobs, index, at, alone = [], [], 0, 0
    for k, raw in enumerate(raws):
        full = compress(raw, codec, 8)
        alone += len(full)
        best, delta = full, 0
        if k % key_every:
            diff = np.bitwise_xor(np.frombuffer(raw, "<u8"), np.frombuffer(raws[k - 1], "<u8")).tobytes()
            changed = compress(diff, codec, 8)
            if len(changed) < len(full):
                best, delta = changed, 1
        blobs.append(best)
        index.append([at, len(best), delta, _sha(raw)])
        at += len(best)
    head = _json({"version": 1, "shape": list(arrays[0].shape), "type": kind.str, "codec": codec, "index": index})
    data = b"SWP1" + struct.pack("<I", len(head)) + hashlib.sha256(head).digest() + head + b"".join(blobs)
    return data, {"snapshots": len(raws), "bytes": len(data), "raw_bytes": sum(map(len, raws)), "header_bytes": len(head) + 40, "bytes_stored_alone": alone, "stored_as_change": sum(e[2] for e in index)}


def read_sweep(data: bytes, k: int, *, max_bytes: int = 256 << 20) -> np.ndarray:
    """Snapshot ``k``, bit by bit as it was stored."""
    if data[:4] != b"SWP1" or len(data) < 40:
        raise SmxError("this is not a stored sweep")
    n = struct.unpack("<I", data[4:8])[0]
    head = data[40:40 + n]
    if hashlib.sha256(head).digest() != data[8:40]:
        raise SmxError("the header was changed or is damaged")
    try:
        h = json.loads(head)
        if h["version"] != 1 or h["type"] not in ("<f8", "<c16"):
            raise SmxError("the version or type is not known to this release")
        index = h["index"]
        whole = lambda x: type(x) is int and x >= 0
        if not isinstance(h["codec"], str) or not isinstance(index, list) or not all(whole(x) for x in h["shape"]) or not all(len(e) == 4 and whole(e[0]) and whole(e[1]) and e[2] in (0, 1) and isinstance(e[3], str) for e in index):
            raise ValueError
    except SmxError:
        raise
    except (ValueError, KeyError, TypeError, RecursionError):
        raise SmxError("the header is malformed") from None
    if type(k) is not int or not 0 <= k < len(index):
        raise ValidationError(f"snapshots are 0 to {len(index) - 1}")
    size = math.prod(h["shape"]) * int(h["type"][2:])
    if size > max_bytes:
        raise ResourceLimitExceeded(f"a snapshot has {size} bytes")
    first = k
    while index[first][2]:
        first -= 1
        if first < 0:
            raise SmxError("the sweep has no complete snapshot")
    raw = b""
    for q in range(first, k + 1):
        at, length, delta, digest = index[q]
        part = decompress(data[40 + n + at:40 + n + at + length], h["codec"], 8, size)
        raw = np.bitwise_xor(np.frombuffer(part, "<u8"), np.frombuffer(raw, "<u8")).tobytes() if delta else part
        if _sha(raw) != digest:
            raise SmxError(f"snapshot {q} was changed or is damaged")
    return np.frombuffer(raw, h["type"]).reshape(h["shape"]).copy()


# ------------------------------------------------------------------ states with a stated loss
def _state(v: Any) -> np.ndarray:
    v = np.asarray(v, dtype=complex)
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all() or abs(np.linalg.norm(v) - 1) > 1e-9:
        raise ValidationError("a normalised state vector is needed")
    return v


def loss_report(exact: Any, approximate: Any) -> dict[str, float]:
    """Fidelity of two normalised states and what follows from it for every measurement.

    ``probability_error`` bounds the change of the probability of any event, so also of sampled counts;
    ``observable_error`` bounds the change of any expected value, per unit of the largest absolute eigenvalue.
    """
    a, b = _state(exact), _state(approximate)
    # Computed from the difference: 1 - |<a|b>|^2 would lose small losses to rounding.
    overlap = np.vdot(a, b)
    turned = b * (np.conj(overlap) / abs(overlap)) if abs(overlap) > 0 else b
    d = float(np.linalg.norm(a - turned)) ** 2
    loss = min(1.0, d - d * d / 4)
    return {"fidelity": 1.0 - loss, "infidelity": loss, "probability_error": math.sqrt(loss), "observable_error": 2 * math.sqrt(loss)}


def shrink_state(state: Any, *, max_infidelity: float, max_probability_error: float = 1.0, max_observable_error: float = 2.0) -> tuple[bytes, dict[str, Any]]:
    """Store a state with rounded amplitudes: the fewest bits per number for which the measured loss is within all limits.

    This is lossy. ``encode_smx`` and ``encode_sweep`` never use it.
    """
    v = _state(state)
    if not 0 < max_infidelity < 1 or max_probability_error <= 0 or max_observable_error <= 0:
        raise ValidationError("limits must be positive, and the infidelity below 1")
    parts = np.concatenate((v.real, v.imag))
    top = float(np.abs(parts).max())
    for bits in range(2, 33):
        scale = (1 << (bits - 1)) - 1
        q = np.rint(parts / top * scale).astype(np.int64)
        try:
            back = _unshrink(q, scale, len(v))
        except ValidationError:
            continue
        r = loss_report(v, back)
        if r["infidelity"] <= max_infidelity and r["probability_error"] <= max_probability_error and r["observable_error"] <= max_observable_error:
            width = 1 if bits <= 8 else 2 if bits <= 16 else 4
            raw = q.astype(f"<i{width}").tobytes()
            body = compress(raw, "bitshuffle+zlib", width)
            head = _json({"version": 1, "length": len(v), "bits": bits, "width": width, "sha256": _sha(body), "loss": r})
            data = b"LSY1" + struct.pack("<I", len(head)) + head + body
            return data, {**r, "bits": bits, "bytes": len(data), "exact_bytes": len(encode_smx(v.reshape(1, -1), part_entries=1 << 20)[0])}
    raise ValidationError("the limits are too strict for rounding; store the state without loss")


def _unshrink(q: np.ndarray, scale: int, n: int) -> np.ndarray:
    a = q.astype(float) / scale
    v = a[:n] + 1j * a[n:]
    norm = np.linalg.norm(v)
    if not norm:
        raise ValidationError("nothing is left of the state")
    return v / norm


def grow_state(data: bytes, *, max_length: int = 1 << 24) -> tuple[np.ndarray, dict[str, float]]:
    """The rounded state, and the loss measured when it was stored."""
    if data[:4] != b"LSY1" or len(data) < 8:
        raise SmxError("this is not a rounded state")
    n = struct.unpack("<I", data[4:8])[0]
    try:
        h = json.loads(data[8:8 + n])
        length, bits, width = h["length"], h["bits"], h["width"]
        if h["version"] != 1 or type(length) is not int or type(bits) is not int or length < 1 or not 2 <= bits <= 32 or width not in (1, 2, 4):
            raise ValueError
    except (ValueError, KeyError, TypeError, RecursionError):
        raise SmxError("the header is malformed") from None
    if length > max_length:
        raise ResourceLimitExceeded(f"the state has {length} amplitudes")
    body = data[8 + n:]
    if _sha(body) != h["sha256"]:
        raise SmxError("the content was changed or is damaged")
    q = np.frombuffer(decompress(body, "bitshuffle+zlib", width, 2 * length * width), f"<i{width}").astype(np.int64)
    return _unshrink(q, (1 << (bits - 1)) - 1, length), h["loss"]


def prune_state(state: Mapping[int, complex], *, max_infidelity: float = 0.0) -> tuple[dict[int, complex], dict[str, Any]]:
    """Drop the smallest amplitudes of a sparse state as long as the lost probability stays within the limit; then normalise.

    Without a limit nothing is dropped. The report has the lost probability, which equals the infidelity, and the size.
    """
    total = math.fsum(abs(x) ** 2 for x in state.values())
    if not 0 <= max_infidelity < 1 or abs(total - 1) > 1e-9:
        raise ValidationError("a normalised state and a limit from 0 to below 1 are needed")
    drop, lost = set(), 0.0
    if max_infidelity:
        for k in sorted(state, key=lambda k: (abs(state[k]), k)):
            p = abs(state[k]) ** 2
            if lost + p > max_infidelity * total or len(drop) == len(state) - 1:
                break
            lost += p
            drop.add(k)
    keep = math.sqrt((total - lost) / total) if drop else 1.0
    out = {k: x / keep for k, x in state.items() if k not in drop}
    return out, {"infidelity": lost / total, "kept": len(out), "dropped": len(drop), "exact": not drop}


# ------------------------------------------------------------------ catalogues and exchange
def _arrow():
    try:
        import pyarrow
        import pyarrow.parquet
    except ImportError:
        raise SolverUnavailableError("Parquet needs pyarrow: pip install 'sansqrit[data]'") from None
    return pyarrow


KEY_BYTES = 63  # 500 bits


def write_parquet(path, matrices: Mapping[str, SparseMatrix]) -> dict[str, int]:
    """One row per entry: name, shape as decimal text, row and column as 63 bytes with the highest first, real and imaginary part.

    In this order of bytes, rows of any width can be compared and filtered. Values keep their bits.
    """
    pa = _arrow()
    key = lambda x: int(x).to_bytes(KEY_BYTES, "big")
    names, shapes, rows, cols, re_, im = [], [], [], [], [], []
    for name, m in matrices.items():
        if max(m.shape) > 1 << 500:
            raise ResourceLimitExceeded("positions may have at most 500 bits")
        for i, j, v in m.entries or ((None, None, None),):
            names.append(name)
            shapes.append(f"{m.shape[0]}x{m.shape[1]}")
            rows.append(None if i is None else key(i))
            cols.append(None if j is None else key(j))
            re_.append(None if v is None else v.real)
            im.append(None if v is None else v.imag)
    table = pa.table({"name": pa.array(names, pa.string()), "shape": pa.array(shapes, pa.string()), "row": pa.array(rows, pa.binary(KEY_BYTES)), "column": pa.array(cols, pa.binary(KEY_BYTES)),
                      "real": pa.array(re_, pa.float64()), "imaginary": pa.array(im, pa.float64())}).replace_schema_metadata({"sansqrit": "entries-1"})
    pa.parquet.write_table(table, path, row_group_size=4096)
    return {"rows": table.num_rows, "bytes": Path(path).stat().st_size}


def read_parquet(path, name: str, *, rows: tuple[int, int] | None = None, max_entries: int = 1_000_000) -> SparseMatrix:
    """One matrix of the file, or only its rows from ``rows[0]`` to ``rows[1]`` (not included). Other row groups are skipped."""
    pa = _arrow()
    f = pa.parquet.ParquetFile(path)
    try:
        if (f.schema_arrow.metadata or {}).get(b"sansqrit") != b"entries-1":
            raise SmxError("this file has no matrix entries of a known version")
    finally:
        f.close()
    where = [("name", "=", name)]
    if rows is not None:
        if not 0 <= rows[0] < rows[1] <= 1 << 500:
            raise ValidationError("rows must be a range within 500 bits")
        where += [("row", ">=", pa.scalar(int(rows[0]).to_bytes(KEY_BYTES, "big"), pa.binary(KEY_BYTES))), ("row", "<=", pa.scalar((int(rows[1]) - 1).to_bytes(KEY_BYTES, "big"), pa.binary(KEY_BYTES)))]
    t = pa.parquet.read_table(path, filters=where)
    if t.num_rows > max_entries:
        raise ResourceLimitExceeded(f"more than {max_entries} entries")
    d = t.to_pydict()
    if not t.num_rows:
        if rows is not None:
            whole = pa.parquet.read_table(path, columns=["shape"], filters=where[:1])
            if whole.num_rows:
                return SparseMatrix(tuple(map(int, whole["shape"][0].as_py().split("x"))), ())
        raise ValidationError(f"there is no matrix {name!r} in the file")
    shape = tuple(map(int, d["shape"][0].split("x")))
    big = lambda b: int.from_bytes(b, "big")
    return SparseMatrix(shape, tuple(sorted(((big(i), big(j), complex(a, b)) for i, j, a, b in zip(d["row"], d["column"], d["real"], d["imaginary"]) if i is not None), key=lambda e: e[:2])))


def export_matrix(matrix: SparseMatrix, path) -> dict[str, Any]:
    """Write ``.npz`` (SciPy) or ``.mtx`` (Matrix Market with 17 digits), then read it back and compare bit by bit.

    A format that cannot hold the matrix exactly is refused: neither stores positions beyond 63 bits.
    """
    import scipy.io
    import scipy.sparse as sp
    path = Path(path)
    if path.suffix not in (".npz", ".mtx"):
        raise ValidationError("the name must end in .npz or .mtx")
    m = matrix.to_scipy("coo")
    if path.suffix == ".npz":
        sp.save_npz(path, m)
    else:
        scipy.io.mmwrite(str(path), m, comment="sansqrit entries, 17 digits", precision=17)
    if import_matrix(path) != matrix:
        path.unlink()
        raise ValidationError(f"{path.suffix} cannot hold this matrix without loss")
    return {"format": path.suffix[1:], "bytes": path.stat().st_size, "exact": True}


def import_matrix(path, *, max_bytes: int = 256 << 20) -> SparseMatrix:
    import scipy.io
    import scipy.sparse as sp
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise ResourceLimitExceeded(f"the file is larger than {max_bytes} bytes")
    if path.suffix not in (".npz", ".mtx"):
        raise ValidationError("the name must end in .npz or .mtx")
    try:
        return SparseMatrix.from_scipy(sp.coo_matrix(sp.load_npz(path) if path.suffix == ".npz" else scipy.io.mmread(str(path))))
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        if isinstance(exc, ValidationError):
            raise
        raise ValidationError(f"the file cannot be read as a matrix: {str(exc)[:200]}") from None


class PlanCache:
    """Results that can be computed again, on disk within a limit of bytes.

    ``get`` returns the stored bytes or computes them with ``build``. Stored is only what is worth it: building must take longer
    than ``min_gain`` times reading; 0 stores everything. When space is needed, the entry that saves the least time per byte goes first. A damaged entry
    is computed again. Threads may share a cache; processes may share the folder. ``depends`` names digests of the inputs: change one and the old result is not used.
    """

    def __init__(self, folder, *, max_bytes: int, min_gain: float = 2.0, clock: Callable[[], float] = time.perf_counter):
        """``folder`` belongs to the cache alone, because it deletes from it."""
        self.store, self.max_bytes, self.min_gain, self.clock = BlobStore(folder, max_bytes=2 * max_bytes), max_bytes, min_gain, clock
        self._index = self.store.folder / "plans.json"
        self._lock = threading.RLock()
        self.stats = {"hits": 0, "built": 0, "stored": 0, "not_worth_it": 0, "not_stored": 0, "evicted": 0, "damaged": 0, "seconds_saved": 0.0}

    def report(self) -> dict[str, float]:
        """Bytes kept, hit rate, and the seconds saved after what storing and reading took."""
        asked = self.stats["hits"] + self.stats["built"]
        return {**self.stats, "bytes": self.store.size(), "hit_rate": self.stats["hits"] / asked if asked else 0.0, "entries": len(self._load())}

    def _load(self) -> dict[str, dict[str, Any]]:
        try:
            d = json.loads(self._index.read_text(encoding="utf-8"))
            number = lambda x: isinstance(x, (int, float)) and x >= 0
            return {k: v for k, v in d.items() if isinstance(v, dict) and _DIGEST.fullmatch(str(v.get("blob"))) and all(number(v.get(n)) for n in ("bytes", "build", "read", "uses"))}
        except (OSError, ValueError, AttributeError, RecursionError):
            return {}  # a lost index only costs time

    def _save(self, index: dict[str, Any]) -> None:
        present = {p.name for p in self.store.files()}
        for k in [k for k, e in index.items() if e["blob"] not in present]:  # removed by another process after we read the index
            del index[k]
        temp = self._index.with_name(f"plans.{os.getpid()}.{threading.get_ident()}.tmp")
        temp.write_bytes(_json(index))
        try:
            os.replace(temp, self._index)
        except PermissionError:  # Windows: another process reads it; this entry is only forgotten
            temp.unlink(missing_ok=True)
        known = {e["blob"] for e in index.values()}
        for p in self.store.files():  # content that another process forgot; without this the folder could grow
            try:
                if p.name not in known and time.time() - p.stat().st_mtime > 60:
                    self.store.remove(p.name)
            except (FileNotFoundError, PermissionError):
                pass

    def get(self, name: str, depends: Iterable[str], build: Callable[[], bytes]) -> bytes:
        key = _sha(_json([name, list(depends)]))
        with self._lock:
            return self._get(key, build)

    def _get(self, key: str, build: Callable[[], bytes]) -> bytes:
        index = self._load()
        e = index.get(key)
        if e:
            t = self.clock()
            try:
                data = self.store.get(e["blob"])
                took = self.clock() - t
                e["uses"] += 1
                e["read"] = took
                self._save(index)
                self.stats["hits"] += 1
                self.stats["seconds_saved"] += e["build"] - took
                return data
            except ValidationError:
                self.stats["damaged"] += 1
                self._drop(index, key)
        t = self.clock()
        data = build()
        took = self.clock() - t
        self.stats["built"] += 1
        if len(data) > self.max_bytes:
            self.stats["not_worth_it"] += 1
            return data
        try:
            blob = self.store.put(data)
            t = self.clock()
            self.store.get(blob)
            read = self.clock() - t
        except (OSError, ValidationError, ResourceLimitExceeded):  # full, or another process removes the same content
            self.stats["not_stored"] += 1
            return data
        new = {"blob": blob, "bytes": len(data), "build": took, "read": read, "uses": 1}
        if self.min_gain > 0 and took <= self.min_gain * read:
            self._remove(index, blob)
            self.stats["not_worth_it"] += 1
            self._save(index)
            return data
        index[key] = new
        worth = lambda k: (index[k]["build"] - index[k]["read"]) * index[k]["uses"] / max(index[k]["bytes"], 1)
        while sum({x["blob"]: x["bytes"] for x in index.values()}.values()) > self.max_bytes:
            self._drop(index, min((k for k in index if k != key), key=worth))
            self.stats["evicted"] += 1
        self._save(index)
        self.stats["stored"] += 1
        return data

    def _drop(self, index: dict[str, Any], key: str) -> None:
        self._remove(index, index.pop(key)["blob"])

    def _remove(self, index: dict[str, Any], blob: str) -> None:
        if not any(x["blob"] == blob for x in index.values()):
            try:
                self.store.remove(blob)
            except PermissionError:  # Windows: in use by another process; a later clean-up removes it
                pass


__all__ = ["BlobStore", "MatrixArchive", "QR_LIMIT", "base45", "unbase45", "to_token", "from_token", "encode_sweep", "read_sweep", "loss_report", "shrink_state", "grow_state", "prune_state", "write_parquet", "read_parquet", "export_matrix", "import_matrix", "PlanCache"]
