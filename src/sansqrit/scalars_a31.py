"""Two small experiments with a measured answer: tables of scalar results, and ZFP without loss for stored arrays.

    t = ScalarTable(np.multiply, left_values, right_values)
    t.enabled                          # True only if the table was faster on this computer
    t.apply(left_index, right_index)   # the same bits either way

    data = zfp_pack(a)                 # pip install sansqrit[zfp]
    zfp_unpack(data)                   # bit for bit, also for -0.0, NaN and infinities
"""
from __future__ import annotations

import hashlib
import json
import struct
import time
from fractions import Fraction
from typing import Any, Callable, Mapping

import numpy as np

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, ValidationError


def _best(f: Callable[[], Any], repeats: int) -> float:
    out = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        out = min(out, time.perf_counter() - start)
    return out


class ScalarTable:
    """All results of ``function`` for pairs from two short lists. It is used only when a measurement shows that reading is faster.

    ``size`` is the length of the arrays that will be asked for; ``uses`` how often, because filling the table takes time too.
    """

    def __init__(self, function: Callable[[Any, Any], Any], left: Any, right: Any, *, size: int = 10_000, uses: int = 10, max_entries: int = 1 << 16, margin: float = 1.1, repeats: int = 5, seed: int = 0):
        self.function, self.left, self.right = function, np.asarray(left), np.asarray(right)
        if self.left.ndim != 1 or self.right.ndim != 1 or not len(self.left) or not len(self.right) or any(type(x) is not int or x < 1 for x in (size, uses, repeats)) or margin < 1:
            raise ValidationError("two lists of values and positive sizes are needed")
        if len(self.left) * len(self.right) > max_entries:
            raise ResourceLimitExceeded(f"the table would have {len(self.left) * len(self.right)} entries, {max_entries} are allowed")
        start = time.perf_counter()
        table = np.asarray(function(np.repeat(self.left, len(self.right)), np.tile(self.right, len(self.left))))
        if table.shape != (len(self.left) * len(self.right),):
            raise ValidationError("the function must return one value for each pair")
        self._table, self.fill_seconds = table, time.perf_counter() - start
        rng = np.random.default_rng(seed)
        i, j = rng.integers(len(self.left), size=size), rng.integers(len(self.right), size=size)
        self.direct_seconds = _best(lambda: self._direct(i, j), repeats)
        self.enabled = True
        self.table_seconds = _best(lambda: self.apply(i, j), repeats)  # with the checks that every use has
        self.enabled = (self.table_seconds + self.fill_seconds / uses) * margin < self.direct_seconds

    def _direct(self, i, j):
        return self.function(self.left[i], self.right[j])

    def _read(self, i, j):
        return self._table[i * len(self.right) + j]

    def apply(self, i: Any, j: Any) -> np.ndarray:
        i, j = np.asarray(i, np.int64), np.asarray(j, np.int64)
        if i.shape != j.shape or i.size and (i.min() < 0 or j.min() < 0 or i.max() >= len(self.left) or j.max() >= len(self.right)):
            raise ValidationError("positions in the two lists are needed")
        return self._read(i, j) if self.enabled else self._direct(i, j)

    def report(self) -> dict[str, Any]:
        return {"entries": len(self._table), "bytes": self._table.nbytes, "fill_seconds": self.fill_seconds, "direct_seconds": self.direct_seconds, "table_seconds": self.table_seconds, "enabled": self.enabled}


def scalar_study(*, sizes: tuple[int, ...] = (100, 10_000, 300_000), seed: int = 0) -> list[dict[str, Any]]:
    """Products of the numbers in common gates, phases of few angles, and exact fractions, with and without a table."""
    r = 2 ** -.5
    gates = np.array([0, 1, -1, 1j, -1j, r, -r, r * 1j, -r * 1j, (1 + 1j) / 2, (1 - 1j) / 2, np.exp(.25j * np.pi)])
    angles = np.linspace(0, 6, 64)
    exact = np.array([Fraction(a, b) for a in range(1, 9) for b in range(1, 5)], object)
    work: dict[str, tuple[Callable, Any, Any]] = {
        "product of gate entries": (np.multiply, gates, gates),
        "exp(i(a+b))": (lambda a, b: np.exp(1j * (a + b)), angles, angles),
        "matrix entry cos(a)·exp(ib)": (lambda a, b: np.cos(a) * np.exp(1j * b), angles, angles),
        "product of fractions": (np.multiply, exact, exact)}
    out, rng = [], np.random.default_rng(seed)
    for name, (f, a, b) in work.items():
        for size in sizes:
            if a.dtype == object and size > 10_000:
                continue
            t = ScalarTable(f, a, b, size=size)
            i, j = rng.integers(len(a), size=size), rng.integers(len(b), size=size)
            same = np.array_equal(t._read(i, j), t._direct(i, j))
            used = _best(lambda: t.apply(i, j), 5)
            out.append({"workload": name, "size": size, **t.report(), "same_values": bool(same), "used_seconds": used})
    return out


# ------------------------------------------------------------------ ZFP
_MAGIC = b"SQZFP1\0\0"
_KINDS = {"float32": 1, "float64": 1, "complex64": 2, "complex128": 2}


def _zfpy():
    try:
        import zfpy
    except ModuleNotFoundError as exc:
        raise FeatureNotAvailableError("ZFP is not installed; run: pip install sansqrit[zfp]") from exc
    except ImportError as exc:
        raise FeatureNotAvailableError(f"ZFP is installed but cannot be loaded: {exc}") from exc
    return zfpy


def zfp_pack(array: Any) -> bytes:
    """One to four dimensions of real or complex numbers. Real and imaginary parts are stored one after the other as smooth blocks."""
    a = np.asarray(array)
    if a.dtype.name not in _KINDS or not 1 <= a.ndim <= 4 or not a.size:
        raise ValidationError("an array of float or complex numbers with one to four dimensions is needed")
    z = _zfpy()
    parts = [a.real, a.imag] if a.dtype.kind == "c" else [a]
    streams = [z.compress_numpy(np.ascontiguousarray(p), write_header=True) for p in parts]
    head = json.dumps({"dtype": a.dtype.name, "shape": list(a.shape), "lengths": [len(s) for s in streams]}, separators=(",", ":")).encode()
    body = struct.pack("<I", len(head)) + head + b"".join(streams)
    return _MAGIC + hashlib.sha256(body).digest() + body


def zfp_unpack(data: bytes, *, max_bytes: int = 1 << 30) -> np.ndarray:
    """The array again. Damage is found by a checksum before the ZFP library reads anything; use only data from a source you trust."""
    data = bytes(data)
    if data[:8] != _MAGIC or len(data) < 44 or hashlib.sha256(data[40:]).digest() != data[8:40]:
        raise ValidationError("this is not ZFP data of this package, or it is damaged")
    try:
        n = struct.unpack("<I", data[40:44])[0]
        head = json.loads(data[44:44 + n])
        kind, shape, lengths = head["dtype"], tuple(head["shape"]), head["lengths"]
        if kind not in _KINDS or len(lengths) != _KINDS[kind] or not 1 <= len(shape) <= 4 or any(type(x) is not int or x < 1 for x in (*shape, *lengths)) or 44 + n + sum(lengths) != len(data):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError("the ZFP header is not valid") from exc
    out_type = np.dtype(kind)
    size = out_type.itemsize
    for x in shape:
        size *= x
    if size > max_bytes:
        raise ResourceLimitExceeded(f"the array needs {size:,} bytes, {max_bytes:,} are allowed")
    z, at, parts = _zfpy(), 44 + n, []
    for k in lengths:
        parts.append(np.asarray(z.decompress_numpy(data[at:at + k])))
        at += k
    if any(p.shape != shape for p in parts):
        raise ValidationError("the ZFP data has another shape than its header")
    if len(parts) == 1:
        return parts[0].astype(out_type, copy=False)
    out = np.empty(shape, out_type)
    out.real, out.imag = parts
    return out


def zfp_families(*, seed: int = 0) -> dict[str, np.ndarray]:
    """Arrays that this package stores: states, gate tables, tensors, samples of smooth functions."""
    from .quantum.circuit_ir import CircuitIR, qft_circuit
    rng = np.random.default_rng(seed)
    c = CircuitIR(16)
    for q in range(16):
        c.append("Ry", [q], [.3 + q / 10])
    product_state = c.statevector()
    for q in range(15):
        c.append("CNOT", [q, q + 1])
        c.append("Rx", [q], [float(rng.uniform(0, 3))])
    x = np.linspace(0, 1, 256)
    noise = rng.normal(size=1 << 16) + 1j * rng.normal(size=1 << 16)
    return {"product state, 16 qubits": product_state, "entangled state, 16 qubits": c.statevector(), "random state, 16 qubits": noise / np.linalg.norm(noise), "Fourier matrix, 8 qubits": qft_circuit(8).unitary_matrix(),
            "smooth surface, 256 × 256": np.sin(3 * x)[:, None] * np.exp(-x)[None], "probabilities, 16 qubits": np.abs(c.statevector()) ** 2, "angles of a sweep": np.cumsum(rng.normal(size=(512, 24)), 0) / 50}


def zfp_study(families: Mapping[str, np.ndarray] | None = None) -> list[dict[str, Any]]:
    """Size and speed of ZFP without loss for each family, next to zlib with and without sorting the bytes by their weight."""
    import zlib
    rows = []

    def shuffled(a):
        return zlib.compress(np.frombuffer(a.tobytes(), np.uint8).reshape(-1, a.real.dtype.itemsize).T.tobytes(), 6)

    def restored(b, a):
        return np.frombuffer(np.frombuffer(zlib.decompress(b), np.uint8).reshape(a.real.dtype.itemsize, -1).T.tobytes(), a.dtype).reshape(a.shape)
    codecs: dict[str, tuple[Callable, Callable]] = {
        "ZFP": (zfp_pack, lambda b, a: zfp_unpack(b)), "zlib": (lambda a: zlib.compress(a.tobytes(), 6), lambda b, a: np.frombuffer(zlib.decompress(b), a.dtype).reshape(a.shape)), "bytes sorted, zlib": (shuffled, restored)}
    for name, a in (families or zfp_families()).items():
        a = np.ascontiguousarray(a)
        for codec, (pack, unpack) in codecs.items():
            data = pack(a)
            back = unpack(data, a)
            rows.append({"family": name, "codec": codec, "bytes": a.nbytes, "packed": len(data), "ratio": a.nbytes / len(data), "overhead_bytes": 44 + struct.unpack("<I", data[40:44])[0] if codec == "ZFP" else 0,
                         "pack_mb_per_second": a.nbytes / 1e6 / _best(lambda: pack(a), 3), "unpack_mb_per_second": a.nbytes / 1e6 / _best(lambda: unpack(data, a), 3), "same_bits": back.tobytes() == a.tobytes() and back.dtype == a.dtype})
    return rows


__all__ = ["ScalarTable", "scalar_study", "zfp_pack", "zfp_unpack", "zfp_families", "zfp_study"]
