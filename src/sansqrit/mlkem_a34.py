"""ML-KEM (FIPS 203): agreeing on a key in a way that known quantum algorithms do not break.

    keys = keygen(); shared, message = encapsulate(keys.public); shared == decapsulate(keys.secret, message)

This is a reference for study, comparison with QKD and tests of other programs. It follows the standard, but its running time depends on secret values, so it
must not protect real data: use a reviewed library for that. It also says nothing about who sent the message; that needs a signature.
"""
from __future__ import annotations

import hmac
import os
from dataclasses import dataclass, field
from hashlib import sha3_256, sha3_512, shake_128, shake_256

import numpy as np

from .errors import ValidationError

Q, N = 3329, 256
#: name: (k, eta1, eta2, du, dv)
SETS = {"ML-KEM-512": (2, 3, 2, 10, 4), "ML-KEM-768": (3, 2, 2, 10, 4), "ML-KEM-1024": (4, 2, 2, 11, 5)}
_REVERSED = [int(format(i, "07b")[::-1], 2) for i in range(128)]
_ZETA = np.array([pow(17, r, Q) for r in _REVERSED])
_GAMMA = np.array([pow(17, 2 * r + 1, Q) for r in _REVERSED])


def _pack(values: np.ndarray, bits: int) -> bytes:
    v = np.asarray(values).reshape(-1)
    return np.packbits(((v[:, None] >> np.arange(bits)) & 1).astype(np.uint8), bitorder="little").tobytes()


def _unpack(data: bytes, bits: int) -> np.ndarray:
    b = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little").reshape(-1, bits).astype(np.int64)
    return (b << np.arange(bits)).sum(axis=1).reshape(-1, N)


def _compress(x: np.ndarray, d: int) -> np.ndarray:
    return ((x << (d + 1)) + Q) // (2 * Q) % (1 << d)


def _decompress(y: np.ndarray, d: int) -> np.ndarray:
    return (y * 2 * Q + (1 << d)) >> (d + 1)


def _ntt(f: np.ndarray) -> np.ndarray:
    f, i, length = f.copy() % Q, 1, 128
    while length >= 2:
        for start in range(0, N, 2 * length):
            t = _ZETA[i] * f[..., start + length:start + 2 * length] % Q
            f[..., start + length:start + 2 * length] = (f[..., start:start + length] - t) % Q
            f[..., start:start + length] = (f[..., start:start + length] + t) % Q
            i += 1
        length //= 2
    return f


def _back(f: np.ndarray) -> np.ndarray:
    f, i, length = f.copy(), 127, 2
    while length <= 128:
        for start in range(0, N, 2 * length):
            t = f[..., start:start + length].copy()
            f[..., start:start + length] = (t + f[..., start + length:start + 2 * length]) % Q
            f[..., start + length:start + 2 * length] = _ZETA[i] * (f[..., start + length:start + 2 * length] - t) % Q
            i -= 1
        length *= 2
    return f * 3303 % Q


def _times(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a0, a1, b0, b1 = a[..., ::2], a[..., 1::2], b[..., ::2], b[..., 1::2]
    out = np.empty(np.broadcast(a, b).shape, np.int64)
    out[..., ::2] = (a0 * b0 + a1 * b1 % Q * _GAMMA) % Q
    out[..., 1::2] = (a0 * b1 + a1 * b0) % Q
    return out


def _uniform(seed: bytes) -> np.ndarray:
    size = 840
    while True:
        d = np.frombuffer(shake_128(seed).digest(size), np.uint8).astype(np.int64).reshape(-1, 3)
        v = np.stack([d[:, 0] + 256 * (d[:, 1] % 16), d[:, 1] // 16 + 16 * d[:, 2]], axis=1).reshape(-1)
        v = v[v < Q]
        if len(v) >= N:
            return v[:N]
        size += 168 * 3


def _small(eta: int, secret: bytes, number: int) -> np.ndarray:
    b = np.unpackbits(np.frombuffer(shake_256(secret + bytes([number])).digest(64 * eta), np.uint8), bitorder="little").astype(np.int64).reshape(N, 2, eta).sum(axis=2)
    return (b[:, 0] - b[:, 1]) % Q


def _matrix(rho: bytes, k: int) -> np.ndarray:
    return np.array([[_uniform(rho + bytes([j, i])) for j in range(k)] for i in range(k)])


def _set(name: str) -> tuple[int, int, int, int, int]:
    if name not in SETS:
        raise ValidationError(f"unknown parameter set {name!r}; use {', '.join(SETS)}")
    return SETS[name]


def _by_size(data: bytes, size, what: str) -> str:
    for name in SETS:
        if isinstance(data, (bytes, bytearray)) and len(data) == size(SETS[name]):
            return name
    raise ValidationError(f"this is not {what}: the length is wrong")


@dataclass(frozen=True)
class KeyPair:
    public: bytes
    secret: bytes = field(repr=False)
    name: str = "ML-KEM-768"


def keygen(name: str = "ML-KEM-768", *, seed: bytes | None = None) -> KeyPair:
    """A new pair of keys. ``seed`` (64 bytes, d and z of the standard) repeats a pair and is for tests only."""
    k, eta, *_ = _set(name)
    seed = os.urandom(64) if seed is None else bytes(seed)
    if len(seed) != 64:
        raise ValidationError("the seed has 64 bytes")
    g = sha3_512(seed[:32] + bytes([k])).digest()
    rho, sigma = g[:32], g[32:]
    s, e = (_ntt(np.array([_small(eta, sigma, n + i) for i in range(k)])) for n in (0, k))
    t = (_times(_matrix(rho, k), s[None]).sum(axis=1) + e) % Q
    public = _pack(t, 12) + rho
    return KeyPair(public, _pack(s, 12) + public + sha3_256(public).digest() + seed[32:], name)


def _encrypt(name: str, public: bytes, m: bytes, r: bytes) -> bytes:
    k, eta1, eta2, du, dv = SETS[name]
    t, a = _unpack(public[:-32], 12), _matrix(public[-32:], k)
    y = _ntt(np.array([_small(eta1, r, i) for i in range(k)]))
    e1, e2 = np.array([_small(eta2, r, k + i) for i in range(k)]), _small(eta2, r, 2 * k)
    u = (_back(_times(a.transpose(1, 0, 2), y[None]).sum(axis=1) % Q) + e1) % Q
    v = (_back(_times(t, y).sum(axis=0) % Q) + e2 + _decompress(_unpack(m, 1)[0], 1)) % Q
    return _pack(_compress(u, du), du) + _pack(_compress(v, dv), dv)


def encapsulate(public: bytes, *, randomness: bytes | None = None) -> tuple[bytes, bytes]:
    """The shared key and the message for the owner of ``public``. ``randomness`` (32 bytes) is for tests only."""
    name = _by_size(public, lambda s: 384 * s[0] + 32, "a public key")
    if _pack(_unpack(public[:-32], 12) % Q, 12) != public[:-32]:
        raise ValidationError("the public key contains numbers that are too large")
    m = os.urandom(32) if randomness is None else bytes(randomness)
    if len(m) != 32:
        raise ValidationError("the randomness has 32 bytes")
    g = sha3_512(m + sha3_256(public).digest()).digest()
    return g[:32], _encrypt(name, public, m, g[32:])


def decapsulate(secret: bytes, message: bytes) -> bytes:
    """The shared key. A changed message gives a different, random-looking key and no error, as the standard demands."""
    name = _by_size(secret, lambda s: 768 * s[0] + 96, "a secret key")
    k, _, _, du, dv = SETS[name]
    if not isinstance(message, (bytes, bytearray)) or len(message) != 32 * (du * k + dv):
        raise ValidationError(f"a message of {name} has {32 * (du * k + dv)} bytes")
    own, public, digest, z = secret[:384 * k], secret[384 * k:768 * k + 32], secret[768 * k + 32:768 * k + 64], secret[-32:]
    if sha3_256(public).digest() != digest:
        raise ValidationError("the secret key is damaged")
    u, v = _decompress(_unpack(message[:32 * du * k], du), du), _decompress(_unpack(message[32 * du * k:], dv)[0], dv)
    w = (v - _back(_times(_unpack(own, 12), _ntt(u)).sum(axis=0) % Q)) % Q
    m = _pack(_compress(w, 1), 1)
    g = sha3_512(m + digest).digest()
    good = hmac.compare_digest(bytes(message), _encrypt(name, public, m, g[32:]))
    return g[:32] if good else shake_256(z + bytes(message)).digest(32)


def sizes(name: str = "ML-KEM-768") -> dict[str, int]:
    """Bytes that are stored and sent."""
    k, _, _, du, dv = _set(name)
    return {"public": 384 * k + 32, "secret": 768 * k + 96, "message": 32 * (du * k + dv), "shared": 32}


def exchange(delay: float, bits_per_second: float, name: str = "ML-KEM-768") -> dict[str, float]:
    """Cost of one shared key over a classical link: the public key goes one way, the message comes back. Computing time is not included."""
    if not delay >= 0 or not bits_per_second > 0:
        raise ValidationError("a delay from 0 and a positive speed are needed")
    s = sizes(name)
    sent = s["public"] + s["message"]
    return {"bytes": sent, "seconds": 2 * delay + 8 * sent / bits_per_second, "messages": 2}


__all__ = ["SETS", "KeyPair", "keygen", "encapsulate", "decapsulate", "sizes", "exchange"]
