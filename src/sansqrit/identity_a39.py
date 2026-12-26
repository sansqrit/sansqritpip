"""Sign-in with the accounts of a company: checks OpenID Connect tokens and turns groups into roles and scopes.

    provider = IdentityProvider("https://login.example.com", audience="sansqrit", keys=fetch_keys("https://login.example.com"),
                                groups={"planners-north": Grant("acme", ("planner",), functions=("logistics.*",), projects=("north",)),
                                        "it-admins":      Grant("acme", ("admin", "auditor"))})
    who = provider.verify(token)            # Identity(tenant='acme', actor='sso.5f1c...', roles=('planner',), scopes=(...))

Only signatures made with RS256 and ES256 are taken, with keys of the configured issuer. The rights come from the group list
given here, never from the token itself, and a group that is not listed gives nothing. A person whose groups lead to more than
one tenant is refused, because it would not be clear for whom they act.

Checking a signature needs no secret, so the arithmetic here is written for clarity and not hardened against timing. This is
the resource side of OpenID Connect: the login page, sessions and passwords stay with the provider.
"""
from __future__ import annotations

import base64
import binascii
import fnmatch
import hashlib
import hmac
import json
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit

from .errors import SecurityError, ValidationError
from .governance_a25 import ROLES, _name, denied

_P = 2 ** 256 - 2 ** 224 + 2 ** 192 + 2 ** 96 - 1
_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
_G = (0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296, 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5)


def _raw(text: str) -> bytes:
    """Strict base64url without padding."""
    if not isinstance(text, str) or "=" in text:
        raise ValueError("not base64url")
    data = base64.b64decode(text.translate(str.maketrans("-_", "+/")) + "=" * (-len(text) % 4), validate=True)
    if base64.urlsafe_b64encode(data).rstrip(b"=").decode() != text:  # a second spelling of the same bytes
        raise ValueError("not base64url")
    return data


# ------------------------------------------------------------------ signatures
def verify_rs256(key: Mapping[str, Any], message: bytes, signature: bytes) -> bool:
    """RSASSA-PKCS1-v1_5 with SHA-256 (RFC 8017), by building the one valid padding and comparing it."""
    n, e = int.from_bytes(_raw(key["n"]), "big"), int.from_bytes(_raw(key["e"]), "big")
    size = (n.bit_length() + 7) // 8
    if not 2048 <= n.bit_length() <= 8192 or not n & 1 or e < 3 or not e & 1 or e.bit_length() > 32 or len(signature) != size:
        return False
    s = int.from_bytes(signature, "big")
    if s >= n:
        return False
    digest = bytes.fromhex("3031300d060960864801650304020105000420") + hashlib.sha256(message).digest()
    return hmac.compare_digest(pow(s, e, n).to_bytes(size, "big"), b"\x00\x01" + b"\xff" * (size - len(digest) - 3) + b"\x00" + digest)


def _double(p):
    """Points are (X, Y, Z) with x = X/Z^2 and y = Y/Z^3, so that no step needs a division; Z = 0 is the point at infinity."""
    x, y, z = p
    d, g = z * z % _P, y * y % _P
    b, a = x * g % _P, 3 * (x - d) * (x + d) % _P  # the curve has a = -3
    x3 = (a * a - 8 * b) % _P
    return x3, (a * (4 * b - x3) - 8 * g * g) % _P, 2 * y * z % _P


def _add(p, q):
    if not p[2] or not q[2]:
        return q if not p[2] else p
    zp, zq = p[2] * p[2] % _P, q[2] * q[2] % _P
    u, s = p[0] * zq % _P, p[1] * zq * q[2] % _P
    h, r = (q[0] * zp - u) % _P, (q[1] * zp * p[2] - s) % _P
    if not h:
        return (1, 1, 0) if r else _double(p)
    h2 = h * h % _P
    h3, v = h * h2 % _P, u * h2 % _P
    x = (r * r - h3 - 2 * v) % _P
    return x, (r * (v - x) - s * h3) % _P, h * p[2] * q[2] % _P


def _sum(j: int, g, k: int, q):
    """j times g plus k times q, with one run over the bits of both."""
    out, table = (1, 1, 0), (None, g, q, _add(g, q))
    for n in reversed(range(max(j.bit_length(), k.bit_length()))):
        out = _double(out)
        if pick := (j >> n & 1) + 2 * (k >> n & 1):
            out = _add(out, table[pick])
    return out


def verify_es256(key: Mapping[str, Any], message: bytes, signature: bytes) -> bool:
    """ECDSA on P-256 with SHA-256 (FIPS 186-5); the signature is r and s with 32 bytes each."""
    x, y = _raw(key["x"]), _raw(key["y"])
    if len(x) != 32 or len(y) != 32 or len(signature) != 64:
        return False
    q = int.from_bytes(x, "big"), int.from_bytes(y, "big")
    r, s = int.from_bytes(signature[:32], "big"), int.from_bytes(signature[32:], "big")
    if not (q[0] < _P and q[1] < _P and (q[1] ** 2 - q[0] ** 3 + 3 * q[0] - _B) % _P == 0 and 0 < r < _N and 0 < s < _N):
        return False
    w = pow(s, -1, _N)
    x, _, z = _sum(int.from_bytes(hashlib.sha256(message).digest(), "big") * w % _N, (*_G, 1), r * w % _N, (*q, 1))
    return z != 0 and x * pow(z * z, -1, _P) % _P % _N == r


_CHECKS = {"RS256": ("RSA", verify_rs256), "ES256": ("EC", verify_es256)}


# ------------------------------------------------------------------ rights
@dataclass(frozen=True)
class Grant:
    """What a group may do. ``functions`` and ``projects`` are patterns such as ``logistics.*``."""

    tenant: str
    roles: tuple[str, ...]
    functions: tuple[str, ...] = ("*",)
    projects: tuple[str, ...] = ("*",)

    def __post_init__(self):
        _name(self.tenant, "a tenant")
        if not self.roles or not set(self.roles) <= set(ROLES) or not self.functions or not self.projects:
            raise ValidationError(f"a grant needs roles from {sorted(ROLES)}, functions and projects")


def allows(scopes: Sequence[tuple[Sequence[str], Sequence[str]]], function: str, project: str) -> bool:
    """Whether one scope covers both the function and the project. Rights of two groups are not mixed."""
    return any(any(fnmatch.fnmatchcase(function, f) for f in fs) and any(fnmatch.fnmatchcase(project, p) for p in ps) for fs, ps in scopes)


@dataclass(frozen=True)
class Identity:
    tenant: str
    actor: str
    roles: tuple[str, ...]
    scopes: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]
    expires: float
    subject: str


def fetch_keys(issuer: str, *, timeout: float = 10.0) -> Callable[[], list[dict[str, Any]]]:
    """A function that loads the public keys of an issuer from its discovery document. Only https, or this computer."""
    def get(url: str) -> Any:
        u = urlsplit(url)
        if u.scheme != "https" and not (u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost", "::1")) or u.username or u.password:
            raise SecurityError("keys are only loaded over https")
        with urllib.request.build_opener(_NoRedirect).open(urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "sansqrit"}), timeout=timeout) as r:
            data = r.read((1 << 20) + 1)
        if len(data) > 1 << 20:
            raise SecurityError("the answer of the issuer is too large")
        return json.loads(data)

    def load() -> list[dict[str, Any]]:
        about = get(issuer.rstrip("/") + "/.well-known/openid-configuration")
        if about.get("issuer") != issuer:
            raise SecurityError("the discovery document belongs to another issuer")
        return get(about["jwks_uri"])["keys"]
    return load


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise SecurityError("the issuer sent a redirect")


class IdentityProvider:
    """Checks the tokens of one issuer for one audience. ``keys`` is a list of JSON web keys or a function that loads it.

    Loaded keys are used for ``key_seconds`` and then loaded again, so a key that the issuer withdraws stops working here too.
    """

    def __init__(self, issuer: str, *, audience: str, keys: Sequence[Mapping[str, Any]] | Callable[[], Sequence[Mapping[str, Any]]], groups: Mapping[str, Grant], groups_claim: str = "groups", leeway: float = 60.0, max_lifetime: float = 86400.0, refresh_seconds: float = 60.0, key_seconds: float = 900.0, clock: Callable[[], float] = time.time):
        if not issuer or not audience or not groups or not 0 <= leeway <= 300:
            raise ValidationError("give an issuer, an audience, at least one group and a leeway of at most 300 seconds")
        self.issuer, self.audience, self.groups, self.groups_claim, self.leeway, self.max_lifetime = issuer, audience, dict(groups), groups_claim, leeway, max_lifetime
        never = -float("inf")
        self._load, self._keys, self._refresh, self._key_seconds, self._clock, self._lock = keys if callable(keys) else None, [] if callable(keys) else [dict(k) for k in keys], refresh_seconds, key_seconds, clock, threading.Lock()
        self._asked, self._loaded, self._why = never, never, "not loaded yet"  # last try, last success, reason of the last failure

    def _key(self, kid: str, kind: str, alg: str) -> Mapping[str, Any] | None:
        def find() -> Mapping[str, Any] | None:
            return next((k for k in self._keys if k.get("kid") == kid and k.get("kty") == kind and k.get("use", "sig") == "sig" and k.get("alg", alg) == alg and (kind != "EC" or k.get("crv") == "P-256")), None)
        if self._load is None:
            return find()
        key = find()
        if key is not None and time.monotonic() - self._loaded < self._key_seconds:
            return key  # does not wait for a load that somebody else has caused with a made-up name
        with self._lock:
            now = time.monotonic()
            old = now - self._loaded >= self._key_seconds
            # an unknown key may be a new one; but made-up names must not make us ask the issuer all the time
            if (old or find() is None) and now - self._asked >= self._refresh:
                self._asked = now
                try:
                    self._keys = [dict(k) for k in self._load()]
                    self._loaded, old = now, False
                except Exception as exc:
                    self._why = exc.message if isinstance(exc, SecurityError) else type(exc).__name__
            if old:  # without an answer of the issuer nobody can say whether a key is still good
                raise SecurityError(f"the keys of the issuer could not be loaded ({self._why})", code="SQ-707")
            return find()

    def claims(self, token: str) -> dict[str, Any]:
        """The checked content of a token."""
        try:
            if not isinstance(token, str) or len(token) > 16384:
                raise ValueError
            head, body, sign = token.split(".")
            header, claims, signature = json.loads(_raw(head)), json.loads(_raw(body)), _raw(sign)
            if not isinstance(header, dict) or not isinstance(claims, dict):
                raise ValueError
        except (ValueError, binascii.Error, RecursionError):
            raise denied("the token is not readable") from None
        alg = header.get("alg")
        if not isinstance(alg, str) or alg not in _CHECKS or "crit" in header or not isinstance(header.get("kid"), str):
            raise denied("the token is not signed in a way that is accepted here")
        kind, verify = _CHECKS[alg]
        key = self._key(header["kid"], kind, alg)
        try:
            good = key is not None and verify(key, f"{head}.{body}".encode(), signature)
        except (KeyError, ValueError, TypeError, binascii.Error):
            good = False
        if not good:
            raise denied("the signature of the token is not valid")
        now, number = self._clock(), lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
        audience = claims.get("aud")
        if claims.get("iss") != self.issuer or self.audience not in (audience if isinstance(audience, list) else [audience]):
            raise denied("the token is meant for another service")
        if not number(claims.get("exp")) or not number(claims.get("iat")) or claims["exp"] - claims["iat"] > self.max_lifetime:
            raise denied("the token has no acceptable lifetime")
        if now >= claims["exp"] + self.leeway or claims["iat"] > now + self.leeway or (claims.get("nbf") is not None and (not number(claims["nbf"]) or claims["nbf"] > now + self.leeway)):
            raise denied("the token has expired or is not valid yet")
        if not isinstance(claims.get("sub"), str) or not claims["sub"]:
            raise denied("the token names nobody")
        return claims

    def verify(self, token: str) -> Identity:
        c = self.claims(token)
        named = c.get(self.groups_claim, [])
        found = [self.groups[g] for g in (named if isinstance(named, list) else [named]) if isinstance(g, str) and g in self.groups]
        if not found:
            raise denied("none of the groups of this person has rights here")
        if len({g.tenant for g in found}) > 1:
            raise denied("the groups of this person belong to more than one tenant")
        return Identity(found[0].tenant, "sso." + hashlib.sha256(f"{self.issuer}\0{c['sub']}".encode()).hexdigest()[:24], tuple(sorted({r for g in found for r in g.roles})),
                        tuple(sorted({(tuple(g.functions), tuple(g.projects)) for g in found if "planner" in g.roles})), float(c["exp"]) + self.leeway, c["sub"])


__all__ = ["Grant", "Identity", "IdentityProvider", "allows", "fetch_keys", "verify_rs256", "verify_es256"]
