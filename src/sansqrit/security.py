"""Security policies for the package (gaps G-29, G-30, G-07; register CMP-022, V2-171, API-038).

* Workspace path allow-list for .sq file helpers and artifact writes (G-30).
  Paths must resolve inside the workspace root (``SANSQRIT_WORKSPACE`` or the
  current working directory). Set ``SANSQRIT_SANDBOX=1`` to disable file I/O
  entirely for untrusted .sq programs.
* Shared-token HMAC authentication and payload size limits for the TCP
  distributed worker (G-29); see :mod:`sansqrit.cluster`.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path

from .errors import SecurityError

MAX_WORKER_PAYLOAD_BYTES = int(os.environ.get("SANSQRIT_MAX_PAYLOAD", 64 * 1024 * 1024))


def gunzip(data: bytes, max_bytes: int) -> bytes:
    """Unpack gzip data, but never more than ``max_bytes``: a small message can otherwise expand to gigabytes."""
    import zlib

    from .errors import ResourceLimitExceeded, ValidationError
    d = zlib.decompressobj(31)
    try:
        out = d.decompress(data, max_bytes + 1)
    except zlib.error as exc:
        raise ValidationError(f"the compressed data is damaged ({exc})") from None
    if len(out) > max_bytes:
        raise ResourceLimitExceeded(f"the data unpacks to more than {max_bytes} bytes")
    if not d.eof or d.unused_data:
        raise ValidationError("the compressed data is cut off or has extra content")
    return out


def workspace_root() -> Path:
    root = os.environ.get("SANSQRIT_WORKSPACE")
    return Path(root).expanduser().resolve() if root else Path.cwd().resolve()


def sandboxed() -> bool:
    return os.environ.get("SANSQRIT_SANDBOX", "").lower() in {"1", "true", "yes"}


def safe_path(path: str | os.PathLike, *, write: bool = False, root: Path | None = None) -> Path:
    """Resolve ``path`` and refuse anything outside the workspace root (no ``..`` escapes, no symlink escapes)."""
    if sandboxed():
        raise SecurityError("file access is disabled in sandbox mode (SANSQRIT_SANDBOX=1)", code="SQ-701")
    base = (root or workspace_root()).resolve()
    p = Path(path).expanduser()
    full = (p if p.is_absolute() else base / p).resolve()
    try:
        full.relative_to(base)
    except ValueError:
        raise SecurityError(f"path {str(path)!r} resolves outside the workspace {str(base)!r}", code="SQ-702",
                            details={"path": str(full), "workspace": str(base)}) from None
    if write:
        full.parent.mkdir(parents=True, exist_ok=True)
    return full


def new_token(nbytes: int = 32) -> str:
    """Random worker token (share it out of band; never put it in job payloads)."""
    return secrets.token_hex(nbytes)


def sign(token: str, body: bytes) -> str:
    return hmac.new(token.encode("utf-8"), body, hashlib.sha256).hexdigest()


def verify(token: str, body: bytes, signature: str | None) -> bool:
    if not signature:
        return False
    return hmac.compare_digest(sign(token, body), signature)


def is_loopback(host: str) -> bool:
    return host in {"127.0.0.1", "localhost", "::1"}
