"""Secrets from HashiCorp Vault or the operating system's keyring, with an audit trail that can be replayed (GL-081).

    store = SecretStore(VaultKV("https://vault:8200"), "audit.jsonl", actor="nightly", allow=["jobs/*"])
    token = store.get("jobs/ibm")        # prints as Secret(****); token.reveal()["token"] gives the value
    verify_audit("audit.jsonl", expected_head=store.head)      # who asked for what; raises if the file was edited

The log never holds a value. Its hash chain shows edits; keep ``head`` somewhere else to also notice a shortened file.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import FeatureNotAvailableError, SecurityError, ValidationError, VerificationError

__all__ = ["OSKeyring", "Secret", "SecretStore", "VaultKV", "verify_audit"]

_NAME = re.compile(r"[A-Za-z0-9_-]+(?:[./][A-Za-z0-9_-]+)*")
_START = "0" * 64


class Secret:
    """A value that does not show itself when printed, logged, formatted or pickled."""

    def __init__(self, name: str, value: Mapping[str, str] | str, version: int | None = None):
        self.name, self.version, self._value = name, version, value

    def reveal(self):
        return self._value

    def __repr__(self) -> str:
        return f"Secret({self.name!r}, ****)"

    __str__ = __repr__

    def __reduce__(self):
        raise SecurityError("a secret cannot be pickled")


class VaultKV:
    """Version 2 of the key-value engine of HashiCorp Vault (and OpenBao). The token is read from ``VAULT_TOKEN``."""

    def __init__(self, url: str, *, token: str | None = None, mount: str = "secret", namespace: str | None = None, seconds: float = 15.0):
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValidationError("give an http or https address")
        if parts.scheme == "http" and parts.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise SecurityError("the token is sent only over https")
        token = token or os.environ.get("VAULT_TOKEN")
        if not token:
            raise ValidationError("give a token or set VAULT_TOKEN")
        if not _NAME.fullmatch(mount):
            raise ValidationError("the mount is a plain name")
        self._url, self._token, self._mount, self._namespace, self._seconds = url.rstrip("/"), Secret("vault token", token), mount, namespace, seconds

    def read(self, name: str, version: int | None = None) -> tuple[dict[str, str], int]:
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args):  # a redirect could carry the token elsewhere
                return None

        address = f"{self._url}/v1/{self._mount}/data/{name}" + (f"?version={int(version)}" if version is not None else "")
        headers = {"X-Vault-Token": self._token.reveal()}
        if self._namespace:
            headers["X-Vault-Namespace"] = self._namespace
        try:
            with urllib.request.build_opener(NoRedirect).open(urllib.request.Request(address, headers=headers), timeout=self._seconds) as r:
                data = json.loads(r.read(1 << 20))["data"]
        except urllib.error.HTTPError as e:
            if e.code == 403:
                raise SecurityError("Vault refused this token for this secret") from None
            if e.code == 404:
                raise KeyError(name) from None
            raise ValidationError(f"Vault answered with status {e.code}") from None
        except (OSError, ValueError, KeyError) as e:
            raise ValidationError(f"Vault cannot be read: {type(e).__name__}") from None
        return data["data"], data["metadata"]["version"]


class OSKeyring:
    """Windows Credential Manager, macOS Keychain or the Linux secret service, through the package ``keyring``."""

    def __init__(self, service: str):
        try:
            import keyring
        except ImportError:
            raise FeatureNotAvailableError("the system keyring needs the package keyring") from None
        backend = keyring.get_keyring()
        if backend.priority < 1:
            raise FeatureNotAvailableError("this computer has no protected keyring; a plain-text one is not used")
        self._keyring, self._service = keyring, service

    def read(self, name: str, version: int | None = None) -> tuple[str, None]:
        if version is not None:
            raise ValidationError("the system keyring keeps no versions")
        value = self._keyring.get_password(self._service, name)
        if value is None:
            raise KeyError(name)
        return value, None


def _digest(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class SecretStore:
    """Every request, granted or not, is written to the log before the value is handed out."""

    def __init__(self, backend: Any, audit: str | Path, *, actor: str, allow: Sequence[str]):
        if not actor or isinstance(allow, str) or not allow:
            raise ValidationError("name the actor and the patterns of the secrets it may read")
        self._backend, self._audit, self._actor, self._allow = backend, Path(audit), actor, tuple(allow)
        self._seen: tuple[str, str] | None = None  # SHA-256 of the log as last checked, and its last hash
        self.head = self._checked_head()

    def _checked_head(self) -> str:
        """The last hash of a log whose every link holds. A log with the same bytes as last time is not replayed again."""
        if not self._audit.exists():
            return _START
        digest = hashlib.sha256(self._audit.read_bytes()).hexdigest()
        if self._seen is None or self._seen[0] != digest:
            self._seen = (digest, verify_audit(self._audit)["head"])
        return self._seen[1]

    def _log(self, name: str, outcome: str, version: int | None = None) -> None:
        lock = self._audit.with_name(self._audit.name + ".lock")
        for _ in range(500):
            try:
                handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                time.sleep(0.01)
        else:
            raise SecurityError(f"the audit log is locked; remove {lock} if no program is writing")
        try:
            previous = self._checked_head()
            record = {"at": time.time(), "actor": self._actor, "name": name, "version": version, "outcome": outcome, "previous": previous}
            record["hash"] = _digest(record)
            with open(self._audit, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.head = record["hash"]
            self._seen = (hashlib.sha256(self._audit.read_bytes()).hexdigest(), self.head)
        finally:
            os.close(handle)
            os.unlink(lock)

    def get(self, name: str, *, version: int | None = None) -> Secret:
        if not isinstance(name, str) or not _NAME.fullmatch(name) or ".." in name:
            self._log(str(name)[:200], "bad name")
            raise ValidationError("a secret name is made of letters, digits, _ - . and /")
        if not any(fnmatch.fnmatchcase(name, pattern) for pattern in self._allow):
            self._log(name, "not allowed")
            raise SecurityError(f"{self._actor} is not allowed to read {name}")
        try:
            value, got = self._backend.read(name, version)
        except Exception as e:
            self._log(name, f"failed: {type(e).__name__}", version)
            raise
        self._log(name, "read", got)
        return Secret(name, value, got)


def verify_audit(path: str | Path, *, expected_head: str | None = None) -> dict[str, Any]:
    """Replay the log: every link of the chain is recomputed. Returns the entries, counts and the last hash."""
    previous, entries = _START, []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        try:
            record = json.loads(line)
            stated = record.pop("hash")
            linked = record["previous"] == previous and _digest(record) == stated
        except (ValueError, KeyError, TypeError, AttributeError):
            linked = False
        if not linked:
            raise VerificationError(f"the audit log was changed at line {number}")
        previous = stated
        entries.append(record)
    if expected_head is not None and previous != expected_head:
        raise VerificationError("the audit log does not end where expected: lines were removed or added")
    counts: dict[str, int] = {}
    for e in entries:
        counts[e["outcome"]] = counts.get(e["outcome"], 0) + 1
    return {"head": previous, "entries": entries, "outcomes": counts}
