"""Model cards with the hashes of their data splits, and revocation of artifacts that turned out wrong.

A wrong result is handled differently from an outage: restarting does not help, so the artifact is revoked by its
SHA-256 and every place that loads it refuses it (see docs/RUNBOOK.md).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import SecurityError, ValidationError, VerificationError


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def split_manifest(task: Any, rows: Sequence[Mapping[str, Any]], *, seed: int = 0) -> dict[str, Any]:
    """Which rows went into training, validation and test, as counts and hashes; no row is stored."""
    parts = {name: {"rows": len(index), "sha256": _sha([rows[int(k)] for k in index])} for name, index in task.split(rows, seed=seed).items()}
    return {"seed": seed, "parts": parts, "sha256": _sha(parts)}


class Revocations:
    """An append-only list of artifacts that must not be used any more; each line is chained to the one before."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def entries(self) -> list[dict[str, Any]]:
        previous, out = "0" * 64, []
        if not self.path.exists():
            return out
        for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            try:
                record = json.loads(line)
                stated = record.pop("hash")
                good = record["previous"] == previous and _sha(record) == stated
            except (ValueError, KeyError, TypeError, AttributeError):
                good = False
            if not good:
                raise VerificationError(f"the revocation list was changed at line {number}")
            previous = stated
            out.append({**record, "hash": stated})
        return out

    def add(self, sha256: str, *, kind: str, by: str, reason: str) -> None:
        if len(sha256) != 64 or set(sha256) - set("0123456789abcdef") or not all(x.strip() for x in (kind, by, reason)):
            raise ValidationError("give the SHA-256 of the artifact, its kind, your name and the reason")
        entries = self.entries()
        record = {"sha256": sha256, "kind": kind, "by": by, "reason": reason, "at": time.time(), "previous": entries[-1]["hash"] if entries else "0" * 64}
        record["hash"] = _sha(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    def check(self, artifact: bytes | str) -> None:
        """``artifact`` is the content, or its SHA-256. Raises if it was revoked."""
        digest = hashlib.sha256(artifact).hexdigest() if isinstance(artifact, bytes) else artifact
        for entry in self.entries():
            if entry["sha256"] == digest:
                raise SecurityError(f"this {entry['kind']} was revoked by {entry['by']}: {entry['reason']}")


def model_card(registry: Any, version: str, *, intended_use: str, limits: str, split: Mapping[str, Any],
               revocations: Revocations | None = None) -> dict[str, Any]:
    """What a model in a ``ModelRegistry`` is for, how it was tested and whether it is approved."""
    state = registry.status()
    if version not in state["versions"]:
        raise ValidationError(f"no version {version!r}")
    if not intended_use.strip() or not limits.strip() or "parts" not in split:
        raise ValidationError("a card needs the intended use, the known limits and the split manifest")
    record = state["versions"][version]
    revoked = None
    if revocations is not None:
        try:
            revocations.check(record["sha256"])
        except SecurityError as e:
            revoked = str(e)
    return {"version": version, "sha256": record["sha256"], "added_by": record["by"], "evidence": record["evidence"],
            "approval": "revoked" if revoked else "active" if state["active"] == version else "shadow" if state["shadow"] == version else "not approved",
            "history": [h for h in state["history"] if h["version"] == version], "revoked": revoked,
            "intended_use": intended_use.strip(), "limits": limits.strip(), "split": dict(split)}
