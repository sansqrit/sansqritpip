"""Editing or shortening the secret access log is noticed.

The chain shows edits, and a remembered last hash shows cut-off lines.
"""
from pathlib import Path

import sansqrit as sq
from sansqrit.errors import VerificationError


class Memory:
    def read(self, name, version=None):
        return "x", None


store = sq.SecretStore(Memory(), "log.jsonl", actor="ana", allow=["*"])
for name in ("a", "b", "c"):
    store.get(name)
head = store.head
lines = Path("log.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)

found = []
for name, altered in (("edited", [lines[0], lines[1].replace('"ana"', '"bob"'), lines[2]]),
                      ("removed", [lines[0], lines[2]]), ("cut", lines[:2])):
    Path(name + ".jsonl").write_text("".join(altered), encoding="utf-8", newline="")
    try:
        sq.verify_audit(name + ".jsonl", expected_head=head)
    except VerificationError as exc:
        found.append(exc.message)

assert len(found) == 3
assert "line 2" in found[0] and "line 2" in found[1]
assert "removed or added" in found[2]
assert sq.verify_audit("log.jsonl", expected_head=head)["head"] == head
print("\n".join(found))
