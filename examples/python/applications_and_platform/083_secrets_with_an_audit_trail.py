"""Reading a made-up secret through an allow list, with every request logged.

The value never appears when printed, and the log never holds it.
"""
import pickle
from pathlib import Path

import sansqrit as sq
from sansqrit.errors import SecurityError


class Memory:
    def read(self, name, version=None):
        return "made-up-value-123", 2


store = sq.SecretStore(Memory(), "secrets.jsonl", actor="nightly", allow=["jobs/*"])
secret = store.get("jobs/report")
refused = []
for action in (lambda: store.get("admin/root"), lambda: pickle.dumps(secret)):
    try:
        action()
    except SecurityError:
        refused.append(True)
audit = sq.verify_audit("secrets.jsonl", expected_head=store.head)

assert secret.reveal() == "made-up-value-123" and secret.version == 2
assert "made-up" not in f"{secret} {secret!r}"
assert len(refused) == 2
assert audit["outcomes"] == {"read": 1, "not allowed": 1}
assert "made-up" not in Path("secrets.jsonl").read_text(encoding="utf-8")
print(secret, audit["outcomes"])
