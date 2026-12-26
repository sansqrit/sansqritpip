"""An artifact found to be wrong is revoked by its hash.

Every later check refuses it, and the card of a model says so.
"""
import hashlib

import sansqrit as sq
from sansqrit.errors import SecurityError

good, bad = b"model weights v1", b"model weights v2"
revoked = sq.Revocations("revoked.jsonl")
revoked.check(bad)
revoked.add(hashlib.sha256(bad).hexdigest(), kind="model", by="ana", reason="wrong labels in training")

refused = []
for artifact in (bad, hashlib.sha256(bad).hexdigest()):
    try:
        sq.Revocations("revoked.jsonl").check(artifact)
    except SecurityError as exc:
        refused.append(exc.message)
revoked.check(good)


class Registry:
    def status(self):
        return {"versions": {"v2": {"sha256": hashlib.sha256(bad).hexdigest(), "by": "bo",
                                    "evidence": "made up"}}, "active": "v2", "shadow": None, "history": []}


card = sq.model_card(Registry(), "v2", intended_use="demonstration of forecasting only",
                     limits="made up data, not for any decision",
                     split={"sha256": "0" * 64, "parts": {}}, revocations=revoked)
assert len(refused) == 2 and len(revoked.entries()) == 1
assert card["approval"] == "revoked" and "wrong labels" in card["revoked"]
print(refused[0])
