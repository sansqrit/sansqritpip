"""Signing a job message and keeping file access inside one folder.

A changed message fails the check, and paths cannot climb out.
"""
from sansqrit.errors import SecurityError
from sansqrit.security import new_token, safe_path, sign, verify

token = new_token()
body = b'{"job": "count-stock", "site": 3}'
signature = sign(token, body)

assert verify(token, body, signature)
assert not verify(token, body.replace(b"3", b"4"), signature)
assert not verify(new_token(), body, signature)
assert not verify(token, body, None)

inside = safe_path("reports/week.csv", write=True)
escapes = []
for path in ("../elsewhere.txt", "reports/../../x"):
    try:
        safe_path(path)
    except SecurityError as exc:
        escapes.append(exc.code)
assert inside.parent.is_dir() and inside.name == "week.csv"
assert escapes == ["SQ-702", "SQ-702"]
print("signature ok, escapes refused:", escapes)
