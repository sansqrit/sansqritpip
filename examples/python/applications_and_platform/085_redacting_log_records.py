"""Keeping credentials and private fields out of log output.

A logging filter removes them from messages and dictionaries.
"""
import io
import logging

from sansqrit.governance_a25 import RedactingFilter

out = io.StringIO()
handler = logging.StreamHandler(out)
handler.addFilter(RedactingFilter(["patient_name"]))
log = logging.getLogger("example.redaction")
log.addHandler(handler)
log.propagate = False
try:
    log.warning("login password=hunter2-made-up for ward 4")
    log.warning("header Bearer abcdefgh12345678 sent")
    log.warning("admitted patient_name='Sam Sample' bed=7")
finally:
    log.removeHandler(handler)
text = out.getvalue()
cleaned = RedactingFilter().clean({"user": "u1", "api_key": "k-123", "rows": [3]})

assert "hunter2" not in text and "abcdefgh12345678" not in text and "Sam Sample" not in text
assert "ward 4" in text and "bed=7" in text and text.count("[removed]") == 3
assert cleaned == {"user": "u1", "api_key": "[removed]", "rows": [3]}
print(text.strip())
