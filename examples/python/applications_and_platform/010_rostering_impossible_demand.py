"""A roster that cannot be filled is refused with a typed error.

Two people cannot cover three posts, and the error says it is infeasible.
"""
import sansqrit as sq
from sansqrit.errors import InfeasibleProblemError

try:
    sq.run("health.staff_rostering", staff=["jan", "kim"], days=1, shifts=["day"], demand=3)
except InfeasibleProblemError as exc:
    info = exc.to_dict()
else:
    raise AssertionError("an impossible roster was accepted")

assert info["code"] == "SQ-500"
assert info["remediation"]
print(info["message"])
