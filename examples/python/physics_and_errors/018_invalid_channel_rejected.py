"""The density engine refuses operators that do not preserve probability.

Kraus operators must satisfy sum K^dagger K = I; anything else raises a typed error.
"""
from sansqrit.density import DensityMatrixEngine
from sansqrit.errors import ValidationError

engine = DensityMatrixEngine(1)
half = (0.5, 0, 0, 0.5)
try:
    engine.apply_kraus(0, [half], "shrink")
except ValidationError as error:
    message = str(error)
else:
    raise AssertionError("a trace-decreasing map was accepted")
assert abs(engine.trace() - 1) < 1e-12
print("refused:", message)
