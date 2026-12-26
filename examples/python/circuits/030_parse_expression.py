"""Read an angle formula from text without eval.
Only a small arithmetic grammar is accepted, so code injection is refused.
"""
import math
from sansqrit.errors import SansqritError
from sansqrit.quantum.parameters import parse_expression

expr = parse_expression("3*phi - sin(phi)/2")
(phi,) = expr.parameters
assert math.isclose(expr.evaluate({phi: 0.8}), 2.4 - math.sin(0.8) / 2)

try:
    parse_expression("__import__('os').getcwd()")
except (SansqritError, ValueError):
    refused = True
else:
    refused = False
assert refused
print(phi.name, "parsed; unsafe text refused")
