"""Differentiate a parameter expression symbolically.
The derivative of theta*sin(theta) is compared with the product rule.
"""
import math
from sansqrit import Parameter
from sansqrit.quantum import parameters as P

theta = Parameter("theta")
f = theta * P.sin(theta)
df = f.diff(theta)

for x in (0.0, 0.7, 2.1):
    assert math.isclose(df.evaluate({theta: x}), math.sin(x) + x * math.cos(x), abs_tol=1e-12)
print("d/dtheta verified")
