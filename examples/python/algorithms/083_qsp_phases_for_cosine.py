"""Find quantum signal processing phases for a function.

Phases for an even polynomial approximating 0.5 cos(3x) are solved and their response is verified.
"""
import numpy as np
from numpy.polynomial import chebyshev

from sansqrit.algorithms_a22 import chebyshev_coefficients, qsp_phases
from sansqrit.quantum.algorithms_a7 import qsp_response

c = chebyshev_coefficients(lambda x: 0.5 * np.cos(3 * x), 10, parity=0)
found = qsp_phases(c)
x = np.linspace(-1, 1, 41)
response = qsp_response(x, found["phases"])["response"]

assert np.allclose(response.imag, chebyshev.chebval(x, c))
assert np.max(np.abs(response.imag - 0.5 * np.cos(3 * x))) < 1e-5
print("degree", found["degree"], "residual %.1e" % found["residual"])
