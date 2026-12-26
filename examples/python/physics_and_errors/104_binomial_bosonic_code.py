"""Store a qubit in an oscillator and survive a lost photon.

The smallest binomial code satisfies the correction conditions for one loss but not for two.
"""
from sansqrit.oscillator_codes_a33 import binomial_code, check_code

code = binomial_code(1)
assert code.words.shape == (5, 2)
assert abs(code.words[0, 0] - 2 ** -0.5) < 1e-12 and abs(code.words[4, 0] - 2 ** -0.5) < 1e-12
assert abs(code.words[2, 1] - 1) < 1e-12
assert check_code(code, 1) < 1e-12
assert check_code(code, 2) > 0.1
assert check_code(binomial_code(2), 2) < 1e-12
print("violation for two losses:", round(check_code(code, 2), 3))
