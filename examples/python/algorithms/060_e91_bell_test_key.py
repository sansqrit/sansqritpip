"""Ekert's E91 protocol certifies a key with a Bell inequality.

The CHSH value of the pairs decides how much secret key remains; separable noise gives none.
"""
import math

from sansqrit.qkd_a34 import e91
from sansqrit.links_a34 import werner

good = e91(werner(0.98), 200000, seed=60)
noisy = e91(werner(0.7), 200000, seed=60)

v = (4 * 0.98 - 1) / 3
assert abs(good["chsh"] - 2 * math.sqrt(2) * v) < 0.04
assert good["secret_bits"] > 0
assert noisy["chsh"] < 2.0 and noisy["secret_bits"] == 0
print("CHSH %.3f -> %d secret bits; CHSH %.3f -> none" % (good["chsh"], good["secret_bits"], noisy["chsh"]))
