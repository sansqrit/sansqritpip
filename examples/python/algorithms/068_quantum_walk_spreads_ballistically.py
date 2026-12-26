"""A quantum walk spreads linearly in time, a random walk only as sqrt(t).

The standard deviation on a line is compared with the classical value sqrt(steps).
"""
import math

from sansqrit.algorithms_a22 import coined_walk

coin = [[2**-0.5, 1j * 2**-0.5], [1j * 2**-0.5, 2**-0.5]]  # symmetric spreading
spread = {t: coined_walk(5, t, start=16, coin=coin, line=True)["standard_deviation"] for t in (5, 10, 15)}

assert spread[15] > 1.8 * math.sqrt(15)
assert abs(spread[15] / spread[10] - 15 / 10) < 0.15
print({t: round(s, 2) for t, s in spread.items()})
