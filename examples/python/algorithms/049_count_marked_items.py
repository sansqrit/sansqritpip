"""Count marked items with a certified integer answer.

The amplitude interval is narrowed until it contains only one whole number of items.
"""
from sansqrit.algorithms_a22 import count_marked

primes = [x for x in range(32) if x > 1 and all(x % d for d in range(2, x))]
result = count_marked(5, primes, seed=49)

assert result["count"] == len(primes) == 11
low, high = result["count_interval"]
assert low <= 11 <= high and high - low < 1
print("primes below 32:", result["count"])
