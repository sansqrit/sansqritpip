"""Charging a battery when power is cheap and discharging when it is dear.

The state of charge is replayed with the round-trip losses.
"""
import sansqrit as sq

price = [20, 10, 50, 40, 15, 60]
r = sq.run("energy.storage_dispatch", prices=price, capacity=10, power_limit=4,
           initial_energy=2, efficiency=0.9)

charge, discharge, energy = (r.solution[k] for k in ("charge", "discharge", "energy"))
level = 2.0
for c, d, e in zip(charge, discharge, energy):
    assert min(c, d) < 1e-6  # never both at once
    level += 0.9 * c - d / 0.9
    assert abs(level - e) < 1e-6 and -1e-6 <= level <= 10 + 1e-6
assert abs(level - 2.0) < 1e-6  # ends where it began
profit = sum(p * (d - c) for p, c, d in zip(price, charge, discharge))
assert abs(profit - r.objective) < 1e-6 and profit > 0
print(round(profit, 2))
