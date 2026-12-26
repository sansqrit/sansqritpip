"""Cooling a server room as cheaply as the temperature limits allow.

The temperature recurrence is replayed from the cooling plan.
"""
import sansqrit as sq

price, load = [5, 1, 1, 8, 8], [3.0, 3.0, 3.0, 3.0, 3.0]
r = sq.run("technology.data_center_cooling", ambient=[30] * 5, unit_price=price, heat_load=load,
           cooling_capacity=[12] * 5, min_temperature=[18] * 5, max_temperature=[27] * 5,
           retention=0.8, cooling_effect=1.0, initial_temperature=24)

temp = 24.0
for cool, seen, q in zip(r.solution["cooling"], r.solution["temperature"], load):
    temp = 0.8 * temp + 0.2 * 30 + q - cool
    assert abs(temp - seen) < 1e-6
    assert 18 - 1e-6 <= temp <= 27 + 1e-6
assert abs(sum(p * c for p, c in zip(price, r.solution["cooling"])) - r.objective) < 1e-6
print([round(c, 2) for c in r.solution["cooling"]])
