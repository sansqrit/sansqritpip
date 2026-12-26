"""Planning production batches with a setup cost and storage.

The inventory balance and the total cost are recomputed month by month.
"""
import sansqrit as sq

demand, unit, hold, setup = [20, 35, 0, 50], [3, 3, 4, 4], [1, 1, 1, 1], [60, 60, 60, 60]
r = sq.run("manufacturing.production_lot_sizing", demand=demand, unit_cost=unit,
           holding_cost=hold, capacity=[80] * 4, setup_cost=setup, initial_inventory=5)

made, stock, on = (r.solution[k] for k in ("production", "inventory", "setup"))
level = 5.0
for t in range(4):
    level += made[t] - demand[t]
    assert abs(level - stock[t]) < 1e-6 and level >= -1e-6
    assert made[t] <= 80 * on[t] + 1e-6
cost = sum(u * p + h * s + f * y for u, p, h, s, f, y in zip(unit, made, hold, stock, setup, on))
assert abs(cost - r.objective) < 1e-6
print(made, cost)
