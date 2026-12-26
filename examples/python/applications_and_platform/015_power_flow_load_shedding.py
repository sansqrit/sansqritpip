"""Power flow when demand is larger than generation.

With shedding allowed, the unserved megawatts are reported, not hidden.
"""
import sansqrit as sq

r = sq.run("energy.optimal_power_flow", buses=2, lines=[(1, 2, 0.2, 500)],
           generators=[{"bus": 1, "pmin": 0, "pmax": 80, "cost": 20}],
           loads={2: 110}, allow_load_shedding=True, value_of_lost_load=1000)

total_shed = r.solution["load_shed_mw"]
generated = sum(r.solution["dispatch"].values())
assert abs(generated - 80) < 1e-6
assert abs(total_shed - 30) < 1e-6
assert abs(generated + total_shed - 110) < 1e-6
print("shed", total_shed, "MW")
