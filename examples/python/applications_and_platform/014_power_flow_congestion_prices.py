"""DC optimal power flow with a congested line.

A full line separates the prices at its two ends.
"""
import sansqrit as sq

r = sq.run("energy.optimal_power_flow", buses=2, lines=[(1, 2, 0.1, 40)],
           generators=[{"bus": 1, "pmin": 0, "pmax": 200, "cost": 10},
                       {"bus": 2, "pmin": 0, "pmax": 200, "cost": 30}],
           loads={2: 100})

dispatch = sorted(r.solution["dispatch"].values())
assert dispatch == [40.0, 60.0]
assert abs(r.objective - (40 * 10 + 60 * 30)) < 1e-6
prices = {str(k): v for k, v in r.solution["lmp"].items()}
assert abs(prices["1"] - 10) < 1e-6 and abs(prices["2"] - 30) < 1e-6
print(r.solution["dispatch"], prices)
