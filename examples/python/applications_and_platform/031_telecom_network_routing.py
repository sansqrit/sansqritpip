"""Sending two traffic demands over links with limited capacity.

Flow is conserved at every node and no link is overloaded.
"""
import numpy as np
import sansqrit as sq

edges = [[0, 1], [1, 3], [0, 2], [2, 3], [1, 2]]
capacity, cost = [6, 6, 10, 10, 3], [1, 1, 3, 3, 1]
demands = [[0, 3, 8], [1, 2, 2]]
r = sq.run("telecom.network_routing", nodes=4, edges=edges, capacity=capacity,
           edge_cost=cost, commodities=demands)

flows = np.array(r.solution["flows"])
for (src, dst, amount), f in zip(demands, flows):
    net = np.zeros(4)
    for (a, b), v in zip(edges, f):
        net[a] += v
        net[b] -= v
    want = np.zeros(4)
    want[src], want[dst] = amount, -amount
    assert np.allclose(net, want)
assert np.all(flows.sum(axis=0) <= np.array(capacity) + 1e-6)
assert abs((flows @ np.array(cost)).sum() - r.objective) < 1e-6
print(flows.sum(axis=0).tolist(), r.objective)
