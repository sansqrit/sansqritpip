"""Giving factory tasks to robots that cannot all do everything.

The cost is compared with every allowed assignment.
"""
import itertools

import sansqrit as sq

cost = [[4, 3, 6, 2], [2, 7, 4, 9], [8, 5, 1, 6]]  # robot x task
allowed = [[1, 1, 1, 0], [0, 1, 1, 1], [1, 1, 0, 1]]
limit = [2, 1, 2]
r = sq.run("manufacturing.robot_task_assignment", costs=cost, task_load=[1, 1, 1, 1],
           worker_capacity=limit, allowed=allowed)

X = r.solution["assignment"]
robot_of = [[X[w][t] for w in range(3)].index(1) for t in range(4)]
assert all(sum(X[w][t] for w in range(3)) == 1 for t in range(4))
assert all(allowed[w][t] for t, w in enumerate(robot_of))
assert all(robot_of.count(w) <= limit[w] for w in range(3))
best = min(sum(cost[w][t] for t, w in enumerate(p)) for p in itertools.product(range(3), repeat=4)
           if all(allowed[w][t] for t, w in enumerate(p)) and all(p.count(w) <= limit[w] for w in range(3)))
assert sum(cost[w][t] for t, w in enumerate(robot_of)) == best
print(robot_of, best)
