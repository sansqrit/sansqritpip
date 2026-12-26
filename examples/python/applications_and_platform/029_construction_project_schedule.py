"""Scheduling building tasks with one crane and fixed order of work.

Start times respect precedence, the latest finish and the crane.
"""
import sansqrit as sq

duration = [2, 3, 2, 1]
horizon = 9
start_cost = [[t * w for t in range(horizon)] for w in (1, 1, 2, 3)]
r = sq.run("construction.project_scheduling", duration=duration, start_cost=start_cost,
           resource_capacity=[[1] * horizon], resource_use=[[1], [1], [1], [1]],
           earliest=[0, 0, 0, 0], latest_finish=[9, 9, 9, 9], precedence=[[0, 1], [0, 2]])

start = r.solution["start_slots"]
busy = [0] * horizon
for s, d in zip(start, duration):
    assert s + d <= horizon
    for t in range(s, s + d):
        busy[t] += 1
assert max(busy) == 1
assert start[1] >= start[0] + 2 and start[2] >= start[0] + 2
print(start)
