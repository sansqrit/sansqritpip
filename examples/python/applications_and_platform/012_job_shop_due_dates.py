"""Scheduling one machine against due dates.

Total tardiness is recomputed and compared with every possible order.
"""
import itertools

import sansqrit as sq

lengths = {"job0": 6, "job1": 2, "job2": 3}
due = {"job0": 9, "job1": 2, "job2": 5}
r = sq.run("manufacturing.job_shop_scheduling", jobs=[[("press", d)] for d in lengths.values()],
           due_dates=due, tardiness_weight=100.0)

ops = sorted(r.solution["schedule"], key=lambda o: o["start"])
late = sum(max(0, o["end"] - due[o["job"]]) for o in ops)


def tardiness(order):
    clock = total = 0
    for job in order:
        clock += lengths[job]
        total += max(0, clock - due[job])
    return total


assert late == min(tardiness(p) for p in itertools.permutations(lengths)) == 2
print([o["job"] for o in ops], "tardiness", late)
