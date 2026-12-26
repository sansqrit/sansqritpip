"""Describe a loop on a measured bit as a program with control flow.
The loop flips a coin until it shows 1, so at most 3 tries fail with probability 1/8.
"""
from sansqrit import Program, interpret
from sansqrit.controlflow_a23 import bit

p = Program(1, 1)
p.h(0).measure(0, 0)
with p.while_(bit(0, 0), max_iterations=2):
    p.reset(0).h(0).measure(0, 0)
run = interpret(p)

done = run.finished
assert abs(run.unfinished_probability - 1 / 8) < 1e-12
assert abs(sum(run.probabilities().values()) - 7 / 8) < 1e-12
print("unfinished", run.unfinished_probability)
