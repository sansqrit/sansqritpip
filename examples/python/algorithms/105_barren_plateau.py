"""Gradients of random circuits shrink as the circuit gets wider.

The variance of one gradient component over random parameters is estimated for 2, 4 and 6 qubits.
"""
from sansqrit.science_a16 import plateau_experiment

report = plateau_experiment(widths=(2, 4, 6), samples=40, depth=4, seed=105)
variance = [r["variance"] for r in report["results"]]

assert variance[0] > variance[1] > variance[2] > 0
assert all(abs(r["mean"]) < 0.25 for r in report["results"])
print("gradient variance by width:", [round(v, 4) for v in variance])
