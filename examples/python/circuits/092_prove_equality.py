"""Prove two circuits equal for every input, or get a counterexample.
A Toffoli decomposition is compared with the gate itself.
"""
from sansqrit import CircuitIR, prove_equal

gate = CircuitIR(3).ccx(0, 1, 2)
d = CircuitIR(3).h(2).cx(1, 2).tdg(2).cx(0, 2).t(2).cx(1, 2).tdg(2).cx(0, 2)
d.t(1).t(2).h(2).cx(0, 1).t(0).tdg(1).cx(0, 1)
good = prove_equal(gate, d)
bad = prove_equal(gate, CircuitIR(3).ccz(0, 1, 2))

assert good.status == "equal"
assert bad.status == "different"
print(good.method, "/", bad.status)
