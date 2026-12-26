"""One amplitude of an 80-qubit circuit from its path sum.

Structure used: a GHZ chain leaves one variable to sum over.
"""
from sansqrit.pathsum_a40 import PathSum
from sansqrit.quantum.circuit_ir import ghz_circuit

n = 80
paths = PathSum.of(ghz_circuit(n), values=0)
ones = paths.amplitude(2**n - 1).value()
other = paths.amplitude(5).value()

assert abs(ones - 2**-0.5) < 1e-12
assert abs(other) < 1e-12
print("amplitude of all ones:", round(abs(ones), 6))
