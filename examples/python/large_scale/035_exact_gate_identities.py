"""Circuit identities proved with whole numbers.

Structure used: exact unitaries of small Clifford+T circuits.
"""
from sansqrit.exact_a31 import exactly_equal
from sansqrit.quantum.circuit_ir import CircuitIR


def one():
    return CircuitIR(1)


assert exactly_equal(one().h(0).z(0).h(0), one().x(0))
assert exactly_equal(one().t(0).t(0), one().s(0))
assert exactly_equal(one().t(0).t(0).t(0).t(0), one().z(0))
assert not exactly_equal(one().s(0).s(0), one().s(0))
assert exactly_equal(CircuitIR(2).cx(0, 1).cx(1, 0).cx(0, 1), CircuitIR(2).swap(0, 1))
print("four identities proved, one rejected")
