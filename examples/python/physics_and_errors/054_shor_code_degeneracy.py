"""Different errors can need the same correction.

In the Shor code Z0 and Z1 give one syndrome because their product is a stabilizer.
"""
from sansqrit.qec import get_code, single_error_lookup_table

code = get_code("shor9")
checks = [{int(t[1:]): t[0] for t in s.split()} for s in code.stabilizers]


def syndrome(qubit):
    return tuple(int(c.get(qubit) == "X") for c in checks)


assert syndrome(0) == syndrome(1) == syndrome(2)
assert syndrome(0) != syndrome(3)
table = single_error_lookup_table(code)
assert len(table[syndrome(1)]) == 1
assert len(table) == 1 + 9 + 3
print("syndromes in table:", len(table))
