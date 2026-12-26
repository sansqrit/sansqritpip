"""Compile Boolean logic into a reversible circuit with few ancillas.

A full adder is written as XOR/AND logic; ancillas are uncomputed and the circuit is verified on all inputs.
"""
from sansqrit.reversible_a24 import Logic, compile_logic

f = Logic(3)
a, b, carry = f.inputs
half = f.xor(a, b)
f.output(f.xor(half, carry))
f.output(f.xor(f.and_(a, b), f.and_(half, carry)))

plan = compile_logic(f)
check = plan.verify()
sums, carries = f.evaluate([[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]])

assert check["correct"] and check["exhaustive"]
assert sums.astype(int).tolist() == [0, 1, 0, 1] and carries.astype(int).tolist() == [0, 0, 1, 1]
print(plan.report["strategy"], "strategy:", plan.report["toffoli"], "Toffolis,", plan.report["ancillas"], "ancillas")
