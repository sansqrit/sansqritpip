"""Split a circuit into layers of gates that can run at the same time.
No two instructions in one layer share a qubit.
"""
from sansqrit import CircuitIR

c = CircuitIR(4).h(0).h(1).h(2).h(3).cx(0, 1).cx(2, 3).cx(1, 2)
layers = c.layers()

assert c.depth() == len(layers) == 3
assert [len(x) for x in layers] == [4, 2, 1]
for layer in layers:
    used = [q for i in layer for q in c.instructions[i].qubits]
    assert len(used) == len(set(used))
print(layers)
