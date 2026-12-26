"""Insert a small circuit into a larger register on chosen wires.
A Bell block is placed on qubits 3 and 1 of four.
"""
from sansqrit import CircuitIR

block = CircuitIR(2).h(0).cx(0, 1)
big = CircuitIR(4).compose(block, qubits=[3, 1])

assert [ins.qubits for ins in big] == [(3,), (3, 1)]
assert set(big.probabilities()) == {"0000", "1010"}
print(big.probabilities())
