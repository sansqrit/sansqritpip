"""Simulate 120 qubits as independent ten-qubit blocks.
While no gate crosses a block, each block stays a small local vector.
"""
from sansqrit import HierarchicalTensorEngine

engine = HierarchicalTensorEngine(120, block_size=10)
for block in range(12):
    start = 10 * block
    engine.H(start)
    engine.CNOT(start, start + 1)

report = engine.hierarchical_report()
assert report["promoted_to_mps"] is False
assert abs(engine.expectation_zz(110, 111) - 1.0) < 1e-9
assert abs(engine.expectation_z(5) - 1.0) < 1e-9
print(report["mode"], "-", report["blocks"], "blocks")
