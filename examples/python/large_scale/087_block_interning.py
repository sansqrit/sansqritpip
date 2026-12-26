"""Equal blocks share one read-only array.

Structure used: the same bytes, met many times.
"""
import numpy as np
from sansqrit.matrix_engine import MatrixEngine

engine = MatrixEngine()
x = [[0, 1], [1, 0]]
blocks = [engine.block(x) for _ in range(50)] + [engine.block(np.array(x, dtype=np.float32))]
different = engine.block([[1, 0], [0, 1]])

assert all(b is blocks[0] for b in blocks)
assert different is not blocks[0]
assert engine.stats["block_misses"] == 2 and engine.stats["block_hits"] == 50
assert not blocks[0].flags.writeable
print("arrays kept:", engine.stats["block_misses"])
