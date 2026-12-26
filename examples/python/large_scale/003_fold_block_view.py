"""Looking at one block of a huge folded product without computing the rest.

Structure used: uniform matrix; a block is a subtree that already exists.
"""
from sansqrit.matrix_engine import MatrixEngine

u = MatrixEngine().folds(exact=True).uniform(100)
square = u @ u
view = square.block(459, 997, 10)  # block row 459, block column 997 of a 1024 x 1024 grid

assert view.width == 90
assert view.shape == (2**90, 2**90)
assert view.node_count == 90
assert view.entry(0, 0) == 2**100
print("block side: 2**90, nodes:", view.node_count)
