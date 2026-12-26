"""Colouring a map with three colours as a one-hot QUBO.

A zero energy means every region has one colour and no neighbours clash.
"""
import sansqrit as sq

neighbours = [(0, 1), (0, 2), (1, 2), (2, 3)]
Q, offset = {}, 0.0


def add(i, j, v):
    Q[i, j] = Q.get((i, j), 0.0) + v


for region in range(4):  # (sum of its three bits - 1)^2
    offset += 1
    for c in range(3):
        add(3 * region + c, 3 * region + c, -1)
        for d in range(c + 1, 3):
            add(3 * region + c, 3 * region + d, 2)
for a, b in neighbours:
    for c in range(3):
        add(3 * a + c, 3 * b + c, 1)

q = sq.QUBO.from_dict(Q)
bits, energy = q.brute_force()[:2]
colours = [[c for c in range(3) if bits[3 * r + c]] for r in range(4)]
assert abs(energy + offset) < 1e-9
assert all(len(c) == 1 for c in colours)
assert all(colours[a] != colours[b] for a, b in neighbours)
print([c[0] for c in colours])
