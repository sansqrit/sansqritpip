"""Placing machines on floor positions to shorten material movement.

The total handling cost is compared with all 24 layouts.
"""
import itertools

import numpy as np
import sansqrit as sq

traffic = np.array([[0, 9, 1, 0], [9, 0, 2, 1], [1, 2, 0, 7], [0, 1, 7, 0]])
distance = np.array([[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 0, 1], [3, 2, 1, 0]])
r = sq.run("manufacturing.factory_layout", interaction=traffic.tolist(),
           distance=distance.tolist(), placement_cost=np.zeros((4, 4)).tolist())


def handling(place):
    return sum(traffic[a, b] * distance[place[a], place[b]] for a in range(4) for b in range(a + 1, 4))


place = r.solution["location"]
assert sorted(place) == [0, 1, 2, 3]
assert handling(place) == min(handling(p) for p in itertools.permutations(range(4)))
print(place, int(handling(place)))
