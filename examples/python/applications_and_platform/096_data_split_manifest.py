"""Recording exactly which rows were used for training and testing.

The manifest is repeatable and changes when a row changes.
"""
import random

import sansqrit as sq


class Halves:
    def split(self, rows, seed):
        order = list(range(len(rows)))
        random.Random(seed).shuffle(order)
        return {"train": order[:6], "test": order[6:]}


rows = [{"id": i, "temp": 15 + i} for i in range(9)]
one = sq.split_manifest(Halves(), rows, seed=5)
same = sq.split_manifest(Halves(), rows, seed=5)
edited = sq.split_manifest(Halves(), rows[:-1] + [{"id": 8, "temp": 99}], seed=5)

parts = one["parts"]
assert one == same and one["sha256"] != edited["sha256"]
assert [parts[k]["rows"] for k in ("train", "test")] == [6, 3]
assert parts["train"]["sha256"] != parts["test"]["sha256"]
assert one["seed"] == 5
print(one["sha256"][:16])
