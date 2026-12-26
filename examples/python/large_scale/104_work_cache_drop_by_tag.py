"""Cached results are removed together by a tag when their source changes.

Structure used: results that belong to the same data set.
"""
import numpy as np
from sansqrit.cache_a31 import WorkCache

cache = WorkCache(policy="recent")
calls = []


def square(k):
    calls.append(k)
    return np.eye(4) * k * k


for k in (1, 2, 3, 1, 2, 3):
    cache.get(("square", k), lambda: square(k), tags=["set-a" if k < 3 else "set-b"])
removed = cache.drop("set-a")
cache.get(("square", 1), lambda: square(1))
cache.get(("square", 3), lambda: square(3))

assert removed == 2
assert calls == [1, 2, 3, 1]
assert cache.stats["hits"] == 4
print("computed:", len(calls), "hits:", cache.stats["hits"])
