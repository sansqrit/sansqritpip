"""A versioned data set whose splits never share a household.

The file is checked at every load, so an edit is noticed.
"""
from pathlib import Path

from sansqrit.datasets_a26 import DatasetRegistry
from sansqrit.errors import SecurityError

rows = [{"household": h, "visit": v, "litres": 100 + 7 * h + v} for h in range(10) for v in range(3)]
reg = DatasetRegistry("sets")
reg.add("water", "1", rows, license="CC0-1.0", source="made up", group="household",
        splits={"train": 0.7, "test": 0.3}, seed=4)

train = {r["household"] for r in reg.load("water", "1", split="train")}
test = {r["household"] for r in reg.load("water", "1", split="test")}
assert train and test and not train & test
assert len(train | test) == 10

path = Path("sets/water@1.json")
path.write_text(path.read_text(encoding="utf-8").replace('"litres":100,', '"litres":999,'),
                encoding="utf-8")
try:
    reg.load("water", "1")
except SecurityError as exc:
    print(exc.code, exc.message)
else:
    raise AssertionError("a changed data set was loaded")
