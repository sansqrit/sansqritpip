"""Reserving money before a job and settling the real amount after it.

A job over the monthly budget is refused before it starts.
"""
from decimal import Decimal

from sansqrit.errors import BudgetExceededError
from sansqrit.usage_a39 import Tariff, UsageBook

book = UsageBook("usage.db", tariff=Tariff("demo-1", {"job": "0.01", "second": "0.002"}))
book.set_budget("acme", "1.00")
book.reserve("acme", "j1", "0.60", project="depot", function="logistics.vehicle_routing")
try:
    book.reserve("acme", "j2", "0.50")
except BudgetExceededError as exc:
    refused = exc.code
settled = book.settle("acme", "j1", {"job": 1, "second": 45})
book.reserve("acme", "j2", "0.50")
report = book.report("acme")

assert refused == "SQ-401"
assert Decimal(str(settled["charged"])) == Decimal("0.01") + 45 * Decimal("0.002")
assert Decimal(str(report["charged"])) == Decimal("0.10")
assert Decimal(str(report["reserved"])) == Decimal("0.50")
print(report["charged"], "charged,", report["reserved"], "held")
