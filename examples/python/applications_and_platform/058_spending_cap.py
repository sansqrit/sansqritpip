"""A spending cap stops an expensive job before it starts.

The same quote passes under a higher cap.
"""
import sansqrit as sq
from sansqrit.errors import BudgetExceededError
from sansqrit.preflight import enforce_budget

quote = sq.quote("aws_braket", "ionq_forte", shots=2000)
assert quote.amount > 10

try:
    enforce_budget(quote, 10.0)
except BudgetExceededError as exc:
    refused = exc.to_dict()
else:
    raise AssertionError("the cap was ignored")

enforce_budget(quote, quote.amount + 1)
assert refused["code"] == "SQ-401"
assert refused["remediation"]
print(refused["message"])
