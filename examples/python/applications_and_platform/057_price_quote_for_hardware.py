"""Estimating what a hardware job would cost, from the dated price list.

Nothing is sent anywhere; the sum is recomputed from the tariff.
"""
import sansqrit as sq
from sansqrit.preflight import list_tariffs

rate = next(t for t in list_tariffs() if t["provider"] == "aws_braket" and t["device"] == "ionq_forte")
quote = sq.quote("aws_braket", "ionq_forte", shots=500, tasks=4)

expected = 4 * rate["per_task"] + 4 * 500 * rate["per_shot"]
assert abs(quote.amount - expected) < 1e-9
assert quote.currency == rate["currency"]
assert quote.tariff_source.startswith("https://")
assert "4 task(s)" in quote.basis and "2000 shots" in quote.basis
print(f"{quote.amount:.2f} {quote.currency} ({quote.tariff_date})")
