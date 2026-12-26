"""BB84 key distribution reveals an eavesdropper.

Without Eve the sifted keys agree; intercept-resend raises the error rate to about 25%.
"""
from sansqrit.quantum.textbook import bb84

clean = bb84(400, seed=59)
tapped = bb84(400, eavesdropper=True, seed=59)

assert clean.answer == 0.0
assert clean.details["alice_key"] == clean.details["bob_key"]
assert 0.17 < tapped.answer < 0.33
print("QBER without Eve %.3f, with Eve %.3f" % (clean.answer, tapped.answer))
