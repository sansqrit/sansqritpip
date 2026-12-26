"""A broken Deutsch-Jozsa promise raises an error.

AND of two bits is neither constant nor balanced, so the SDK refuses instead of guessing.
"""
from sansqrit.errors import ValidationError
from sansqrit.quantum.protocols import deutsch_jozsa_table

and_table = [0, 0, 0, 1]
try:
    deutsch_jozsa_table(and_table)
    refused = False
except ValidationError as error:
    refused = True
    message = str(error)

assert refused
assert "promise" in message
print("refused:", message.splitlines()[0])
