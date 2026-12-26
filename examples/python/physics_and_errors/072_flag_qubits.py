"""One flag qubit makes a shared ancilla fault tolerant.

Every single fault is tried: none causes a logical error with flags, some do without.
"""
from sansqrit.qec_a22 import FlagProtocol

flagged = FlagProtocol(flagged=True).single_faults()
bare = FlagProtocol(flagged=False).single_faults()
assert flagged["fault_tolerant"] and not flagged["harmful"]
assert not bare["fault_tolerant"] and bare["harmful"]
assert flagged["locations"] > bare["locations"]
print("harmful single faults without flags:", len(bare["harmful"]))
