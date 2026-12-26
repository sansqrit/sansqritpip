"""Schedule gates with durations, early or late.
Both schedules have the same total time, but a lone gate moves to the end in ALAP.
"""
from sansqrit import CircuitIR, schedule_circuit

c = CircuitIR(3).h(0).cx(0, 1).x(2)
durations = {"H": 30, "CNOT": 300, "X": 30}
asap = schedule_circuit(c, durations)
alap = schedule_circuit(c, durations, method="alap")

assert asap["makespan"] == alap["makespan"] == 330
assert asap["instructions"][2]["start"] == 0
assert alap["instructions"][2]["start"] == 300
print(asap["makespan"], "ns")
