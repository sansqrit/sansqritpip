"""Fill idle time with decoupling pulses.

While one qubit waits for a long sequence on another, an XY4 train is inserted into the gap.
"""
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.routing_a22 import timeline

circuit = CircuitIR(2).h(0).h(1)
circuit.barrier()
for _ in range(6):
    circuit.x(1)
circuit.cz(0, 1)
durations = {"H": 1.0, "X": 2.0, "CZ": 3.0}
plain = timeline(circuit, durations)
filled = timeline(circuit, durations, decouple="XY4")
assert plain["duration"] == 1 + 6 * 2 + 3
assert plain["pulses"] == 0 and filled["pulses"] == 4
assert plain["idle_seconds"] == 12 and filled["duration"] == plain["duration"]
print("pulses:", filled["pulses"], "duration:", filled["duration"])
