"""Route a circuit with the SABRE heuristic and check the result.
Undoing the final layout recovers the original unitary.
"""
from sansqrit import CircuitIR, sabre_route
from sansqrit.quantum.simulator import equivalent
from sansqrit.routing_a22 import undo_routing

ring = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
c = CircuitIR(5).h(0).cx(0, 2).cx(1, 3).cx(2, 4).cx(0, 3)
routed = sabre_route(c, ring, seed=7)

edges = {frozenset(e) for e in ring}
assert all(frozenset(i.qubits) in edges for i in routed.circuit if len(i.qubits) == 2)
assert equivalent(undo_routing(routed.circuit, routed), c)
print(routed.swaps, "swaps inserted")
