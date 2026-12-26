"""The three-player GHZ game is won with certainty.

Players measure X or Y on a shared GHZ state; the parity of the answers always satisfies the rule.
"""
from sansqrit.quantum import CircuitIR, StatevectorSimulator

sim = StatevectorSimulator(seed=65)
for question in [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]:
    c = CircuitIR(3).h(0).cx(0, 1).cx(0, 2)
    for q, asked_y in enumerate(question):
        if asked_y:
            c.sdg(q)
        c.h(q)
    counts = sim.run(c, 200)
    wanted = int(any(question))  # XOR of answers = OR of questions
    assert all(k.count("1") % 2 == wanted for k in counts)

print("all 4 question triples won in every shot")
