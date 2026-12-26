"""Two close atoms share one excitation.

Inside the blockade distance the pair oscillates sqrt(2) times faster than a single atom.
"""
import math
from sansqrit.atoms_a33 import AtomModel, AtomProgram, blockade_radius

omega = 2.0
duration = math.pi / (math.sqrt(2) * omega)
assert blockade_radius(omega) > 1.0
light = dict(amplitude=[(0, omega), (duration, omega)], detuning=[(0, 0), (duration, 0)])
pair = AtomModel(AtomProgram([(0, 0), (1.0, 0)], **light))
densities = pair.densities(pair.run(steps=400))
assert abs(sum(densities) - 1) < 1e-3
alone = AtomModel(AtomProgram([(0, 0)], **light))
single = alone.densities(alone.run(steps=400))[0]
assert abs(single - math.sin(omega * duration / 2) ** 2) < 1e-4
print("pair:", round(float(sum(densities)), 4), "single atom:", round(float(single), 4))
