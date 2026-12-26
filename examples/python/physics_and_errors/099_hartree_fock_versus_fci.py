"""Electron correlation in H2 from first principles.

Hartree-Fock and full configuration interaction energies match the standard STO-3G reference values.
"""
from sansqrit.chemistry_a38 import Molecule, energy

near = Molecule(("H", "H"), ((0, 0, 0), (0, 0, 0.735)))
far = Molecule(("H", "H"), ((0, 0, 0), (0, 0, 2.0)))
hf, fci = energy(near, "HF")["energy"], energy(near, "FCI")["energy"]
assert abs(hf + 1.11699) < 5e-4
assert abs(fci + 1.13731) < 5e-4
gap_near = hf - fci
gap_far = energy(far, "HF")["energy"] - energy(far, "FCI")["energy"]
assert gap_far > 3 * gap_near > 0
print("correlation:", round(gap_near, 4), "stretched:", round(gap_far, 4))
