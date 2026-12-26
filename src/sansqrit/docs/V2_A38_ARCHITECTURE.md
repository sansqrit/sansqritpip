# Alpha 38: molecules and materials, from the atoms to the answer

This release adds a chemistry program of its own: integrals, mean fields, correlated methods, shapes, reactions and errors for molecules of the first ten elements. It feeds the quantum side: mappings of electrons to qubits, circuits, phase estimation and its cost. Tensor trains and exact energies check both.

All quantum results are simulated without hardware noise. The molecules are small, and exact diagonalisation solves every one of them on this computer. **Nothing here shows an advantage of a quantum computer.** The cases show how close each method comes and what it would cost.

| Module | What it does | Checked against |
| --- | --- | --- |
| `gaussian_a38` | integrals over Gaussian functions, five basis sets | numerical integration, PySCF |
| `scf_a38` | Hartree-Fock, LDA, PBE, PBE0; exact slopes | published energies, finite differences, PySCF |
| `correlation_a38` | MP2, CCSD, CCSD(T), exact energies, excited states | published energies, each other, PySCF |
| `chemistry_a38` | molecules, files, shapes, vibrations, reactions, errors, active spaces | published shapes and frequencies, measured enthalpies |
| `fermion_a38` | fermion algebra, four mappings, swap networks, fermionic circuits | exact matrices |
| `dmrg_a38` | ground states of long chains | exact energies |
| `quantum_chemistry_a38` | circuits for molecules, excited states, phase estimation, resources | exact energies, circuits run gate by gate |
| `materials_a38` | bands, superconductors, Hubbard chain | closed formulas |
| `chemistry_cases_a38` | fourteen industry questions and a lesson | measured values, exact energies |

PySCF is a separate chemistry program. It has no Windows version, so the comparison runs in the Linux job on GitHub.

```mermaid
flowchart LR
  A[molecule] --> B[integrals]
  B --> C[mean field]
  C --> D[MP2, CCSD, exact]
  C --> E[active space]
  E --> F[qubits]
  F --> G[circuit, phase estimation]
  E --> H[tensor train]
  D --> I[errors, time, cost]
  G --> I
  H --> I
```

## Energies

```python
from sansqrit.chemistry_a38 import Molecule, energy, optimise

water = Molecule("OHH", ((0, 0, 0), (0, 0.76, 0.59), (0, -0.76, 0.59)))
for method in ("HF", "PBE0", "MP2", "CCSD(T)", "FCI"):
    print(method, round(energy(water, method, "STO-3G")["energy"], 6))
best = optimise(water, "HF", "STO-3G")
print(best["converged"], round(best["molecule"].distance(0, 1), 4), round(best["molecule"].angle(1, 0, 2), 2))
```

Basis sets: STO-3G, 6-31G, 6-31G*, cc-pVDZ and cc-pVTZ for hydrogen to neon, taken from the [Basis Set Exchange](https://www.basissetexchange.org). Up to 90 functions; coupled cluster up to 60 orbitals; exact energies up to 400,000 determinants. A calculation that does not converge raises an error instead of returning a number.

Water in STO-3G against the numbers published by the [Crawford group](https://github.com/CrawfordGroup/ProgrammingProjects), in hartree:

| | Published | Here |
| --- | ---: | ---: |
| Hartree-Fock | -74.942079928 | -74.942079954 |
| MP2 correlation | -0.049149636 | -0.049149637 |
| CCSD correlation | -0.070680088 | -0.070680088 |
| (T) | -0.000099877 | -0.000099877 |

`choose_basis` picks the smallest basis set that is within a tolerance of the largest one. `tune_basis` changes a basis set with exact derivatives until the energy is lowest. `transition_state` finds a saddle point and refuses one that does not have exactly one imaginary frequency.

## Reactions and errors

```python
from sansqrit.chemistry_a38 import Molecule, combine_errors, rate, reaction_energy

mols = {"H2": Molecule("HH", ((0, 0, 0), (0, 0, 0.7414))), "H": Molecule("H", ((0, 0, 0),), 0, 1)}
r = reaction_energy("H2 -> 2 H", mols, "FCI", "cc-pVDZ")
print(round(r["kcal_per_mol"], 1))
print(combine_errors({"a": (1.0, 0.3), "b": (2.0, 0.4)}, {"a": 1, "b": -1}))
print(round(rate(0.03, 1 / 627.5)["factor"], 1))   # an error of 1 kcal/mol in a barrier changes the rate by this factor
```

Reactions must be balanced in atoms and charge. `temperature` adds the heat of motion from calculated vibrations.

## From orbitals to qubits

```python
from sansqrit.chemistry_a38 import Molecule, qubit_problem
from sansqrit.quantum_chemistry_a38 import cluster_energy, phase_estimation, phase_estimation_cost

lih = qubit_problem(Molecule(("Li", "H"), ((0, 0, 0), (0, 0, 1.6))), active=4)
run = cluster_energy(lih)
print(run["qubits"], run["parameters"], run["cnots"], run["error"])
read = phase_estimation(lih, bits=12)
print(read["energy"], read["resolution"], read["ground_weight"])
cost = phase_estimation_cost(lih)
print(cost["logical"], cost["physical"]["nominal"]["physical_qubits"])
```

`targets=[(0, "2p"), (1, "1s")]` chooses the active orbitals by the atoms they come from. For reactions this matters: picking orbitals by energy gave +5 kJ/mol for the synthesis of ammonia, matching spaces gave -132 (measured: -162).

`phase_estimation` is ideal: exact time evolution and no noise. `phase_estimation_cost` counts one step of the usual circuit and multiplies. For lithium hydride with eight spin orbitals it already asks for about a million physical qubits; the assumptions are in the result.

| Largest number of qubits touched by one electron operator | 8 modes | 64 modes |
| --- | ---: | ---: |
| Jordan-Wigner | 8 | 64 |
| parity | 8 | 64 |
| Bravyi-Kitaev | 4 | 7 |
| ternary tree | 3 | 5 |

`two_qubit_reduction` saves two qubits, `swap_network_step` makes one time step with gates between neighbours only, and `FermionCircuit` describes a machine that works on fermions directly.

## Long chains and materials

```python
from sansqrit.dmrg_a38 import ground_state
from sansqrit.materials_a38 import honeycomb, hubbard_study
from sansqrit.quantum.observables import PauliSum

n = 30
h = PauliSum(n, {"I" * (n - k - 2) + "ZZ" + "I" * k: -1.0 for k in range(n - 1)} | {"I" * (n - k - 1) + "X" + "I" * k: -1.0 for k in range(n)})
r = ground_state(h, bond=16)
print(r.energy, r.variance, r.converged)
print(honeycomb(1, 0.3).filled(2, grid=30)["gap"])
for row in hubbard_study(4, 4.0, layers=(1, 4), bonds=(4, 16))["rows"]:
    print(row["method"], round(row["energy_error"], 6), round(row["correlation_error"], 6))
```

A tensor train can stop at a wrong state when it is too narrow; `variance` and `bond_study` show it. For stretched nitrogen at 2.6 angstrom an error of 1 kJ/mol was left even with 64 numbers per bond, because the search stopped too early.

## Fourteen questions from industry

```python
from sansqrit.chemistry_cases_a38 import chemistry_case

r = chemistry_case("IND-033", quick=True)
print(r["title"], "|", r["reference"]["source"])
for row in r["rows"]:
    print(row["method"], round(row["error"], 4), "+-", round(row["standard_error"], 4), round(row["seconds"], 2), "s")
print(r["quantum_is_closer"], r["constraints"][0])
```

Errors in kJ/mol unless noted. The circuit's statistical error is for a million shots per molecule.

| Case | Reference | Best classical method | Circuit | Ideal phase estimation |
| --- | --- | ---: | ---: | ---: |
| `IND-014` energies of five molecules | exact | CCSD(T) 13.2 | 2.9 ± 16 | 0.2 |
| `IND-015` barrier of H + H2 | exact | CCSD(T) 0.1; PBE -45 | 0.4 ± 20 | 0.6 |
| `IND-019` excited states | exact | EOM-CCSD 2.3 | 1.3 ± 13 | |
| `IND-027` methane from carbon monoxide | measured | PBE -3.8 | 19 ± 47 | 33 |
| `IND-028` breaking N2 | exact | DMRG 0.3 | 14 ± 12 | 0.2 |
| `IND-029` CO2 at an amine | CCSD(T) | PBE0 0.8 | -0.4 ± 23 | -1.5 |
| `IND-033` Hubbard chain, spin correlation | exact | DMRG 0.0000 | 0.022 | |
| `IND-034` missing atom in a chain | exact | CCSD(T) 0.1; PBE 108 | -1.3 ± 21 | 0.6 |
| `IND-042` water at a lithium ion | measured | HF -25; PBE -42 | -29 ± 21 | -29 |
| `IND-043` beryllium opening H2 | exact | CCSD(T) 4.3 | 3.7 ± 8 | 0.2 |
| `IND-049` lithium fluoride | measured | PBE 11 | 45 ± 18 | 40 |
| `IND-085` gap of a hydrogen chain, eV | exact | CCSD(T) 0.002; PBE -11.9 | 0.009 ± 0.5 | |
| `IND-087` ammonia synthesis | measured | PBE -1.2 | 26 ± 50 | 30 |
| `IND-103` CO2 at a lithium site | CCSD(T) | HF -0.7 | 0.1 ± 24 | 2.0 |

- Ideal phase estimation solves its active space exactly, so it wins where the reference is exact in the same orbitals. Exact diagonalisation does the same on a normal computer.
- Against measured values the small basis set decides the error, for the quantum rows as well as for CCSD(T). PBE is close for ammonia and methane partly because its errors cancel.
- A million shots leave an error of 10 to 50 kJ/mol. An error of 4 kJ/mol (1 kcal/mol) needs 6 to 160 times more shots or better ways to measure.
- `quantum_is_closer` counts a quantum result only if its error plus its standard error is below the best classical row.
- Prices of quantum hardware are not assumed. `resources` lists qubits, gates, shots and the size of an error-corrected machine.

## The lesson

`drug_discovery_lesson` leads from a water molecule to the strength of a bond in seven checked steps: mean field, correlation, circuit, measurement noise, a hydrogen bond with its uncertainty, and what 1 kcal/mol does to a binding constant (a factor of 5.4). It teaches the method. It does not predict the effect of any drug.

## Limits

- Elements hydrogen to neon. No solvents, no periodic crystals from first principles, no relativistic effects.
- Density functionals cost seconds to minutes; established programs are faster by large factors.
- Harmonic vibrations only. Measured enthalpies are compared after scaling Hartree-Fock frequencies by 0.9, which leaves a few kJ/mol.
- `broken_symmetry` finds one solution with separated spins, not always the lowest one.
- SDF records with charges, isotopes or other property lines are refused.

## Roadmap

This release closes 29 rows of the A20 backlog. 207 remain: 98 partial, 81 not available and 28 outside the package.

Sources: [variational eigensolver](https://arxiv.org/abs/1304.3061), [growing circuits](https://arxiv.org/abs/1812.11173), [excited states](https://arxiv.org/abs/1910.12890), [cost of phase estimation](https://arxiv.org/abs/1805.03662), [active spaces from atomic orbitals](https://arxiv.org/abs/1701.07862), [fermionic computation](https://arxiv.org/abs/quant-ph/0003137), [Bravyi-Kitaev mapping](https://arxiv.org/abs/1208.5986), [swap networks](https://arxiv.org/abs/1711.04789), [fermionic atoms](https://arxiv.org/abs/2303.06985), [Hubbard circuits](https://arxiv.org/abs/1507.08969), [NIST Chemistry WebBook](https://webbook.nist.gov).