"""A38: verified closures. Tests are in tests/test_a38_*.py."""
CHANGES = {}


def add(ids, apis, note, status="available"):
    for key in ids.split():
        CHANGES[key] = (status, ["sansqrit." + a for a in apis.split()], note)


# ---- molecules
add("ADD-012", "scf_a38.atom_slopes", "Exact slopes of Hartree-Fock energies for all atoms and basis sets, equal to finite differences and PySCF. Other methods use finite differences.")
add("ADD-013", "scf_a38.basis_slopes chemistry_a38.tune_basis", "Exact slopes for every exponent and coefficient of a basis set, equal to finite differences; tuning lowers the energy of H2 in STO-3G by 0.006 hartree.")
add("COM-015", "chemistry_a38.read_molecule chemistry_a38.read_fcidump chemistry_a38.write_fcidump", "XYZ, SDF (V2000 without property lines) and FCIDUMP, with integrals for H to Ne in five basis sets. Energies equal published ones; files are exchanged with PySCF.")
add("GL-070", "chemistry_a38.choose_basis chemistry_a38.extrapolate", "Smallest of five basis sets within a tolerance of the largest one tried; says when none is, and lists size, value and time of each.")
add("GL-073", "chemistry_a38.optimise chemistry_a38.vibrations chemistry_a38.transition_state", "Shapes, frequencies and saddle points. Water at HF/6-31G* gives the published 0.9473 A, 105.5 degrees and frequencies within 1/cm. Nearest minimum only.")
add("GL-074", "chemistry_a38.reaction_energy chemistry_a38.balance", "Balanced reactions with energies and enthalpies from seven methods; breaking H2 within 8 kJ/mol of the measured 436. No solvents.")
add("GL-075", "chemistry_a38.combine_errors chemistry_a38.rate chemistry_a38.sampled_energy", "Errors of measured energies through reactions, with correlations, up to rates; equal to random sampling.")
add("GL-078", "quantum_chemistry_a38.phase_estimation_cost quantum_chemistry_a38.phase_estimation", "Counted gates of one walk step times the steps for a wanted error, then physical qubits and hours for three machines. A small walk is simulated and stays within its bound.")
# ---- fermions
add("AR-164", "fermion_a38.FermionCircuit", "Hops, phases, interactions and pairs between any modes, equal to exact matrices and to three qubit mappings; 1000 modes without interaction. States of mixed parity are refused. No device.")
add("AR-191", "fermion_a38.FermionSum fermion_a38.ladder", "Products of operators in normal order with sums, products and commutators; used for molecules up to 16 spin orbitals and equal to matrices.")
add("AR-192", "fermion_a38.swap_network_step", "One time step in which every pair meets once, with gates between neighbours only; equal to exact exponentials to 1e-12, order of modes returned.")
add("AR-193", "fermion_a38.mapping fermion_a38.two_qubit_reduction", "Parity, Bravyi-Kitaev, Jordan-Wigner and ternary tree: equal energies, weights compared up to 64 modes, and two qubits saved by the numbers of electrons.")
# ---- domains
add("AR-289", "chemistry_a38.qubit_problem quantum_chemistry_a38.cluster_energy quantum_chemistry_a38.excited_energies chemistry_a38.dynamics chemistry_a38.atomic_space", "Molecules to active spaces, UCCSD, excited states and motion, next to CCSD(T) and exact energies. H to Ne, up to 16 qubits, simulated.")
add("AR-290", "materials_a38.Lattice materials_a38.superconductor materials_a38.hubbard_study", "Bands, mean-field superconductors with critical temperature and the Hubbard chain, equal to closed formulas; DMRG, mean field and circuit side by side. Models, not named materials.")
add("V2-143", "chemistry_cases_a38.drug_discovery_lesson", "Seven checked steps from published energies of water to a hydrogen bond with uncertainty and its effect on a binding constant. Teaching only; no drug is predicted.")
# ---- questions from industry, all through one call
add("IND-014", "chemistry_cases_a38.chemistry_case", "Five molecules: circuit 2.9, ideal phase estimation 0.2, CCSD(T) 13.2 kJ/mol from the exact energy, with time, cost, shots and machine size. Minimal basis set, simulated.")
add("IND-015", "chemistry_cases_a38.chemistry_case", "Barrier of H + H2: circuit 0.4, CCSD(T) 0.1, PBE -45 kJ/mol from the exact value. The basis set changes it by 20 kJ/mol, which is shown. Simulated.")
add("IND-019", "chemistry_cases_a38.chemistry_case", "Three molecules: subspace 1.3, EOM-CCSD 2.3 kJ/mol from exact excitations, before measurement noise of about 13. Simulated.")
add("IND-027", "chemistry_cases_a38.chemistry_case", "Methane from CO and H2 against the measured enthalpy: PBE -4, circuit 19, CCSD(T) 47 kJ/mol. Energy of the reaction only; no catalyst surface.")
add("IND-028", "chemistry_cases_a38.chemistry_case", "N2 at four distances: ideal phase estimation and DMRG within 0.3 kJ/mol of exact, circuit 14. Six orbitals, not the enzyme.")
add("IND-029", "chemistry_cases_a38.chemistry_case", "CO2 at ammonia against CCSD(T): PBE0 0.8, circuit -0.4 kJ/mol with a measurement error of 23. A model of a sorbent in a small basis set.")
add("IND-033", "chemistry_cases_a38.chemistry_case", "Spin correlations of a Hubbard chain: DMRG exact, circuit of six layers 0.022 off. Energies, gates and time are listed.")
add("IND-034", "chemistry_cases_a38.chemistry_case", "Missing atom in a hydrogen chain: circuit -1.3, CCSD(T) 0.1, PBE 108 kJ/mol from the exact value. Atoms do not relax.")
add("IND-042", "chemistry_cases_a38.chemistry_case", "Lithium ion and water against the measured value: all methods bind 25 to 42 kJ/mol too strongly in this basis set; the circuit is no better. No solvent.")
add("IND-043", "chemistry_cases_a38.chemistry_case", "Beryllium opening H2 at seven points: ideal phase estimation 0.2, circuit 3.7, CCSD(T) 4.3 kJ/mol on average from exact. One atom, no surface.")
add("IND-049", "chemistry_cases_a38.chemistry_case", "Lithium fluoride from atoms against the measured value: PBE 11, phase estimation 40, CCSD(T) 69 kJ/mol. Gas phase, not an electrode.")
add("IND-085", "chemistry_cases_a38.chemistry_case", "Gap of a hydrogen chain: circuit 0.01, CCSD(T) 0.002, PBE -11.9 eV from exact, before measurement noise of 0.5. A finite chain.")
add("IND-087", "chemistry_cases_a38.chemistry_case", "Ammonia synthesis against the measured enthalpy: PBE -1, circuit 26, CCSD(T) 54 kJ/mol. The energy of the reaction, not a catalyst.")
add("IND-103", "chemistry_cases_a38.chemistry_case", "CO2 at a lithium ion against CCSD(T): HF -0.7, circuit 0.1 kJ/mol with a measurement error of 24. No framework and no pores.")
