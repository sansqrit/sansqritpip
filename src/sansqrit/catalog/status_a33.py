"""A33: verified closures. Tests are in tests/test_a33_*.py."""
CHANGES = {}


def add(ids, apis, note, status="available"):
    for key in ids.split():
        CHANGES[key] = (status, ["sansqrit." + a for a in apis.split()], note)


# ---- light
add("V2-063 AR-158 AR-186", "light_a33.LightCircuit light_a33.GaussianState light_a33.fock_state light_a33.cutoff_study", "Exact Gaussian states and photon numbers up to a cutoff, two calculations that share no code. The lost norm and the convergence are reported. Modes, not qubits.")
add("AR-159", "light_a33.photon_amplitude light_a33.permanent light_a33.postselected_cz", "Photons in linear networks by permanents, equal to the calculation by photon numbers. A controlled-Z gate that works in 1 of 9 cases. No detector dark counts.")
add("AR-163", "light_a33.fuse", "Fusion of two photon pairs with every detector pattern, its chance and the state that is left. A small reference, not a fault-tolerant network of fusions.")
add("AR-172", "light_a33.gaussian_boson_sampling light_a33.loop_hafnian", "Photon patterns of Gaussian states from loop hafnians, compared with photon-number states. The chance above the photon limit is reported.")
add("AR-187", "light_a33.GaussianState", "Mean, spread and samples of any quadrature, and the state of the other modes after a homodyne measurement.")
add("GL-106", "light_a33.LightDevice light_a33.LightCircuit", "Programs survive the file format. A device description names every gate, link, squeezing or loss that does not fit. No real chip was used.")
add("AR-095", "oscillator_codes_a33.gkp_words oscillator_codes_a33.gkp_error_rate oscillator_codes_a33.gkp_simulate", "Known shifts are corrected or not as they should be. Simulated logical rates with 95% intervals agree with the exact rate; decoder time is reported. Perfect syndromes.")
add("AR-096", "oscillator_codes_a33.cat_code oscillator_codes_a33.check_code oscillator_codes_a33.compare_codes", "Four-legged cats notice a lost photon, two-legged ones do not. Exact fidelity, simulated rates with intervals, decoder time. Perfect syndromes.")
add("AR-097", "oscillator_codes_a33.binomial_code oscillator_codes_a33.check_code oscillator_codes_a33.compare_codes", "The conditions for correction hold exactly for the stated number of lost photons. Exact fidelity, simulated rates with intervals, decoder time. Perfect syndromes.")
# ---- systems with an environment
add("V2-064", "open_a33.lindblad_study open_a33.checks", "Damping of a two-level system equals the known solution; the step method converges with the square of the steps; states are checked for validity.")
add("V2-138", "open_a33.dimer open_a33.hierarchy", "Two coupled molecules with their own environments, compared with QuTiP (difference below 1e-6). A model, not a real molecule.")
add("AR-134", "open_a33.telegraph open_a33.DrudeBath open_a33.converged_hierarchy", "Jumping noise and an environment of oscillators against their exact solutions, with a measure of memory, convergence and validity of the states.")
add("AR-135", "open_a33.ProcessTensor", "Predicts the state after any operations, memory included, equal to the full model of system and environment. Validity and memory are measured. Small systems.")
add("AR-136", "open_a33.hierarchy open_a33.converged_hierarchy", "Hierarchical equations of motion against the exact loss of phase and QuTiP. Depth and thermal terms are raised until the states stop moving.")
add("AR-137", "open_a33.redfield", "Agrees with the hierarchy for weak contact and shows where it stops to do so. Negative eigenvalues are reported; the secular form always gives valid states.")
add("AR-152", "open_a33.crab", "Pulses from a few random waves without gradients. The final state is computed again with finer steps; the shortest possible time limits it as known.")
# ---- errors beyond independent qubits
add("V2-052 AR-144", "leakage_a33.Transmons leakage_a33.CorrelatedNoise", "Unwanted ZZ coupling from all levels against the formula and its limit. Correlated errors equal density matrices and samples. All numbers come from the caller.")
add("V2-061 AR-141", "leakage_a33.leakage_run leakage_a33.Transmons", "Population outside the qubit after repeated pulses, against another solver, with convergence in levels and time steps and a list of assumptions.")
add("AR-143", "leakage_a33.spectator_phase", "Phase of an idle qubit next to others, equal to a full simulation, with and without echo pulses.")
add("AR-114", "leakage_a33.LeakyMemory leakage_a33.leaky_memory", "Repetition code with leaking qubits. Every single leak is corrected if it is known. Rates with 95% intervals and decoder time, for decoders that know and that do not.")
add("AR-116", "leakage_a33.coherent_memory", "Repetition code under small systematic rotations: exact rate equal to the full state, samples with intervals, and what the usual replacement by random flips misses.")
add("AR-117", "leakage_a33.crosstalk_memory", "Errors on pairs of neighbours in any CSS code, decoded with and without knowing them. Known faults, 95% intervals and decoder time. Perfect checks.")
# ---- atoms and annealers
add("V2-062 AR-160 AR-180", "atoms_a33.AtomModel atoms_a33.AtomProgram atoms_a33.blockade_radius", "Spectrum and blockade against formulas, dynamics against the simulator of Amazon Braket. Gate circuits are refused. No loss, decay or detection errors.")
add("AR-182", "atoms_a33.arrangement atoms_a33.fill atoms_a33.largest_set", "Five lattices with checked neighbours, shortest moves to fill holes, exact largest independent sets. The number of states is limited.")
add("GL-105", "atoms_a33.AtomLimits atoms_a33.AtomProgram", "Programs survive the file format; every broken limit of field, distance, time, amplitude, detuning or slope is named. The limits are values of the caller.")
add("CMP-060", "atoms_a33.MoveProfile atoms_a33.compile_moves atoms_a33.check_moves", "One-qubit gates, CZ and CNOT by moving atoms, replayed and equal to the circuit. Other gates, analog programs and unvalidated profiles are refused. Not run on a machine.")
add("AR-157", "annealing_a33.quantum_anneal annealing_a33.smallest_gap annealing_a33.Ising", "Closed-system evolution against the Landau-Zener formula and matrix exponentials; success follows the smallest gap. No temperature or noise; up to 14 variables.")
add("AR-178", "annealing_a33.find_chains annealing_a33.clique_chains annealing_a33.embedding_report", "Chains by a shortest-path heuristic, always checked; answers of minorminer pass the same check. Not finding chains proves nothing.")
add("AR-179", "annealing_a33.safe_strength annealing_a33.torque_strength annealing_a33.strength_study", "Above the safe strength no lowest state has a broken chain, checked by trying all states. Too weak and too strong chains are both shown to fail.")
add("GL-107", "annealing_a33.PlacedProblem annealing_a33.place annealing_a33.read_out", "Placed problems survive the file format; missing qubits, couplers and values out of range are named; broken chains are counted. No machine was used.")
# ---- more to calculate
add("V2-081 AR-009", "magic_a33.amplitudes magic_a33.StabilizerSum magic_a33.rank_terms", "Exact amplitudes with 2 terms for every two T gates, equal to full states up to 14 T gates and to Cirq; sampled sums with the stated error. Time and memory reported.")
add("AR-010", "magic_a33.quasi_expectation", "Unbiased means of Pauli observables from random branches, compared with exact states and tried on 60 qubits. Growth, time, memory and an interval are reported.")
add("AR-305", "magic_a33.MagicPlanner", "Predicts the time of the sum and of the full state from a few measurements, and reports its error on circuits not used for that and the cost of planning.")
add("V2-127", "cancel_a33.cancel_errors cancel_a33.inverse_weights cancel_a33.cancellation_cost", "Known Pauli noise is undone exactly on density matrices; simulated runs agree within their error. The growth of the variance and the bias of wrong noise data are shown.")
add("GL-110", "cancel_a33.MitigationPolicy", "A saved policy chooses no mitigation, cancellation, extrapolation or refusal, with reasons. Each limit is tested on both sides and one promise in simulation.")
add("V2-079", "lattice_a33.tree_ground_state lattice_a33.Peps lattice_a33.exact_ground_energy", "Tree and grid networks converge to exact energies on small grids and agree on 25 sites. Every result carries a label with its limits. Grid energies are no bound.")
