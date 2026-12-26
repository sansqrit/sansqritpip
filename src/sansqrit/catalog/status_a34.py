"""A34: verified closures. Tests are in tests/test_a34_*.py."""
CHANGES = {}


def add(ids, apis, note, status="available"):
    for key in ids.split():
        CHANGES[key] = (status, ["sansqrit." + a for a in apis.split()], note)


# ---- networks of entangled pairs
add("AR-190", "links_a34.Link links_a34.werner links_a34.connect links_a34.share_ghz", "Pairs over links with a stated chance and time per attempt. Mean times equal exact sums, fidelities equal density matrices. Independent links; Pauli errors.")
add("AR-270", "links_a34.purify", "Two methods, equal to density matrices with gate and reading errors. Returns the better pair and its chance; time and pairs are counted in repeater(pump=...).")
add("AR-271", "links_a34.repeater links_a34.repeater_study", "Chains with nested swapping: time, fidelity, pairs and memories with errors, against exact means, and compared with the best rate that is possible without a repeater.")
add("AR-272", "links_a34.Memory", "Stored qubits lose energy and phase; the fidelity of a waiting pair equals the full noise. Loss of energy is replaced by Pauli noise of the same fidelity.")
add("AR-273", "links_a34.LinkMap links_a34.best_route", "The fastest path that keeps a wanted fidelity, equal to a search of all paths on small maps. Links with equally likely errors and equal attempt times.")
add("AR-276", "links_a34.dense_coding remote_a34.distribute", "Two bits by one qubit with a stored pair, and gates between machines by pairs. Chance, capacity, time and pairs are reported.")
add("AR-286", "links_a34.serve links_a34.check_log links_a34.Request", "Requests with deadlines share a network; a replay checks that no link serves two at once and both ends get the same correction. A simulation, not a network stack.")
add("AR-296", "links_a34.repeater_study links_a34.serve", "Secret bits per second over 100 to 1,000 km of fibre with repeaters and with the best possible method without. All assumptions and memories are listed.")
# ---- one circuit on several machines
add("AR-165", "remote_a34.distribute remote_a34.place remote_a34.run_split remote_a34.compare_split", "Circuits split over machines equal the original for random states and results, up to the size of a full state. Pairs with errors are simulated.")
add("AR-188", "remote_a34.distribute remote_a34.run_split", "Gates between machines by one pair, two measurements and two corrections. One pair serves many gates. Exact without noise, fidelity with noisy pairs.")
add("AR-274", "remote_a34.distribute remote_a34.place", "The fewest pairs for a placement, proved against all choices on small cases. Placement is searched completely if small, otherwise by a heuristic that says so.")
add("AR-275", "remote_a34.schedule remote_a34.Times", "Start times of all steps with slow pairs, a limited store and ageing memories. No machine or pair is used twice at once. Reports time, fidelity and pairs.")
add("AR-287", "remote_a34.seam_model remote_a34.seam_study", "A rotated surface code across two machines with noisy pairs on the cut. Rates with intervals, pairs and time per round. At a pair fidelity of 0.8 larger codes do not help.")
# ---- keys and secrets
add("AR-279", "qkd_a34.e91 qkd_a34.chsh_value qkd_a34.key_per_pair", "Bell value, errors and key against formulas; an attacker who measures all pairs brings the value below 2. Time and pairs are reported. A simulation.")
add("AR-280", "qkd_a34.decoy_bb84 qkd_a34.fibre qkd_a34.photon_splitting", "Limits for single photons hold against the true values, and the photon-splitting attack is noticed that plain BB84 misses. Rate per pulse for a stated fibre.")
add("AR-281", "qkd_a34.relay_qkd", "Key by a relay that need not be trusted: a lying relay shows up as errors. Rate for a stated transmission. Single photons, no decoy states.")
add("AR-282", "qkd_a34.share_secret links_a34.share_ghz", "All others together find the bit, any smaller group learns nothing, computed exactly. Errors, qubits and announced bits; share_ghz gives time and pairs for stated links.")
add("AR-299", "qkd_a34.bb84_session qkd_a34.decoy_bb84 mlkem_a34.exchange", "A complete BB84 with errors, attackers and finite numbers, next to the classical ML-KEM with its bytes and time. Models, not for real data.")
add("AR-288", "mlkem_a34.keygen mlkem_a34.encapsulate mlkem_a34.decapsulate mlkem_a34.exchange", "ML-KEM (FIPS 203) passes all 225 test cases of NIST. Bytes and time per key are reported. Not hardened against timing: a reference, not for real data.")
add("V2-145", "qkd_a34.noise_study qkd_a34.chsh_value qkd_a34.correlation", "Bell correlations against formulas and what is left with noise: Bell value, teleportation, dense coding and key. No statement about the security of a network.")
# ---- computing by measurements
add("AR-154", "planner_a31.execute blind_a34.to_pattern", "The same circuits as gates and as measurements on a graph give the same results. The planner reports memory, limits and every approximation before it runs.")
add("AR-155", "blind_a34.to_pattern blind_a34.pattern_counts", "Circuits as measurements on a graph: every row of results gives the state of the circuit. Nodes and qubits held at once are reported and limited.")
add("AR-283", "blind_a34.Client blind_a34.Server blind_a34.hidden_run", "The server sees angles and results that do not depend on the secret, checked by counting all cases. It learns the graph. Reports qubits and messages.")
add("AR-284", "blind_a34.checked_run blind_a34.test_round blind_a34.cheating_chance", "Tests find every single false result; the exact chance that a wrong answer passes equals simulation. Reports rounds and qubits. For circuits with one right answer.")
add("AR-285", "blind_a34.seal blind_a34.open_seal blind_a34.forgery_chance", "Sealed states open unchanged; the chance that a change stays unnoticed is counted over all Clifford operations. Cost: the flag qubits. Keys may be used once.")
# ---- learning from counts
add("AR-245", "tomography_a34.chosen_settings tomography_a34.averages_from_settings", "Directions chosen for the wanted means beat random ones at equal cost. Unbiased against exact means, with an error for every mean.")
add("AR-246", "tomography_a34.adaptive_tomography tomography_a34.error_radius", "Second half of the shots in the directions of the first estimate; compared with the exact state and with fixed directions at equal shots. Uncertainty by repetition.")
add("AR-247", "tomography_a34.few_settings tomography_a34.error_radius", "States of low rank from fewer Pauli words than unknowns, compared with exact states; the error falls with the shots as it should. Uncertainty by repetition.")
add("AR-248", "tomography_a34.process_tomography tomography_a34.nearest_channel", "Operations on one or two qubits against the exact ones, with fidelity ranges and shots. Preparation and reading are assumed to be perfect.")
add("AR-249", "tomography_a34.GateSet tomography_a34.gate_set_tomography", "Gates, start and reading learned together, right where process tomography is misled by reading errors. One qubit; shots, ranges and fit quality are reported.")
add("AR-267", "tomography_a34.direct_fidelity", "Fidelity with a pure target from a few Pauli words. The stated error holds as often as promised; shots are compared with full tomography.")
add("AR-261", "resources_a34.contextual_fraction resources_a34.fraction_from_counts", "Known values for Bell tests, pentagon and magic square. A lower limit from counts without bias, with its error and the number of shots. Up to 16 measurements.")
add("AR-262", "resources_a34.discord tomography_a34.with_bootstrap", "Equal to known formulas for two qubits; from counts with a 95% range and shots. Measurements with two results.")
add("AR-263", "resources_a34.classical_capacity resources_a34.quantum_capacity resources_a34.assisted_capacity resources_a34.capacity_from_counts", "Three capacities of one-qubit channels against formulas, with an upper limit or a mark if only a lower one is known; from counts with a range.")
# ---- noise and calibrations
add("V2-058", "noise_lab_a34.NoiseLab noise_lab_a34.decay_experiment noise_lab_a34.benchmarking_experiment", "T1, T2, reading and gate errors put into models are found again, with ranges that hold as often as stated. Circuits and counts are saved and checked.")
add("V2-057", "calibration_a34.from_ibm calibration_a34.from_braket calibration_a34.from_rows calibration_a34.compare_constraints", "Reads over 40 real IBM files and the Amazon Braket layout; survives saving; names missing and broken parts; compares gates, links and values of devices.")
add("V2-053", "calibration_a34.CalibrationBook drift_a32.recalibrate_after", "Every calibration is kept unchanged; an old run repeats exactly with its own. Drift is separated from counting errors with a 95% range, or it says that it cannot be.")
add("V2-059", "calibration_a34.twin_report", "Compares a device model with counts of circuits not used to build it: distances, shots and chance. Finding no difference is not called equality.")
add("GL-101", "calibration_a34.negotiate_native devices_a32.require_device", "From a calibration: runs as written, translated, or refused with reasons. 48 answers for random circuits on two devices are equal and fit. No service was asked.")
add("GL-103", "calibration_a34.expired calibration_a34.require_fresh calibration_a34.negotiate_native", "Limits per quantity in seconds. Old, undated and future values are named and stop the negotiation; saved files keep their dates.")
