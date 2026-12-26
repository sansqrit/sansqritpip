"""A32: verified closures, and three rows that stay partial. Tests are in tests/test_a32_*.py."""
CHANGES = {}


def add(ids, apis, note, status="available"):
    for key in ids.split():
        CHANGES[key] = (status, ["sansqrit." + a for a in apis.split()], note)


# ---- closed
add("V2-054", "devices_a32.device_findings devices_a32.require_device devices_a32.route_for", "A gate the device lacks, a missing link or a wrong direction is named with a route. The routed circuit runs on the device model and gives the results of the original.")
add("V2-055", "devices_a32.DeviceQueue devices_a32.check_history devices_a32.TRANSITIONS", "One job at a time in order of arrival; every state follows a fixed table. Cancelling ends the process of a running job, which a test checks in the list of processes.")
add("V2-180", "lab_a32.DeviceLab lab_a32.lab_device lab_a32.lab_circuit", "A page with controls for device and circuit. Every run is kept with settings, seed, counts and 95% intervals. The devices are invented; up to 8 qubits.")
add("REV-013", "devices_a32.negotiate devices_a32.unmet_needs devices_a32.send_to_first", "Every target says why it cannot run a circuit before anything is sent. If none can, nothing is sent. A target that fails while sending is not replaced silently.")
add("REV-014", "devices_a32.pack_job devices_a32.replay_job devices_a32.REPLAY_BACKENDS", "A packed job runs on own engines and on Aer, Cirq and Braket. Counts are compared with a chance limit; a backend that is wrong is noticed. No real device was used.")
add("AR-148", "drift_a32.ramsey_decay drift_a32.pulse_error_after drift_a32.recalibrate_after", "Ornstein-Uhlenbeck drift of a frequency or an angle against the known formulas, with convergence in samples, valid states and standard errors. Jumps are not modelled.")
# ---- partial: code is there, contact with a real provider is not
add("V2-151", "ibm_a32.IBMQuantum ibm_a32.to_ibm ibm_a32.check_isa", "Sign-in, devices, translation, jobs and counts pass offline tests against a local stand-in. The smoke test with an authorized account has not been run.", "partial")
add("CG-017", "ibm_a32.IBMQuantum ibm_desk_a32.IBMDesk", "Jobs with kept ids, polling, cancelling, time limits and limits of devices, tested against a local stand-in for IBM. Not run with an authorized provider.", "partial")
add("REV-021", "suppress_a32.corrected_averages suppress_a32.ibm_runner suppress_a32.model_runner", "Raw, readout-corrected and extrapolated averages with errors and shots, checked on device models and through a stand-in for IBM. Never run on hardware.", "partial")
