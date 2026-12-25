"""A45: verified closures. Tests are in tests/test_a45_*.py."""
CHANGES = {}


def add(ids, apis, note, status="available"):
    for key in ids.split():
        CHANGES[key] = (status, ["sansqrit." + a for a in apis.split()], note)


add("DATA-037", "streams_a45.replay_kafka streams_a45.kafka_source", "Offsets of a partition replayed with none missing or repeated, tested against Redpanda; deleted events raise. One broker; no cloud cluster.")
add("DATA-038", "streams_a45.MqttCollector", "Kept MQTT session with reconnect; each event stored once before it is acknowledged, tested with Mosquitto restarted mid-stream. MQTT 3.1.1; one broker.")
add("DATA-039", "streams_a45.follow_sse streams_a45.follow_websocket streams_a45.GapTracker", "Gaps found by sequence numbers and fetched again, or refused; reconnects resume. The server must number its events. Tested with local servers.")
add("DATA-040", "streams_a45.consume_checkpointed streams_a45.kafka_source", "Position saved after each handled batch, so a crash resumes there (at least once). Kafka-compatible streams or your own source; no cloud service was used.")
add("DATA-008", "stores_a45.read_object", "One object version read with its SHA-256 and checked again later, tested against SeaweedFS. Versioning must be on. S3 interface only; no cloud account was used.")
add("DATA-015", "stores_a45.read_series", "InfluxDB 2 points with nanosecond times, sampling intervals and gaps, nothing resampled; tested on a real server. One database product.")
add("GL-081", "vault_a45.SecretStore vault_a45.VaultKV vault_a45.OSKeyring vault_a45.verify_audit", "Vault KV v2 and the system keyring with an allow list and a hash-chained audit that replays; tested on a Vault dev server and Windows. No cloud secret services.")
add("V2-187", "workspace_a45.Workspace workspace_a45.WorkspaceServer", "Self-hosted workspace: tenants see only their jobs and cancelling ends the process. Circuits to 24 qubits on one computer; not a sandbox against hostile code.")
add("CMP-126", "providers_a45.cudaq_source", "Python and C++ CUDA-Q kernels; both compiled and run on the CPU target on Linux and compared with Sansqrit. No GPU. Gates outside the written set are refused.")
add("V2-153", "providers_a45.run_cudaq", "Circuits run on CUDA-Q's qpp-cpu target give Sansqrit's amplitudes; limits and unsupported gates refused. Linux only; the GPU target was never run.")
add("V2-152", "providers_a45.submit_azure providers_a45.ionq_input providers_a45.estimate_resources", "Submission for IonQ and Quantinuum targets tested through the SDK's own target classes; local Azure estimator on a fixture. No run with an Azure account.")
add("GL-109", "providers_a45.estimate_resources", "Logical counts checked against known circuits and physical estimates under three hardware models by Microsoft's estimator. Model figures, not measured hardware.")
add("AR-216 GL-104", "devices_a45.compile_for devices_a45.snapshot devices_a45.check_conformance", "Placed, routed and rewritten for published IBM calibrations; unitary checked to 10 qubits, gates conform, changes and time reported. Greedy; not run on a device.")
add("CG-005", "devices_a45.snapshot devices_a45.run_snapshot devices_a45.load_snapshot", "Replayable snapshots of published IBM calibrations with a seeded noisy replay. Simple Pauli and readout noise; not a prediction of hardware.")
add("V2-073", "matrix_engine.FormulaPlan", "C++ kernel built and compared with NumPy on Linux, Windows and macOS in CI, with cold and warm time and peak memory; NumPy is used where it is not built.")
add("V2-176 COM-036", "supply_a45.release_review supply_a45.review_wheel supply_a45.data_inventory", "Dependencies with licences, every data file with its source, and the wheel's contents checked by a release gate. Declared metadata only; not legal advice.")
add("AR-302", "research_a45.run_experiment research_a45.list_experiments", "Four seeded experiments, each with a classical baseline, assumptions and resource counts. Ideal simulation; not evidence of an advantage.")
