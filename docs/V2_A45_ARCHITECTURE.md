# Alpha 45: servers, devices, providers and release review

Nineteen roadmap rows. Each connector was tested against a real server or library in CI, not against a copy of one;
nothing was run on a cloud account or a quantum computer.

```python
from sansqrit import run_experiment, data_inventory

r = run_experiment("grover", bits=6, seed=1)
print(r["result"]["success_probability"], r["baseline"]["expected_queries"], r["assumptions"])
assert r["result"]["success_probability"] > 0.99 and data_inventory()["undeclared"] == []
```

## Streams and stores (DATA-008, 015, 037 to 040)

| Call | What it does | Tested against |
|---|---|---|
| `replay_kafka` | reads offsets again and proves none is missing | Redpanda |
| `MqttCollector` | kept session, reconnect, each event stored once | Mosquitto, restarted during the test |
| `follow_sse`, `follow_websocket` | finds holes by sequence number and fetches them | local servers |
| `consume_checkpointed` | continues at the saved position (at least once) | Redpanda and test sources |
| `read_object` | one object version with its SHA-256 | SeaweedFS 4.59 |
| `read_series` | exact times and sampling intervals, no resampling | InfluxDB 2.7 |

No cloud service was used. A Kafka-compatible cloud stream uses the same code, but none was tried.

## Secrets (GL-081)

`SecretStore` with `VaultKV` or `OSKeyring`. Values never appear in `repr`, pickles or the audit log; the log is a hash
chain (`verify_audit`). Keep `store.head` elsewhere to notice a shortened log. Tested against a Vault development server
and the Windows Credential Manager.

## Workspace (V2-187)

`python -m sansqrit.workspace_a45 token` makes a token; `serve <folder> tenants.json` starts the service. Each tenant sees
only its own jobs; cancelling ends the job's process. Jobs are circuits of at most 24 qubits. Tenants share one computer and
one operating-system user: this separates cooperating teams, it is not a sandbox against hostile code.

## Devices (AR-216, CG-005, GL-104)

`snapshot("fake_sherbrooke")` copies the calibration that IBM published in `qiskit-ibm-runtime`. `compile_for` chooses
connected qubits, routes, rewrites into the device's gates and directions, checks the unitary (to 10 qubits) and reports
gates, depth, estimated success and time. `run_snapshot` replays with a simple Pauli and readout noise model. The chooser
and router are greedy, not optimal. No circuit was run on a device.

## Providers (CMP-126, V2-153, V2-152, GL-109)

`cudaq_source` writes Python or C++ kernels; `run_cudaq` runs them on CUDA-Q's CPU target (Linux). The GPU target is
refused when there is no NVIDIA GPU, and was never run. `submit_azure` sends to IonQ or Quantinuum targets of your own
workspace; it was tested through the SDK's own target classes with the upload replaced, never with an account.
`estimate_resources` uses Microsoft's estimator locally; the figures rest on its hardware and error-correction models.

## Native kernel (V2-073)

Build with `SANSQRIT_BUILD_NATIVE=1 pip install .` and a C++ compiler. CI builds and compares it on Linux, Windows and
macOS and prints cold and warm time and peak memory (`tools/native_benchmark.py`). Without it NumPy is used.

## Release review (V2-176, COM-036)

`python -m sansqrit.supply_a45 review` lists the installed dependencies with their licences and every data file with its
source; `wheel <file>` checks that a wheel holds only this package and declared data. It reads declarations; it is not
legal advice and checks no vulnerability database.

## Experiments (AR-302)

`list_experiments()` / `run_experiment(name, seed=...)`: each returns result, classical baseline, assumptions and resources.
These are ideal simulations and no evidence of an advantage.

## Extras

`streams`, `objects`, `vault`, `devices`, `azure`, `cudaq` (Linux).
