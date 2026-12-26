# Alpha 32: IBM Quantum, and working with devices

Your circuits can now run on IBM Quantum computers with your own account: from Python, from the command line and from the circuit editor. An admin page keeps the API key. Around it are tools for devices in general: limits with a way out, agreement before sending, a job queue, one job on several backends, corrected averages and drift.

**The IBM connection has not been used with the real service yet.** It was tested against a local stand-in for IBM's service, written from IBM's published interface, and Qiskit accepts the programs for two published IBM devices, Fez and Sherbrooke. A first run with a real account may show differences. Roadmap row V2-151 stays partial until then.

This release closes 6 roadmap rows. 432 rows of the A20 backlog remain open: 149 partial, 255 not available and 28 outside the package. REV-021, the correction of device errors, stays partial as well, because it has never run on hardware.

| module | what it does |
|---|---|
| `ibm_a32` | account, devices, translation for a device, jobs, results |
| `ibm_desk_a32` | the same for the service and the command line |
| `devices_a32` | limits of a device, agreement before sending, queue, replay on several backends |
| `suppress_a32` | averages with and without correction of device errors |
| `lab_a32` | the device lab in the browser |
| `drift_a32` | devices that get worse after a calibration |

## IBM Quantum in five steps

You need an IBM Cloud API key and the CRN of a Qiskit Runtime instance. Both are on your page at quantum.cloud.ibm.com. Nothing else has to be installed; Qiskit is not needed.

1. Start the service. It prints four addresses.

   ```text
   python -m sansqrit.service_a30 --home my-circuits
   ```

2. Open the `admin` address, enter the API key and the instance, and press **Save**. **Test connection** signs in and counts the devices; it runs no job.
3. Open the `editor` address, draw a circuit and press **Compile**.
4. Choose a device or leave "least busy", and press **Run on IBM Quantum**. The job number appears at once. You can close the page.
5. The counts appear when IBM is done, and can be saved as JSON. Older jobs are under "Earlier jobs".

To use another key later, enter it on the admin page and press **Replace**. The next request uses it. **Delete saved account** removes the file.

Running a job uses quantum time of your account, which can cost money. IBM stops a job after `max_seconds` of quantum time, 120 if you give nothing else.

### From Python

```text
from sansqrit.ibm_a32 import IBMQuantum
from sansqrit.quantum import CircuitIR

circuit = CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1])
with IBMQuantum() as ibm:                       # saved account, or the two environment variables
    job = ibm.submit(circuit, shots=1000)       # returns as soon as IBM has accepted the job
    print(job["job"], job["backend"])
    print(ibm.status(job["job"])["state"])      # queued, running, done, failed or cancelled
    print(ibm.result(job["job"], timeout=600)["programs"][0]["counts"])
```

`await ibm.wait(job)` is the same for asynchronous programs. The environment variables are `IBM_QUANTUM_API_KEY` and `IBM_QUANTUM_INSTANCE_CRN`. They win over the saved account.

### From the command line

```text
sansqrit ibm save
sansqrit ibm backends
sansqrit ibm program bell.sq --backend ibm_fez
sansqrit ibm submit bell.sq --shots 1000
sansqrit ibm result JOB
```

`program` prints the OpenQASM 3 text without sending it.

### Where the key goes

- It is sent to IBM's sign-in address `iam.cloud.ibm.com` and nowhere else. The token that comes back is valid for an hour, stays in memory and is renewed.
- On Windows the saved file is encrypted for your Windows user. On other systems it is a file that only your user can read, and it is not encrypted.
- The key never appears in answers of the service, in error messages or in logs. The admin page shows its last four characters.
- The service listens on this computer only. The admin page needs a token of its own; the token of the editor cannot read or change the account.

### What is sent

The circuit is placed on connected qubits with low published error rates, routed, and written with the gates of the device (`rz`, `sx`, `x` and its two-qubit gate). The text is read back and checked against the device before it is sent. This needs no account:

```python
from sansqrit.ibm_a32 import IBMDevice, to_ibm
from sansqrit.quantum import CircuitIR

line = [[0, 1], [1, 2], [2, 3]]
device = IBMDevice.from_api({"backend_name": "example", "n_qubits": 4, "basis_gates": ["cz", "id", "rz", "sx", "x"], "coupling_map": line})
program = to_ibm(CircuitIR(3, 3).h(0).cx(0, 2).measure([0, 1, 2], [0, 1, 2]), device)
print(program["qasm"].splitlines()[0], program["gates"])
```

### When something goes wrong

| error | reason |
|---|---|
| `IBMCredentialsError` | no account, a wrong key, or a key without access to the instance |
| `IBMProgramError` | the circuit does not fit the device, or IBM refused the program |
| `IBMLimitError` | no quantum time left, or too many jobs |
| `IBMUnavailableError` | IBM does not answer. Reading is repeated; a job is never sent twice |
| `IBMQueueTimeout` | your waiting time is over. The job goes on, and `result` can be called again |

## What a device does not allow

```python
from sansqrit.device_profile import DeviceProfile
from sansqrit.devices_a32 import device_findings, route_for
from sansqrit.quantum import CircuitIR

gates = {"Rz": 1e-9, "SX": 3e-8, "X": 3e-8, "CNOT": 3e-7}
line = DeviceProfile("line", 4, tuple(gates), ((0, 1), (1, 2), (2, 3)), gates, (1e-4,) * 4, (1e-4,) * 4)
circuit = CircuitIR(4).x(0).cx(0, 3)
for f in device_findings(circuit, line):
    print(f["problem"], "-", f["suggestion"])
print(device_findings(route_for(circuit, line), line))
```

`require_device` raises an error with the same text. `negotiate` asks several targets whether they can run a circuit and lists every reason against it. `send_to_first` sends to the first that can. If none can, nothing is sent.

## The device lab

The service prints a `lab` address. There you set qubits, links, T1, T2 and error rates of an invented device, choose a circuit or one of your compiled programs, and run it. Each run is kept with its device, circuit, seed, counts, 95% intervals, the exact values of the model and those of a perfect device.

`DeviceQueue` is the queue behind it: one job at a time in order of arrival, each in its own process. Cancelling a running job ends its process. Up to 8 qubits.

## One job on several backends

```python
from sansqrit.devices_a32 import pack_job, replay_job
from sansqrit.quantum import CircuitIR

job = pack_job(CircuitIR(3).h(0).cx(0, 1).ry(0.7, 2), shots=2000, seed=1)
answer = replay_job(job, ["dense", "diagram"])
print(answer["agree"], answer["chance"])
```

Other names are `basis`, `stabilizer`, `factor`, `aer`, `cirq`, `braket` and `stim`. Backends agree if chance explains the difference of their counts.

## Corrected averages next to the raw ones

```python
from sansqrit.device_a24 import DeviceRecord
from sansqrit.device_profile import DeviceProfile
from sansqrit.quantum import CircuitIR
from sansqrit.suppress_a32 import corrected_averages, model_runner

gates = {"H": 3e-8, "X": 3e-8, "CNOT": 3e-7}
pair = DeviceProfile("pair", 2, tuple(gates), ((0, 1),), gates, (1e-3,) * 2, (1e-3,) * 2, {"CNOT": 0.02})
device = DeviceRecord("example", "1", pair, ((0.02, 0.05),) * 2)
r = corrected_averages(CircuitIR(2).h(0).cx(0, 1), {"ZZ": {0: "Z", 1: "Z"}}, model_runner(device), shots=4000)
for name, v in r["averages"]["ZZ"].items():
    print(name, round(v["value"], 3), "+-", round(v["error"], 3))
print(r["shots"])
```

`ibm_runner` does the same on an IBM device and refuses jobs above a number of shots that you set. The correction rests on assumptions: qubits are read independently, and repeating a gate raises its error evenly. If they do not hold, a corrected value can be further from the truth than the raw one. The standard errors do not cover this. IBM's own methods can be switched on with `submit(..., suppress=["decoupling", "twirling"])`.

## Drift

`ramsey_decay` and `pulse_error_after` simulate a frequency or an angle that wanders after a calibration, and compare with the known formulas. `recalibrate_after` tells when the average error reaches a limit. The model is an Ornstein-Uhlenbeck process; real devices also jump.

```python
from sansqrit.drift_a32 import recalibrate_after

print(round(recalibrate_after(sigma=0.05, tau=3600.0, gates=21, limit=0.05)))
```

## Not covered

- No run on a real device and no contact with IBM's service.
- IBM devices with the gate `ecr` are supported, but IBM's documents did not say whether a program may use it without defining it.
- Sampler jobs only. Estimator, sessions, batches and fractional gates (`rx`, `rzz` with angles) are not used.
- The service is for one computer and one user. It is not a hosted service with accounts for many people.
