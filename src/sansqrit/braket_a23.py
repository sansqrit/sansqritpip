"""Amazon Braket: the same call runs a circuit locally or on a cloud device, and never submits a paid task by accident."""
from __future__ import annotations

import hashlib
import hmac
from collections import Counter
from typing import Any

from .errors import SecurityError, ValidationError


def braket_ticket(circuit, device: str, shots: int) -> str:
    """Short code for one exact submission: this circuit, this device, this number of shots."""
    from .interop import as_ir
    text = f"{device}\n{shots}\n{as_ir(circuit).to_json(sort_keys=True)}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def run_braket(circuit, *, device: str = "local", shots: int = 1024, confirm: str | None = None, s3_folder: tuple[str, str] | None = None) -> dict[str, Any]:
    """Run on Braket's local simulator, or on the device with the given ARN.

    A cloud task costs money. The first call with an ARN therefore only raises an error that names the device, the shots and a
    ticket; calling again with ``confirm=<ticket>`` submits exactly that task with the caller's own AWS credentials. Look up the
    price of the device first. The cloud path has been tested against a stand-in only, not against AWS.
    """
    from .interop import _need, _terminal_measurements, as_ir, to_braket
    from .sdk_a21 import _check, run_braket_local
    c = as_ir(circuit)
    if device == "local":
        if confirm is not None:
            raise ValidationError("a local run needs no confirmation")
        return run_braket_local(c, shots=shots)
    if not isinstance(device, str) or not device.startswith("arn:aws") or ":braket:" not in device:
        raise ValidationError("device must be 'local' or the ARN of a Braket device")
    _check(c, shots, None)
    program = to_braket(c, measure=False)  # refuse unsupported circuits before asking for a confirmation
    ticket = braket_ticket(c, device, shots)
    if confirm is None or not hmac.compare_digest(str(confirm), ticket):
        raise SecurityError(f"nothing was submitted. This would start a paid task on {device} with {shots} shots; repeat the call with confirm={ticket!r} to submit it")
    aws = _need("braket.aws", "braket", "Amazon Braket SDK")
    task = aws.AwsDevice(device).run(program, *([s3_folder] if s3_folder else []), shots=shots)
    measured = _terminal_measurements(c, "Braket") or {q: q for q in range(c.n_qubits)}
    width = c.n_clbits if any(i.name == "measure" for i in c) else c.n_qubits
    counts: Counter = Counter()
    for bits, v in task.result().measurement_counts.items():
        counts["".join(bits[measured[b]] if b in measured else "0" for b in reversed(range(width)))] += int(v)
    return {"counts": dict(counts), "shots": shots, "backend": device, "task": task.id, "scope": "cloud task"}
