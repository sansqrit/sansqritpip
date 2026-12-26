"""What an IBM device can do, a record of how it was on one day, the time a job used and a comparison with error suppression.

    from sansqrit.ibm_a32 import IBMQuantum
    from sansqrit.ibm_a47 import snapshot, capability_manifest, used, compare_suppression

    ibm = IBMQuantum()
    taken = snapshot(ibm, "ibm_fez")          # plain JSON with a digest; keep it next to your results
    capability_manifest(taken)                # qubits, gates, links, typical error rates, what a job may ask for
    device_of(taken)                          # the same device later, without a network
    used(ibm, job)                            # quantum seconds IBM counted for a job
    compare_suppression(ibm, circuit, backend="ibm_fez", shots=1024)

Everything but ``device_of`` and ``capability_manifest`` asks IBM and therefore needs your account. ``compare_suppression`` sends two jobs,
which use quantum time of your account.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from statistics import median
from typing import Any, Mapping
from urllib.parse import quote

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError, VerificationError
from .ibm_a32 import SUPPRESSION, IBMDevice, IBMQuantum, IBMQuantumError

_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_MAX_BITS = 12  # the readout correction builds 2**bits numbers


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def snapshot(client: IBMQuantum, name: str) -> dict[str, Any]:
    """IBM's two descriptions of a device as they are now, with the time and a digest of the whole."""
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValidationError("a device name has letters, digits, _ and -")
    _, configuration = client._call("GET", f"/backends/{name}/configuration", f"the description of {name}")
    _, properties = client._call("GET", f"/backends/{name}/properties", f"the error rates of {name}")
    IBMDevice.from_api(configuration, properties)  # refuse a form that could not be read again
    body = {"schema": "sansqrit.ibm-snapshot/1", "device": name, "taken": datetime.now(timezone.utc).isoformat(timespec="seconds"), "configuration": configuration, "properties": properties}
    return {**body, "sha256": _digest(body)}


def device_of(taken: Mapping[str, Any]) -> IBMDevice:
    """The device of a snapshot. A changed snapshot is refused."""
    if not isinstance(taken, Mapping) or taken.get("schema") != "sansqrit.ibm-snapshot/1":
        raise ValidationError("this is not a device snapshot of a known version")
    if _digest({k: v for k, v in taken.items() if k != "sha256"}) != taken.get("sha256"):
        raise VerificationError("the snapshot was changed after it was taken")
    return IBMDevice.from_api(taken["configuration"], taken["properties"])


def capability_manifest(taken: Mapping[str, Any]) -> dict[str, Any]:
    """What a program for the device may contain and how good it was, from a snapshot alone."""
    d = device_of(taken)
    links = [e for e in d.links.values() if e is not None]
    readout = [e for e in d.readout.values() if e is not None]
    body = {"schema": "sansqrit.ibm-capabilities/1", "device": d.name, "taken": taken["taken"], "snapshot_sha256": taken["sha256"], "qubits": d.qubits, "working_qubits": len(d.readout),
            "two_qubit_gate": d.pair, "directed": d.directed, "links": len(d.links), "max_shots": d.max_shots, "conditional_gates": d.conditions,
            "basis_gates": sorted(map(str, taken["configuration"]["basis_gates"])), "median_link_error": median(links) if links else None, "median_readout_error": median(readout) if readout else None,
            "suppression": sorted(SUPPRESSION)}
    return {**body, "sha256": _digest(body)}


def used(client: IBMQuantum, job: str) -> dict[str, Any]:
    """The time IBM counted for a job: ``{"job", "quantum_seconds", "created", "finished"}``. The job must be one sent from this computer."""
    client._find(job)
    _, d = client._call("GET", f"/jobs/{quote(job, safe='')}/metrics", "the time the job used")
    try:
        seconds = float(d["usage"]["quantum_seconds"])
        times = d.get("timestamps") or {}
        if not 0 <= seconds < 1e7:
            raise ValueError
    except (KeyError, TypeError, ValueError, AttributeError):
        raise IBMQuantumError("the time of the job has an unexpected form") from None
    return {"job": job, "quantum_seconds": seconds, "created": times.get("created"), "finished": times.get("finished")}


def measured_qubits(client: IBMQuantum, job: str) -> list[int]:
    """The physical qubit read into each classical bit of a one-circuit job, bit 0 first."""
    row = client._find(job)
    program = json.loads(row["programs"])[0]
    at = {int(b): int(q) for b, q in re.findall(r"c\[(\d+)\] = measure \$(\d+);", program["qasm"])}
    if sorted(at) != list(range(program["bits"])):
        raise ValidationError("every classical bit must be measured once")
    return [at[b] for b in range(program["bits"])]


def correct_readout(counts: Mapping[str, int], errors: list[float]) -> dict[str, float]:
    """Undo independent readout errors, ``errors[b]`` for classical bit ``b`` (the rightmost letter is bit 0), read wrong equally often from 0 and 1.

    The exact inverse can give small negative numbers; they are set to zero and the rest is scaled to one. This is an estimate, not a measurement.
    """
    bits = len(errors)
    if not 1 <= bits <= _MAX_BITS:
        raise ResourceLimitExceeded(f"the correction works for 1 to {_MAX_BITS} bits")
    total = sum(counts.values())
    if total < 1 or any(len(k) != bits or set(k) - {"0", "1"} or v < 0 for k, v in counts.items()) or any(not 0 <= e < 0.5 for e in errors):
        raise ValidationError("give counts over the same bits as the error rates, each rate from 0 to below 0.5")
    p = np.zeros(1 << bits)
    for k, v in counts.items():
        p[int(k, 2)] = v / total
    cube = p.reshape((2,) * bits)  # axis 0 is the highest bit
    for bit, e in enumerate(errors):
        inverse = np.array([[1 - e, -e], [-e, 1 - e]]) / (1 - 2 * e)
        cube = np.moveaxis(np.tensordot(inverse, cube, axes=([1], [bits - 1 - bit])), 0, bits - 1 - bit)
    p = np.clip(cube.reshape(-1), 0, None)
    p /= p.sum()
    return {format(i, f"0{bits}b"): float(x) for i, x in enumerate(p) if x > 0}


def distance(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """Total variation distance of two distributions, from 0 (equal) to 1. Counts are accepted."""
    ta, tb = sum(a.values()), sum(b.values())
    if ta <= 0 or tb <= 0:
        raise ValidationError("a distribution cannot be empty")
    return 0.5 * sum(abs(a.get(k, 0) / ta - b.get(k, 0) / tb) for k in set(a) | set(b))


def compare_suppression(client: IBMQuantum, circuit: Any, *, backend: str, shots: int = 1024, suppress: tuple[str, ...] = ("decoupling",), ideal: Mapping[str, float] | None = None,
                        max_seconds: int = 30, timeout: float | None = None, seed: int = 0) -> dict[str, Any]:
    """Run one circuit twice, as it is and with IBM's error suppression, and report both results raw and corrected for readout.

    ``ideal`` is the distribution a perfect device would give; with it each result gets its distance from that. Suppression does not have to
    make a result better, and on one run a difference can be chance.
    """
    if not suppress:
        raise ValidationError("name at least one kind of suppression")
    device = client.device(backend)
    sent = {name: client.submit(circuit, backend=backend, shots=shots, max_seconds=max_seconds, name=f"compare {name}", seed=seed, suppress=how)["job"] for name, how in (("raw", ()), ("suppressed", tuple(suppress)))}
    out: dict[str, Any] = {"schema": "sansqrit.ibm-suppression/1", "backend": backend, "shots": shots, "suppression": sorted(suppress), "runs": {}}
    for name, job in sent.items():
        counts = client.result(job, timeout=timeout)["programs"][0]["counts"]
        qubits = measured_qubits(client, job)
        errors = [device.readout.get(q) for q in qubits]
        corrected = correct_readout(counts, errors) if all(e is not None and 0 <= e < 0.5 for e in errors) and len(qubits) <= _MAX_BITS else None
        row = {"job": job, "qubits": qubits, "counts": counts, "readout_error_rates": errors, "readout_corrected": corrected, "quantum_seconds": used(client, job)["quantum_seconds"]}
        if ideal is not None:
            row["distance_from_ideal"] = distance(counts, ideal)
            row["corrected_distance_from_ideal"] = None if corrected is None else distance(corrected, ideal)
        out["runs"][name] = row
    if not math.isfinite(sum(r["quantum_seconds"] for r in out["runs"].values())):
        raise IBMQuantumError("the used time is not a number")
    return out


__all__ = ["snapshot", "device_of", "capability_manifest", "used", "measured_qubits", "correct_readout", "distance", "compare_suppression"]
