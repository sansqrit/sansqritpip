"""Gate arithmetic for the visual builder (G-22, NEW-011), so that it and the library are one engine.

``python -m sansqrit.builder_a46`` reads one JSON request from standard input and writes one JSON answer (``--serve``: one
per line):

    {"qubits": n, "amplitudes": [[index, re, im], ...], "ops": [[gate, [qubits], [parameters]], ...]}

Bit ``q`` of an index is qubit ``q``; controls come before targets. Gate names are matched without regard to case. It only
calculates: it opens no file and no connection, and an unknown gate or a bad index is refused."""
from __future__ import annotations

import json
import sys

import numpy as np

from . import __version__
from .quantum.matrices import SINGLE_PARAM, SINGLE_STATIC, THREE_STATIC, TWO_PARAM, TWO_STATIC, gate_matrix
from .quantum.simulator import apply_matrix

MAX_QUBITS = 20
_NAMES = {n.lower(): n for table in (SINGLE_STATIC, SINGLE_PARAM, TWO_STATIC, TWO_PARAM, THREE_STATIC) for n in table} | {"p": "Phase"}


def run(request: dict) -> dict:
    n = request["qubits"]
    if type(n) is not int or not 1 <= n <= MAX_QUBITS:
        raise ValueError(f"qubits must be a whole number from 1 to {MAX_QUBITS}")
    psi = np.zeros(1 << n, dtype=complex)
    for index, re, im in request["amplitudes"]:
        if type(index) is not int or not 0 <= index < psi.size:
            raise ValueError("an amplitude index is outside the register")
        psi[index] = complex(re, im)
    for name, qubits, params in request["ops"]:
        qubits = tuple(qubits)
        if not qubits or len(set(qubits)) != len(qubits) or not all(type(q) is int and 0 <= q < n for q in qubits):
            raise ValueError(f"bad qubits for {name}: {list(qubits)}")
        if str(name).lower() == "mcz":
            u = gate_matrix("MCZ", (), len(qubits))
        elif str(name).lower() in _NAMES:
            u = gate_matrix(_NAMES[str(name).lower()], tuple(float(p) for p in params))
        else:
            raise ValueError(f"unknown gate {name!r}")
        if u.shape[0] != 1 << len(qubits):
            raise ValueError(f"{name} does not act on {len(qubits)} qubit(s)")
        psi = apply_matrix(psi, n, u, qubits)
    kept = np.flatnonzero(np.abs(psi) > 1e-12)
    return {"amplitudes": [[int(i), float(psi[i].real), float(psi[i].imag)] for i in kept], "engine": "sansqrit " + __version__}


def answer(text: str) -> dict:
    try:
        return run(json.loads(text))
    except Exception as e:  # the builder shows the message; a traceback would not help its user
        return {"error": f"{type(e).__name__}: {e}"}


def main(argv: list[str] | None = None) -> int:
    """With ``--serve``: one request per line, one answer per line, until the input closes."""
    if "--serve" in (sys.argv[1:] if argv is None else argv):
        for line in sys.stdin:
            sys.stdout.write(json.dumps(answer(line)) + "\n")
            sys.stdout.flush()
        return 0
    result = answer(sys.stdin.read())
    json.dump(result, sys.stdout)
    return 1 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
