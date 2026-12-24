"""A state vector split over local worker processes, with counted exchange and recovery from a lost worker (V2-084, V2-085).

    with ShardedRun(circuit, workers=4, checkpoint="run.ckpt", every=10) as run:
        run.run()
        run.state(), run.bytes_exchanged

Worker w holds the amplitudes whose highest bits are w. A gate on low qubits is done inside each worker. A gate on high qubits
first swaps halves of the shards between pairs of workers, so that the qubit becomes a low one; these bytes are counted. Every
``every`` gates the shards are written to the checkpoint. If a worker dies, all workers are started again and continue from the
last checkpoint; after ``max_restarts`` the run fails with an error instead of waiting. The workers are processes on one
computer, started with ``multiprocessing``; this is not a run over a network.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
from typing import Any

import numpy as np

from .errors import ResourceLimitExceeded, ValidationError, VerificationError, FeatureNotAvailableError
from .interop import as_ir
from .quantum.circuit_ir import CircuitIR

__all__ = ["ShardedRun"]


def _apply(shard: np.ndarray, matrix: np.ndarray, qubits: list[int]) -> np.ndarray:
    """Apply a gate on local qubits; qubits[0] is the lowest index of the matrix."""
    n = shard.size.bit_length() - 1
    k = len(qubits)
    t = shard.reshape((2,) * n)
    axes = [n - 1 - q for q in reversed(qubits)]
    out = np.tensordot(matrix.reshape((2,) * (2 * k)), t, axes=(list(range(k, 2 * k)), axes))
    return np.moveaxis(out, list(range(k)), axes).reshape(-1)


def _worker(conn) -> None:
    try:
        _serve(conn)
    except (EOFError, OSError):  # the parent closed the pipe
        return


def _serve(conn) -> None:
    shard = np.zeros(1, dtype=complex)
    while True:
        command, payload = conn.recv()
        if command == "load":
            shard = np.array(payload, dtype=complex)
            conn.send(None)
        elif command == "gate":
            shard = _apply(shard, *payload)
            conn.send(None)
        elif command == "half":  # send the amplitudes whose local bit q equals b
            q, b = payload
            index = np.arange(shard.size)
            conn.send(shard[(index >> q) & 1 == b])
        elif command == "put":
            q, b, values = payload
            index = np.arange(shard.size)
            shard[(index >> q) & 1 == b] = values
            conn.send(None)
        elif command == "get":
            conn.send(shard)
        else:
            return


class ShardedRun:
    def __init__(self, circuit, *, workers: int = 2, checkpoint: str | None = None, every: int = 16, max_restarts: int = 2,
                 max_qubits: int = 24, timeout: float = 60.0):
        c = as_ir(circuit)
        if workers not in (1, 2, 4, 8):
            raise ValidationError("the number of workers is 1, 2, 4 or 8")
        high = workers.bit_length() - 1
        if c.n_qubits > max_qubits:
            raise ResourceLimitExceeded(f"at most {max_qubits} qubits")
        if type(every) is not int or every < 1 or type(max_restarts) is not int or max_restarts < 0 or not timeout > 0:
            raise ValidationError("every and timeout are positive, max_restarts is not negative")
        self.n, self.workers, self.high, self.local = c.n_qubits, workers, high, c.n_qubits - high
        self.gates: list[tuple[np.ndarray, list[int]]] = []
        for i in c:
            if i.name == "barrier":
                continue
            if not i.is_gate or i.condition is not None:
                raise FeatureNotAvailableError("only circuits of gates are split; measure from the final state")
            if len(i.qubits) > self.local:
                raise ValidationError("there are more workers than the circuit can be split into for its widest gate")
            one = CircuitIR(len(i.qubits)).append(i.name, range(len(i.qubits)), i.numeric_params(), matrix=i.matrix)
            self.gates.append((one.unitary_matrix(), list(i.qubits)))
        self.phase = np.exp(1j * c.global_phase)
        self.every, self.max_restarts, self.checkpoint, self.timeout = every, max_restarts, checkpoint, float(timeout)
        self.id = hashlib.sha256(json.dumps([c.to_dict(), workers], sort_keys=True).encode()).hexdigest()
        self.bytes_exchanged = 0
        self.restarts = 0
        self.processes: list[Any] = []
        self.pipes: list[Any] = []
        self.done = 0
        self._snapshot = self._initial()

    # -------------------------------------------------------------- storage
    def _initial(self):
        if self.checkpoint and os.path.exists(self.checkpoint):
            with np.load(self.checkpoint, allow_pickle=False) as f:
                head, state = json.loads(str(f["head"])), f["state"]
            if head.get("id") != self.id:
                raise VerificationError("the checkpoint belongs to another circuit or another number of workers")
            if hashlib.sha256(state.tobytes()).hexdigest() != head.get("digest"):
                raise VerificationError("the checkpoint is damaged")
            self.done = head["done"]
            return state.copy()
        state = np.zeros(1 << self.n, dtype=complex)
        state[0] = 1
        return state

    def _save(self, state: np.ndarray, done: int) -> None:
        self._snapshot, self.done = state, done
        if self.checkpoint:
            head = json.dumps({"id": self.id, "done": done, "digest": hashlib.sha256(state.tobytes()).hexdigest()})
            temporary = self.checkpoint + ".tmp.npz"
            np.savez(temporary, head=np.array(head), state=state)
            os.replace(temporary, self.checkpoint)

    # -------------------------------------------------------------- workers
    def _start(self) -> None:
        context = mp.get_context("spawn")
        self.processes, self.pipes = [], []
        for _ in range(self.workers):
            here, there = context.Pipe()
            p = context.Process(target=_worker, args=(there,), daemon=True)
            p.start()
            there.close()
            self.processes.append(p)
            self.pipes.append(here)

    def _ask(self, w: int, command: str, payload: Any = None) -> None:
        self.pipes[w].send((command, payload))

    def _answer(self, w: int) -> Any:
        if not self.pipes[w].poll(self.timeout):
            raise BrokenPipeError(f"worker {w} did not answer in {self.timeout} s")
        return self.pipes[w].recv()

    def _all(self, command: str, payloads) -> list[Any]:
        for w, payload in enumerate(payloads):
            self._ask(w, command, payload)
        return [self._answer(w) for w in range(self.workers)]

    def close(self) -> None:
        for pipe in self.pipes:
            try:
                pipe.send(("stop", None))
                pipe.close()
            except (OSError, ValueError):
                pass
        for p in self.processes:
            p.join(5)
            if p.is_alive():
                p.terminate()
        self.processes, self.pipes = [], []

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        self.close()

    # -------------------------------------------------------------- run
    def _exchange(self, high: int, low: int) -> None:
        """Swap the global qubit ``local + high`` with the local qubit ``low``."""
        for w in range(self.workers):
            if w >> high & 1:
                continue
            other = w | 1 << high
            self._ask(w, "half", (low, 1))
            self._ask(other, "half", (low, 0))
            mine, theirs = self._answer(w), self._answer(other)
            self._ask(w, "put", (low, 1, theirs))
            self._ask(other, "put", (low, 0, mine))
            self._answer(w), self._answer(other)
            self.bytes_exchanged += mine.nbytes + theirs.nbytes

    def _gate(self, matrix: np.ndarray, qubits: list[int]) -> None:
        free = [q for q in range(self.local) if q not in qubits]
        swaps, local = [], []
        for q in qubits:
            if q >= self.local:
                low = free.pop()
                swaps.append((q - self.local, low))
                q = low
            local.append(q)
        for high, low in swaps:
            self._exchange(high, low)
        self._all("gate", [(matrix, local)] * self.workers)
        for high, low in reversed(swaps):
            self._exchange(high, low)

    def _gather(self) -> np.ndarray:
        return np.concatenate(self._all("get", [None] * self.workers))

    def run(self, *, stop_after: int | None = None) -> "ShardedRun":
        """Run to the end, or for ``stop_after`` gates. Lost workers are replaced; too many losses raise ``VerificationError``."""
        end = len(self.gates) if stop_after is None else min(len(self.gates), self.done + stop_after)
        while self.done < end:
            try:
                if not self.processes:
                    self._start()
                size = 1 << self.local
                self._all("load", [self._snapshot[w * size:(w + 1) * size] for w in range(self.workers)])
                k = self.done
                while k < end:
                    self._gate(*self.gates[k])
                    k += 1
                    if k % self.every == 0 or k == end:
                        self._save(self._gather(), k)
            except (BrokenPipeError, EOFError, OSError) as e:
                self.close()
                self.restarts += 1
                if self.restarts > self.max_restarts:
                    raise VerificationError(f"workers were lost {self.restarts} times; stopped at gate {self.done}: {e}") from e
        return self

    def state(self) -> np.ndarray:
        if self.done < len(self.gates):
            raise VerificationError(f"only {self.done} of {len(self.gates)} gates have run")
        return self._snapshot * self.phase
