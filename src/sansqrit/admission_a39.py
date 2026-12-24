"""Plans requests in a process of their own, with limits on time and memory.

    planner = Planner(seconds=5, memory_bytes=1 << 30)
    planner.plan(("acme", "ana"), "optimization.knapsack@1.0.0", {"values": [6, 5], "weights": [3, 2], "capacity": 4}, {})["resources"]

A request of a few bytes can ask for a plan over a billion days. How large a job is becomes known only while it is planned, so
the service must not do that in the process that serves everybody. Here a plan that takes too long or too much memory ends its
process, the caller gets ``ResourceLimitExceeded``, and the next request gets a new process. The processes stay alive between
requests, because starting one takes seconds. Every person plans one request at a time, in the order of arrival. Who sends
requests that must be stopped has to pause, longer each time; an organisation too, if several of its people do that.
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping

from . import errors
from .errors import ResourceLimitExceeded, SansqritError, ValidationError

_START = 120.0  # seconds that a new process may take until it is ready


class TooManyRequests(ResourceLimitExceeded):
    """Come back later: a rate limit or a full queue, not a job that is too large."""

    code = "SQ-402"
    default_remediation = "Wait for the time given in Retry-After and send the same request with the same key."


class _Process:
    def __init__(self, imports: tuple[str, ...], memory_bytes: int):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[1]), *filter(None, [os.environ.get("PYTHONPATH")])]), "PYTHONDONTWRITEBYTECODE": "1"}
        self.child = subprocess.Popen([sys.executable, "-c", "from sansqrit.admission_a39 import _child; _child()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
        if self.ask({"imports": list(imports), "memory": memory_bytes}, _START) != {"ready": True}:
            self.end()
            raise ResourceLimitExceeded("the process that plans requests did not start")

    def ask(self, message: Mapping[str, Any], seconds: float) -> dict[str, Any] | None:
        """The answer, or None if the process ended or was ended because time was over."""
        over = threading.Timer(seconds, self.child.kill)
        over.daemon = True
        over.start()
        try:
            self.child.stdin.write(json.dumps(message).encode() + b"\n")
            self.child.stdin.flush()
            line = self.child.stdout.readline()
            return json.loads(line) if line.endswith(b"\n") else None
        except (OSError, ValueError):
            return None
        finally:
            over.cancel()

    def end(self) -> None:
        if self.child.poll() is None:
            self.child.kill()
        self.child.wait()
        for pipe in (self.child.stdin, self.child.stdout):
            try:
                pipe.close()
            except OSError:
                pass


class Planner:
    """At most ``processes`` processes that plan; they start when they are needed.

    The first part of a ``person`` that is a tuple is its organisation. After a stopped plan the person pauses for 10 seconds, then
    20, 40 and so on up to 10 minutes; the organisation from the fourth stopped plan on. Ten minutes without one clear the record.
    """

    def __init__(self, imports: tuple[str, ...] = (), *, seconds: float = 5.0, memory_bytes: int = 1 << 30, processes: int = 2, patience: float = 20.0):
        if not 0 < seconds <= 60 or memory_bytes < 1 << 26 or type(processes) is not int or not 1 <= processes <= 16:
            raise ValidationError("a planner needs up to 60 seconds, at least 64 MiB and 1 to 16 processes")
        self.imports, self.seconds, self.memory_bytes, self.patience = tuple(imports), float(seconds), memory_bytes, patience
        self._idle: list[_Process] = []
        self._all: set[_Process] = set()
        self._places, self._line, self._lock, self._people, self._closed = processes, deque(), threading.Condition(), {}, False
        self._stopped: dict[Any, tuple[int, float]] = {}  # how many plans of a person or an organisation were stopped, and when last

    @contextmanager
    def _turn(self, person: Any):
        """One request of a person at a time, and no more requests at once than there are processes."""
        end, ticket = time.monotonic() + self.patience, object()
        with self._lock:
            self._pause(person)
            entry = self._people.setdefault(person, [threading.Lock(), 0])
            entry[1] += 1
        try:
            if not entry[0].acquire(timeout=self.patience):
                raise TooManyRequests("your earlier requests are still being planned", details={"retry_after": 5})
            try:
                with self._lock:
                    self._pause(person)  # an earlier request of the same person may have been stopped just now
                    self._line.append(ticket)
                    if not self._lock.wait_for(lambda: self._places and self._line[0] is ticket, timeout=max(0.0, end - time.monotonic())):
                        self._line.remove(ticket)
                        self._lock.notify_all()
                        raise TooManyRequests("the service is planning other requests", details={"retry_after": 5})
                    self._line.popleft()
                    self._places -= 1
                    self._lock.notify_all()
                try:
                    yield
                finally:
                    with self._lock:
                        self._places += 1
                        self._lock.notify_all()
            finally:
                entry[0].release()
        finally:
            with self._lock:
                entry[1] -= 1
                if not entry[1]:
                    self._people.pop(person, None)

    @staticmethod
    def _names(person: Any) -> list[tuple[Any, int]]:
        """Who has to pause, and after how many stopped plans."""
        return [(("person", person), 0), *([(("organisation", person[0]), 3)] if isinstance(person, tuple) and person else [])]

    def _pause(self, person: Any) -> None:
        now = time.monotonic()
        for name, spared in self._names(person):
            times, last = self._stopped.get(name, (0, 0.0))
            left = last + min(600.0, 10.0 * 2 ** (times - spared - 1)) - now if times > spared else 0.0
            if left > 0:
                raise TooManyRequests("too many requests whose size could not be worked out", details={"retry_after": int(left) + 1}, remediation="Make the problem smaller, and wait for the time given.")

    def _note_stop(self, person: Any) -> None:
        now = time.monotonic()
        self._stopped = {k: v for k, v in self._stopped.items() if now - v[1] < 600}
        for name, _ in self._names(person):
            self._stopped[name] = (min(self._stopped.get(name, (0, 0.0))[0] + 1, 20), now)

    def _take(self) -> _Process:
        with self._lock:
            if self._closed:
                raise TooManyRequests("the service is stopping", details={"retry_after": 30})
            while self._idle:
                p = self._idle.pop()
                if p.child.poll() is None:
                    return p
                self._all.discard(p)
                p.end()
        p = _Process(self.imports, self.memory_bytes)
        with self._lock:
            self._all.add(p)
        return p

    def plan(self, person: Any, function: str, inputs: Mapping[str, Any], options: Mapping[str, Any]) -> dict[str, Any]:
        """``Plan.to_dict()`` of a request with JSON inputs. Errors of the function come back as the same exceptions."""
        with self._turn(person):
            p = self._take()
            answer = p.ask({"function": function, "inputs": inputs, "options": dict(options)}, self.seconds)
            with self._lock:
                if answer is not None and not self._closed:
                    self._idle.append(p)
                else:
                    self._all.discard(p)
                    p.end()
                if answer is None and not self._closed or answer is not None and answer.get("memory"):
                    self._note_stop(person)
        if answer is None:
            raise ResourceLimitExceeded(f"working out the size of this job took more than {self.seconds:g} seconds or {self.memory_bytes >> 20} MiB", remediation="Make the problem smaller.")
        if "plan" in answer:
            return answer["plan"]
        e = answer["error"]
        kind = getattr(errors, e["type"], None)
        if not (isinstance(kind, type) and issubclass(kind, SansqritError)):
            raise ValidationError(f"the function cannot work with these inputs ({e['type']})")
        raise kind(e["message"], code=e["code"], remediation=e["remediation"], details=e["details"])

    def close(self) -> None:
        with self._lock:
            self._closed = True
            left, self._idle, self._all = list(self._all), [], set()
        for p in left:
            p.end()


def _child() -> None:
    """Entry point of a planning process: one JSON line in, one out."""
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # nothing that a function prints may get between the answers
    read = sys.stdin.buffer

    def answer(value: Any) -> None:
        out.write(json.dumps(value).encode() + b"\n")
        out.flush()
    from .contract_a39 import decode_inputs
    from .contracts import ErrorInfo, to_jsonable
    from .isolation_a22 import cap_memory
    from .registry import REGISTRY
    order = json.loads(read.readline())
    for name in order["imports"]:
        module, _, function = name.partition(":")
        getattr(importlib.import_module(module), function)()
    REGISTRY.names()  # loads all functions before the limit is set
    cap_memory(order["memory"])
    answer({"ready": True})
    for line in read:
        try:
            order = json.loads(line)
            reply: Any = {"plan": to_jsonable(REGISTRY.plan(order["function"], decode_inputs(order["function"], order["inputs"]), **order["options"]).to_dict())}
        except MemoryError:
            reply = {"memory": True, "error": ResourceLimitExceeded("working out the size of this job needs too much memory", remediation="Make the problem smaller.").to_dict()}
        except Exception as exc:
            reply = {"error": to_jsonable(ErrorInfo.from_exception(exc).to_dict())}
        answer(reply)
        del reply


__all__ = ["Planner", "TooManyRequests"]
