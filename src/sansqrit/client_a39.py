"""Python client for the service: the same calls as ``sansqrit.run``, over the network and with safe repetition.

    client = Client("https://planning.internal:8443", token, ca="company-ca.pem")
    client.run("optimization.knapsack", values=[6, 5], weights=[3, 2], capacity=4)["solution"]

    job = client.submit("optimization.knapsack", {"values": [6, 5], "weights": [3, 2], "capacity": 4}, key="order-17")
    client.wait(job["id"])

Every submission carries a key, so a call that was cut off can be repeated without a second job or a second charge. Calls are
repeated after lost connections and after the answers 429, 502, 503 and 504, with growing pauses that respect Retry-After.
Errors arrive as the same exceptions as in Python.
"""
from __future__ import annotations

import http.client
import json
import random
import secrets
import ssl
import time
from typing import Any, Callable, Mapping
from urllib.parse import quote, urlencode, urlsplit

from . import errors
from .contract_a39 import CONTRACT_VERSION, encode_inputs
from .errors import JobTimeoutError, SansqritError, SecurityError, ValidationError

_REPEAT = {429, 502, 503, 504}


class ServiceError(SansqritError):
    """An answer of the service that has no closer Python exception."""

    code = "SQ-603"
    default_remediation = "Give the request id to the operator of the service."


class Client:
    """One service and one token. Not for sharing between threads."""

    def __init__(self, url: str, token: str, *, ca: str | None = None, certificate: tuple[str, str] | None = None, timeout: float = 30.0, attempts: int = 5, sleep: Callable[[float], None] = time.sleep):
        u = urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname or u.path.strip("/") or u.query or u.username:
            raise ValidationError("the address looks like https://name:port")
        if u.scheme == "http" and u.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise SecurityError("a token is only sent over https, or to this computer", code="SQ-705")
        if not isinstance(token, str) or not token.isascii() or not token.isprintable() or not token:
            raise ValidationError("the token is not usable")
        if type(attempts) is not int or not 1 <= attempts <= 20:
            raise ValidationError("give 1 to 20 attempts")
        self._u, self._token, self.timeout, self.attempts, self._sleep = u, token, timeout, attempts, sleep
        self._context = None
        if u.scheme == "https":
            self._context = ssl.create_default_context(cafile=ca)
            if certificate:
                self._context.load_cert_chain(*certificate)
        self._random = random.Random(secrets.randbits(64))
        self.contract: str | None = None  # version named by the service in its last answer

    def __repr__(self) -> str:
        return f"Client({self._u.scheme}://{self._u.netloc})"

    def _once(self, method: str, path: str, body: bytes | None, headers: Mapping[str, str]):
        make = http.client.HTTPSConnection if self._context else http.client.HTTPConnection
        c = make(self._u.hostname, self._u.port, timeout=self.timeout, **({"context": self._context} if self._context else {}))
        try:
            c.request(method, path, body, dict(headers))
            r = c.getresponse()
            return r.status, r.headers, r.read()
        finally:
            c.close()

    def call(self, method: str, path: str, body: Any = None, *, headers: Mapping[str, str] | None = None, repeat: bool = True) -> Any:
        """One call of the REST interface with repetition. ``repeat`` must be False for a call that is not safe to send twice."""
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        head = {"Authorization": f"Bearer {self._token}", "Accept": "application/json", "User-Agent": "sansqrit", **({"Content-Type": "application/json"} if data is not None else {}), **(headers or {})}
        for n in range(1, self.attempts + 1):
            wait = min(30.0, 0.25 * 2 ** (n - 1)) * (0.5 + self._random.random() / 2)
            try:
                status, given, raw = self._once(method, path, data, head)
            except ssl.SSLCertVerificationError as exc:
                raise SecurityError(f"the certificate of the service is not trusted: {exc.verify_message}", code="SQ-705") from None
            except (OSError, http.client.HTTPException) as exc:
                if not repeat or n == self.attempts:
                    raise ServiceError(f"no answer after {n} attempts ({type(exc).__name__})", remediation="Check the address and the network, then repeat the call with the same key.") from None
                self._sleep(wait)
                continue
            self.contract = given.get("Sansqrit-Contract")
            if self.contract and self.contract.split(".")[0] != CONTRACT_VERSION.split(".")[0]:
                raise ServiceError(f"the service speaks contract {self.contract}, this client {CONTRACT_VERSION}", remediation="Install the version of sansqrit that belongs to the service.")
            if status in _REPEAT and repeat and n < self.attempts:
                after = given.get("Retry-After", "")
                self._sleep(max(wait, min(120.0, float(after))) if after.isdecimal() else wait)
                continue
            try:
                answer = json.loads(raw) if raw else None
            except ValueError:
                answer = None
            if status < 300:
                return answer
            raise self._error(status, answer)

    @staticmethod
    def _error(status: int, answer: Any) -> SansqritError:
        e = answer.get("error") if isinstance(answer, dict) and isinstance(answer.get("error"), dict) else {}
        kind = getattr(errors, str(e.get("type")), None)
        kind = kind if isinstance(kind, type) and issubclass(kind, SansqritError) else SecurityError if status in (401, 403) else ValidationError if status == 400 else ServiceError
        details = {**(e.get("details") or {}), "status": status, "request_id": answer.get("request_id") if isinstance(answer, dict) else None}
        return kind(str(e.get("message") or f"the service answered {status}"), code=e.get("code"), remediation=e.get("remediation"), details=details)

    # -------------------------------------------------------------- calls
    def functions(self) -> list[dict[str, Any]]:
        return self.call("GET", "/v1/functions")["functions"]

    def plan(self, function: str, inputs: Mapping[str, Any], **options: Any) -> dict[str, Any]:
        return self.call("POST", f"/v1/functions/{quote(function, safe='.')}/plan", {"inputs": encode_inputs(inputs), "options": options})

    def submit(self, function: str, inputs: Mapping[str, Any], *, key: str | None = None, trace: str | None = None, **options: Any) -> dict[str, Any]:
        """Store a job. Without a ``key`` a new one is made for this call, which protects its repetitions but not a second call."""
        return self.call("POST", f"/v1/functions/{quote(function, safe='.')}/jobs", {"inputs": encode_inputs(inputs), "options": options}, headers={"Idempotency-Key": key or secrets.token_hex(16), **({"traceparent": trace} if trace else {})})

    def job(self, id: str) -> dict[str, Any]:
        return self.call("GET", f"/v1/jobs/{quote(id, safe='')}")

    def jobs(self) -> list[dict[str, Any]]:
        """All own jobs, newest first."""
        out, after = [], None
        while True:
            page = self.call("GET", "/v1/jobs?" + urlencode({"limit": 200, **({"after": after} if after else {})}))
            out += page["jobs"]
            after = page["next"]
            if after is None:
                return out

    def cancel(self, id: str) -> dict[str, Any]:
        return self.call("DELETE", f"/v1/jobs/{quote(id, safe='')}", repeat=False)

    def usage(self) -> dict[str, Any]:
        return self.call("GET", "/v1/usage")

    def health(self) -> dict[str, Any]:
        return self.call("GET", "/v1/health")

    def wait(self, id: str, seconds: float = 600.0) -> dict[str, Any]:
        """The result, once the job is done. A failed job raises the error it ended with."""
        end, pause = time.monotonic() + seconds, 0.05
        while True:
            j = self.job(id)
            if j["state"] == "done":
                return self.call("GET", f"/v1/jobs/{quote(id, safe='')}/result")
            if j["state"] in ("failed", "cancelled"):
                raise self._error(422, {"error": j["error"] or {"message": f"the job was {j['state']}"}})
            if time.monotonic() >= end:
                raise JobTimeoutError(f"job {id} is still {j['state']}", remediation="The job goes on; call wait again.")
            self._sleep(pause)
            pause = min(2.0, pause * 1.5)

    def run(self, function: str, *, seconds: float = 600.0, options: Mapping[str, Any] | None = None, **inputs: Any) -> dict[str, Any]:
        return self.wait(self.submit(function, inputs, **(options or {}))["id"], seconds)


__all__ = ["Client", "ServiceError"]
