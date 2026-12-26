"""Recipes: several registered functions run as one, with every version pinned; and catalogues of recipes from elsewhere.

    r = Recipe("plan-and-pack", "1.0", [
        Step("budget", "optimization.linear_program", {"c": [-1], "A_ub": [[2]], "b_ub": {"$input": "money"}}),
        Step("pack", "optimization.knapsack", {"values": {"$input": "values"}, "weights": {"$input": "weights"}, "capacity": {"$step": "budget", "path": "solution.x.0"}}),
    ]).pin()
    result = r.run(money=[12], values=[3, 4], weights=[2, 5])

A recipe is data: it names functions that are already installed and says where their inputs come from. Loading one never runs or
imports anything, and a pinned recipe refuses to run if a function's version or description differs from the pinned one.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from .contracts import Result, stable_hash, to_jsonable
from .errors import ResourceLimitExceeded, SecurityError, ValidationError
from .registry import REGISTRY

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9._-]{0,79}")
_OPTIONS = {"mode", "solver", "seed", "time_limit", "max_cost", "max_memory_bytes", "compare_quantum", "allow_fallback"}
_REDUCE = {"sum": sum, "min": min, "max": max, "count": len}
MAX_BYTES = 1 << 20


@dataclass(frozen=True)
class Step:
    """One function call. An input ``{"$input": name}`` is an argument of the recipe; ``{"$step": id, "path": "solution.x.0"}`` is a
    part of an earlier result, optionally reduced with ``"take": "sum" | "min" | "max" | "count"`` or multiplied with ``"times": number``."""

    id: str
    function: str
    inputs: Mapping[str, Any] = field(default_factory=dict)
    options: Mapping[str, Any] = field(default_factory=dict)
    manifest: str = ""  # digest of the function's description, set by pin()


def _references(value) -> list[dict]:
    if isinstance(value, Mapping):
        if "$input" in value or "$step" in value:
            allowed = {"$input"} if "$input" in value else {"$step", "path", "take", "times"}
            times = value.get("times", 1)
            if set(value) - allowed or not all(isinstance(value[k], str) for k in set(value) - {"times"}) or value.get("take", "sum") not in _REDUCE \
                    or isinstance(times, bool) or not isinstance(times, (int, float)) or not math.isfinite(times):
                raise ValidationError(f"malformed reference {dict(value)}")
            return [dict(value)]
        return [r for v in value.values() for r in _references(v)]
    if isinstance(value, (list, tuple)):
        return [r for v in value for r in _references(v)]
    return []


def _digest(name: str) -> tuple[str, str]:
    """name@version and a digest of what the function takes, gives and is."""
    m = REGISTRY._resolve(name).manifest
    if not m.available:
        REGISTRY.get(name)  # raises the usual error
    d = {k: v for k, v in m.to_dict().items() if k in ("name", "version", "inputs", "outputs", "modes", "solvers", "schema_version")}
    return f"{m.name}@{m.version}", stable_hash(d)


@dataclass(frozen=True)
class RecipeResult:
    recipe: str
    results: Mapping[str, Result]
    output: Any
    provenance: Mapping[str, Any]

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.results.values())

    def __getitem__(self, step: str) -> Result:
        return self.results[step]


class Recipe:
    def __init__(self, name: str, version: str, steps: Sequence[Step], *, output: Mapping[str, Any] | None = None, title: str = ""):
        self.name, self.version, self.steps, self.title = name, version, tuple(steps), title
        if not isinstance(name, str) or not _NAME.fullmatch(name) or not isinstance(version, str) or not re.fullmatch(r"\d+(\.\d+){0,3}", version) or not isinstance(title, str):
            raise ValidationError("a recipe needs a name and a version such as 1.0")
        if not 1 <= len(self.steps) <= 100:
            raise ValidationError("a recipe has 1 to 100 steps")
        self.output = {"$step": self.steps[-1].id, "path": "solution"} if output is None else dict(output)
        seen: set[str] = set()
        arguments: set[str] = set()
        for s in self.steps:
            if not isinstance(s.id, str) or not _NAME.fullmatch(s.id) or s.id in seen:
                raise ValidationError(f"step id {s.id!r} is missing, malformed or used twice")
            if not isinstance(s.function, str) or not isinstance(s.inputs, Mapping) or not isinstance(s.options, Mapping) or set(s.options) - _OPTIONS:
                raise ValidationError(f"step {s.id}: unknown option(s) {sorted(set(s.options) - _OPTIONS)}" if isinstance(s.options, Mapping) else f"step {s.id} is malformed")
            self._check(s.id, s.inputs, seen, arguments)
            seen.add(s.id)
        self._check("output", self.output, seen, arguments)
        self.arguments = tuple(sorted(arguments))

    @staticmethod
    def _check(where, value, seen, arguments):
        for r in _references(value):
            if "$input" in r:
                arguments.add(r["$input"])
            elif r["$step"] not in seen:
                raise ValidationError(f"{where} refers to {r['$step']!r}, which is not an earlier step")

    # -------------------------------------------------------------- pinning
    def pin(self) -> "Recipe":
        """The same recipe with the exact version and description digest of every function installed now."""
        steps = []
        for s in self.steps:
            function, digest = _digest(s.function)
            steps.append(replace(s, function=function, manifest=digest))
        return Recipe(self.name, self.version, steps, output=self.output, title=self.title)

    def resolve(self) -> dict[str, str]:
        """Check every pin against the installed functions; returns step -> function@version."""
        found = {}
        for s in self.steps:
            if "@" not in s.function or not s.manifest:
                raise ValidationError(f"step {s.id} is not pinned; call pin() first")
            function, digest = _digest(s.function)
            if function != s.function or not hmac.compare_digest(digest, s.manifest):
                raise ValidationError(f"step {s.id}: the installed {function} is described differently from the pinned one")
            found[s.id] = function
        return found

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable({"name": self.name, "version": self.version, "title": self.title, "output": self.output,
                            "steps": [{"id": s.id, "function": s.function, "inputs": dict(s.inputs), "options": dict(s.options), "manifest": s.manifest} for s in self.steps]})

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Recipe":
        if not isinstance(d, Mapping) or set(d) != {"name", "version", "title", "output", "steps"} or not isinstance(d["steps"], list) or not isinstance(d["output"], Mapping):
            raise ValidationError("a stored recipe has name, version, title, output and steps, and nothing else")
        keys = {"id", "function", "inputs", "options", "manifest"}
        if any(not isinstance(s, Mapping) or set(s) != keys or not isinstance(s["manifest"], str) for s in d["steps"]):
            raise ValidationError(f"a stored step has {', '.join(sorted(keys))}, and nothing else")
        return cls(d["name"], d["version"], [Step(**s) for s in d["steps"]], output=d["output"], title=d["title"])

    # -------------------------------------------------------------- running
    def run(self, **arguments: Any) -> RecipeResult:
        """Run all steps in order. A step that does not succeed ends the run with an error that names it."""
        functions = self.resolve()
        if set(arguments) != set(self.arguments):
            raise ValidationError(f"{self.name} takes {list(self.arguments)}; missing {sorted(set(self.arguments) - set(arguments))}, unknown {sorted(set(arguments) - set(self.arguments))}")
        results: dict[str, Result] = {}
        trail, start = [], time.perf_counter()
        for s in self.steps:
            inputs = _fill(s.inputs, arguments, results)
            try:
                r = REGISTRY.run(s.function, inputs, **s.options)
            except Exception as exc:
                _note(exc, f"in step {s.id} ({s.function}) of recipe {self.name} {self.version}")
                raise
            if not r.ok:
                raise ValidationError(f"step {s.id} ({s.function}) ended with status {r.status}; later steps were not run", details={"step": s.id, "status": r.status})
            results[s.id] = r
            trail.append({"step": s.id, "function": functions[s.id], "input_hash": r.passport.input_hash if r.passport else stable_hash(inputs), "solution_hash": stable_hash(r.solution), "status": r.status,
                          "options": dict(s.options), "from_steps": sorted({x["$step"] for x in _references(s.inputs) if "$step" in x})})
        return RecipeResult(f"{self.name}@{self.version}", results, _fill(self.output, arguments, results), {"recipe_digest": self.digest, "steps": trail, "seconds": time.perf_counter() - start})


def _fill(value, arguments, results):
    if isinstance(value, Mapping):
        if "$input" in value:
            return arguments[value["$input"]]
        if "$step" in value:
            here = results[value["$step"]].to_dict()
            for part in filter(None, value.get("path", "solution").split(".")):
                try:
                    here = here[int(part)] if isinstance(here, list) else here[part]
                except (KeyError, IndexError, ValueError, TypeError):
                    options = sorted(here) if isinstance(here, dict) else f"0 to {len(here) - 1}" if isinstance(here, list) else type(here).__name__
                    raise ValidationError(f"the result of step {value['$step']} has no {value.get('path')!r}: {part!r} is not one of {options}") from None
            try:
                here = _REDUCE[value["take"]](here.values() if isinstance(here, dict) and value["take"] != "count" else here) if "take" in value else here
                return here * value["times"] if "times" in value else here
            except (TypeError, ValueError):
                raise ValidationError(f"{value} cannot be computed from {type(here).__name__}") from None
        return {k: _fill(v, arguments, results) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_fill(v, arguments, results) for v in value]
    return value


def compose(first: str, second: str, *, connect: Mapping[str, str], optional: Sequence[str] = (), name: str = "composed") -> Recipe:
    """Two functions as one: ``connect`` maps an input of the second to a path in the result of the first.

    The other required inputs of both functions become arguments, and optional ones if listed, as in ``optional=["first.names"]``.
    A name that both have gets the prefix ``first_`` or ``second_``.
    """
    specs, wanted = [], set(optional)
    for f, place in ((first, "first"), (second, "second")):
        m = REGISTRY._resolve(f).manifest
        if not m.inputs:
            raise ValidationError(f"{f} does not declare its inputs; write a Recipe instead")
        specs.append([p.name for p in m.inputs if (p.required or f"{place}.{p.name}" in wanted) and not (place == "second" and p.name in connect)])
        wanted -= {f"{place}.{p.name}" for p in m.inputs}
    if wanted:
        raise ValidationError(f"no such input: {sorted(wanted)}")
    known = {p.name for p in REGISTRY._resolve(second).manifest.inputs}
    if not connect or set(connect) - known:
        raise ValidationError(f"{second} has no input {sorted(set(connect) - known)}" if connect else "connect at least one input")
    label = lambda k, n: f"{('first', 'second')[k]}_{n}" if n in specs[0] and n in specs[1] else n
    a, b = ({n: {"$input": label(k, n)} for n in specs[k]} for k in (0, 1))
    return Recipe(name, "1", [Step("first", first, a), Step("second", second, {**b, **{n: {"$step": "first", "path": p} for n, p in connect.items()}})]).pin()


# ------------------------------------------------------------------ catalogues
def sign_catalogue(recipes: Sequence[Recipe], *, key: bytes, publisher: str, sequence: int, expires: str) -> bytes:
    """A signed file of pinned recipes. ``sequence`` grows with every issue; ``expires`` is a date such as 2027-06-30."""
    _key(key)
    if type(sequence) is not int or sequence < 1 or not isinstance(publisher, str) or not publisher.strip():
        raise ValidationError("a catalogue needs a publisher and a positive sequence number")
    _date(expires)
    names = [f"{r.name}@{r.version}" for r in recipes]
    if not recipes or len(set(names)) != len(names):
        raise ValidationError("a catalogue needs recipes with different names or versions")
    for r in recipes:
        r.resolve()
    body = {"format": "sansqrit-catalogue-1", "publisher": publisher, "sequence": sequence, "expires": expires, "recipes": [r.to_dict() for r in recipes]}
    return json.dumps({"body": body, "signature": _signature(key, body)}, indent=1, sort_keys=True, allow_nan=False).encode()


def _key(key) -> None:
    if not isinstance(key, (bytes, bytearray)) or len(key) < 32:
        raise ValidationError("the key must have at least 32 bytes")


def _signature(key: bytes, body) -> str:
    return hmac.new(key, b"sansqrit catalogue\n" + json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(), hashlib.sha256).hexdigest()


def _date(text) -> datetime:
    try:
        return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        raise ValidationError("the expiry must be a date such as 2027-06-30") from None


def _once(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise SecurityError("the catalogue repeats a key")
    return d


@dataclass(frozen=True)
class Catalogue:
    publisher: str
    sequence: int
    expires: str
    digest: str
    recipes: Mapping[str, Recipe]


def open_catalogue(data: bytes, *, key: bytes | None = None, digest: str | None = None, publisher: str | None = None, newer_than: int = 0, now: datetime | None = None) -> Catalogue:
    """Check a catalogue and return its recipes; nothing in it is executed or imported.

    Trust comes from the shared ``key``, or from the SHA-256 ``digest`` of the file obtained over another way. ``newer_than`` is the
    last sequence number seen; an older issue is refused. Every recipe must fit the functions installed here.
    """
    if key is None and digest is None:
        raise SecurityError("a catalogue is only opened with its key or its known digest")
    if not isinstance(data, bytes) or len(data) > MAX_BYTES:
        raise ResourceLimitExceeded(f"a catalogue may have at most {MAX_BYTES} bytes")
    actual = hashlib.sha256(data).hexdigest()
    if digest is not None and not hmac.compare_digest(actual, str(digest).lower()):
        raise SecurityError("the catalogue's digest is not the expected one")
    try:
        d = json.loads(data.decode("utf-8"), object_pairs_hook=_once, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError, RecursionError):
        raise SecurityError("the catalogue is not valid JSON") from None
    if not isinstance(d, dict) or set(d) != {"body", "signature"} or not isinstance(d["body"], dict) or not isinstance(d["signature"], str):
        raise SecurityError("the catalogue has an unknown layout")
    body = d["body"]
    if key is not None:
        _key(key)
        if not hmac.compare_digest(_signature(key, body).encode(), d["signature"].encode("utf-8", "replace")):
            raise SecurityError("the catalogue's signature is wrong: it was changed, or signed with another key")
    if set(body) != {"format", "publisher", "sequence", "expires", "recipes"} or body["format"] != "sansqrit-catalogue-1" or type(body["sequence"]) is not int or not isinstance(body["recipes"], list):
        raise SecurityError("the catalogue has an unknown layout")
    if publisher is not None and body["publisher"] != publisher:
        raise SecurityError(f"the catalogue is from {body['publisher']!r}")
    if body["sequence"] <= newer_than:
        raise SecurityError(f"issue {body['sequence']} is not newer than issue {newer_than}")
    if _date(body["expires"]) < (now or datetime.now(timezone.utc)):
        raise SecurityError(f"the catalogue expired on {body['expires']}")
    recipes = {}
    for r in map(Recipe.from_dict, body["recipes"]):
        r.resolve()
        recipes[f"{r.name}@{r.version}"] = r
    return Catalogue(body["publisher"], body["sequence"], body["expires"], actual, recipes)


def _note(exc: BaseException, text: str) -> None:
    """``add_note`` exists since Python 3.11; before, the note is kept in the same place but not printed."""
    if hasattr(exc, "add_note"):
        exc.add_note(text)
    else:
        exc.__notes__ = [*getattr(exc, "__notes__", ()), text]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def fetch_catalogue(url: str, *, timeout: float = 10.0, **trust: Any) -> Catalogue:
    """Download a catalogue over HTTPS and open it. Plain HTTP is accepted from this computer only; redirects are refused."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in {"127.0.0.1", "localhost", "::1"}) or parts.username or parts.password:
        raise SecurityError("catalogues are fetched over HTTPS, without a user name or password in the address")
    if trust.get("key") is None and trust.get("digest") is None:
        raise SecurityError("a catalogue is only opened with its key or its known digest")
    try:
        with urllib.request.build_opener(_NoRedirect).open(urllib.request.Request(url, headers={"User-Agent": "sansqrit"}), timeout=timeout) as r:
            data = r.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise ValidationError(f"the server answered {exc.code}") from None
    except (urllib.error.URLError, OSError) as exc:
        raise ValidationError(f"the catalogue could not be downloaded: {getattr(exc, 'reason', exc)}") from None
    return open_catalogue(data, **trust)


__all__ = ["Step", "Recipe", "RecipeResult", "compose", "Catalogue", "sign_catalogue", "open_catalogue", "fetch_catalogue"]
