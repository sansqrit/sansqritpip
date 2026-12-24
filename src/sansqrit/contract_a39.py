"""One description of the service, from which the REST interface, the OpenAPI document and the MCP tools are made.

    from sansqrit.contract_a39 import openapi, mcp_tools, decode_inputs, breaking_changes

    openapi()["paths"]["/v1/functions/optimization.knapsack/jobs"]["post"]
    mcp_tools()[0]["inputSchema"]                      # the same schema as in the OpenAPI document
    breaking_changes(older_document, openapi())        # what would stop a program written for the older one

The schemas come from the manifests of the registered functions, so a function cannot be offered with different inputs in two
places. Python-only forms have a JSON form: a table with several keys, ``{("mon", "early"): 2}``, is written as rows,
``[["mon", "early", 2]]``.

Inputs that name files are not offered: a caller over the network must not make the service open files of its computer.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Mapping

from .errors import ResourceLimitExceeded, ValidationError

CONTRACT_VERSION = "1.0"
MAX_INPUT_BYTES, MAX_NUMBERS, MAX_DEPTH = 1 << 20, 200_000, 8
#: read from files or spreadsheets when used in Python
FILE_INPUTS = frozenset({"data", "orders", "fleet", "ids", "mapping"})
_WORD = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$"
_NUMBERS = {"type": "array", "items": {"anyOf": [{"type": "number"}, {"type": "array"}]}}
_PLAIN = {
    "number or array": {"anyOf": [{"type": "number"}, _NUMBERS]}, "array or scalar": {"anyOf": [{"type": "number"}, _NUMBERS]},
    "float": {"type": "number"}, "int": {"type": "integer"}, "bool": {"type": "boolean"}, "str": {"type": "string", "pattern": _WORD},
    "bus id": {"anyOf": [{"type": "integer"}, {"type": "string", "pattern": _WORD}]},
    "caller data": {"anyOf": [{"type": "number"}, {"type": "boolean"}, {"type": "string", "pattern": _WORD}, {"type": "array"}, {"type": "object"}]},
    "list[float]": {"type": "array", "items": {"type": "number"}}, "list[int]": {"type": "array", "items": {"type": "integer"}},
    "list[str]": {"type": "array", "items": {"type": "string", "maxLength": 200}},
    "matrix": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
}
OPTIONS: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "description": "How to run it. Everything is optional.",
    "properties": {
        "mode": {"type": "string", "enum": ["auto", "classical", "simulator"], "description": "Hardware is not offered here."},
        "solver": {"type": "string", "pattern": _WORD}, "seed": {"type": "integer", "minimum": 0, "maximum": 2 ** 31 - 1},
        "time_limit": {"type": "number", "exclusiveMinimum": 0, "maximum": 3600, "description": "Seconds."},
        "compare_quantum": {"type": "boolean"}, "project": {"type": "string", "pattern": _WORD, "description": "Name under which the cost is recorded."},
        "region": {"type": "string", "pattern": _WORD, "description": "Region in which the data may be processed."},
        "max_price": {"type": "number", "minimum": 0, "description": "Refuse the job if the quote is higher."},
    },
}


def input_schema(kind: str) -> dict[str, Any]:
    """The JSON schema for one input type of a manifest."""
    kind = kind.strip()
    if kind.startswith("int | dict["):
        table = input_schema(kind[6:])
        return {"anyOf": [{"type": "integer"}, *table.get("anyOf", [table])]}
    if kind in _PLAIN:
        return json.loads(json.dumps(_PLAIN[kind]))
    if kind.startswith("dict["):
        rows = {"type": "array", "items": {"type": "array", "minItems": 2}, "description": "rows of key parts followed by the value"}
        if not kind.startswith("dict[("):
            return {"anyOf": [{"type": "object"}, rows, *([{"type": "array", "items": {"type": "number"}}] if "list[float]" in kind else [])]}
        return {"anyOf": [rows, {"type": "object"}]} if "| dict[" in kind else rows
    if kind in ("path | dict", "ProblemIR | dict", "dict"):
        return {"type": "object"}
    if " | " in kind and "[(" not in kind and "|(" not in kind and "[(" not in kind.split(" | ")[0]:
        choices: list[dict[str, Any]] = []
        for part in kind.split(" | "):
            s = input_schema(part)
            if s not in choices:
                choices.append(s)
        return choices[0] if len(choices) == 1 else {"anyOf": choices}
    if kind.startswith("list["):
        return {"anyOf": [{"type": "array"}, {"type": "object"}]} if "| dict[" in kind else {"type": "array"}
    if kind.startswith("matrix"):
        return dict(_PLAIN["matrix"])
    raise ValidationError(f"no JSON form is defined for the input type {kind!r}")


def _manifests(names=None) -> list[dict[str, Any]]:
    from .registry import REGISTRY
    # functions that a running service registers for itself are not part of the contract
    return [REGISTRY.describe(n) for n in sorted(names if names is not None else (n for n in REGISTRY.names() if not n.startswith(("service.", "compiler."))))]


def _offered(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [i for i in manifest["inputs"] if i["name"] not in FILE_INPUTS and i["type"] != "path | dict"]


def inputs_schema(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The schema of the ``inputs`` object of a function."""
    properties = {}
    for i in _offered(manifest):
        s = input_schema(i["type"])
        text = "; ".join(filter(None, [i["description"], f"unit: {i['unit']}" if i["unit"] else ""]))
        properties[i["name"]] = {**s, **({"description": text} if text else {})}
    return {"type": "object", "properties": properties, "required": [i["name"] for i in _offered(manifest) if i["required"]], "additionalProperties": False}


# ------------------------------------------------------------------ checking and decoding
_TYPES = {"number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool), "integer": lambda v: isinstance(v, int) and not isinstance(v, bool), "string": lambda v: isinstance(v, str),
          "boolean": lambda v: isinstance(v, bool), "array": lambda v: isinstance(v, list), "object": lambda v: isinstance(v, dict), "null": lambda v: v is None}


def check(value: Any, schema: Mapping[str, Any], where: str = "body") -> None:
    """Check a value against the part of JSON Schema that this module writes. Raises ``ValidationError`` naming the place."""
    def fail(text: str):
        raise ValidationError(f"{where}: {text}", code="SQ-207", details={"at": where})
    if "anyOf" in schema:
        problems = []
        for s in schema["anyOf"]:
            try:
                return check(value, s, where)
            except ValidationError as exc:
                problems.append(exc)
        # the most helpful complaint is the one that got furthest into the value
        raise max(problems, key=lambda e: len((e.details or {}).get("at", "")))
    kind = schema.get("type")
    if kind and not _TYPES[kind](value):
        fail(f"must be {'an' if kind[0] in 'aio' else 'a'} {kind}")
    if "enum" in schema and value not in schema["enum"]:
        fail(f"must be one of {schema['enum']}")
    if isinstance(value, str):
        if "pattern" in schema and not re.search(schema["pattern"].replace("$", r"\Z"), value):
            fail("has characters or a length that are not allowed here")
        if len(value) > schema.get("maxLength", math.inf):
            fail(f"is longer than {schema['maxLength']} characters")
    if _TYPES["number"](value):
        if isinstance(value, int) and value.bit_length() > 1023:  # larger than any float
            fail("is too large")
        if not math.isfinite(value):
            fail("must be a finite number")
        if value < schema.get("minimum", -math.inf) or value > schema.get("maximum", math.inf) or value <= schema.get("exclusiveMinimum", -math.inf):
            fail("is outside the allowed range")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            fail(f"needs at least {schema['minItems']} entries")
        if "items" in schema:
            for k, v in enumerate(value):
                check(v, schema["items"], f"{where}[{k}]")
    if isinstance(value, dict):
        known = schema.get("properties", {})
        for name in schema.get("required", ()):
            if name not in value:
                fail(f"needs {name!r}")
        for k, v in value.items():
            if k in known:
                check(v, known[k], f"{where}.{k}")
            elif schema.get("additionalProperties") is False:
                fail(f"does not take {k!r}; it takes {sorted(known)}")


def _size(value: Any, depth: int = 0) -> int:
    if depth > MAX_DEPTH:
        raise ResourceLimitExceeded(f"inputs are nested deeper than {MAX_DEPTH} levels")
    if isinstance(value, list):
        return sum(_size(v, depth + 1) for v in value)
    if isinstance(value, dict):
        return sum(_size(v, depth + 1) for v in value.values())
    return 1


def _tuples(value: Any) -> Any:
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value


def check_inputs(function: str, inputs: Any) -> dict[str, Any]:
    """Size and form of the JSON inputs of a function. Its work grows only with their length, whatever they contain."""
    from .registry import REGISTRY
    manifest = REGISTRY.describe(function)
    count = _size(inputs)
    if count > MAX_NUMBERS or len(json.dumps(inputs)) > MAX_INPUT_BYTES:
        raise ResourceLimitExceeded(f"inputs are limited to {MAX_NUMBERS} values and {MAX_INPUT_BYTES >> 20} MiB")
    check(inputs, inputs_schema(manifest), "inputs")
    return manifest


def decode_inputs(function: str, inputs: Any) -> dict[str, Any]:
    """Check the JSON inputs of a function and turn them into what the Python function takes.

    Keys of tables can be chosen so that a dict becomes very slow. A service calls this only where time is limited.
    """
    manifest = check_inputs(function, inputs)
    kinds, out = {i["name"]: i["type"] for i in manifest["inputs"]}, {}
    for name, v in inputs.items():
        kind = kinds[name]
        if kind.removeprefix("int | ").startswith("dict[") and isinstance(v, list) and v and isinstance(v[0], list):
            table = {}
            for k, row in enumerate(v):
                key = row[0] if len(row) == 2 else tuple(row[:-1])
                if any(isinstance(x, int) and x.bit_length() > 53 for x in row[:-1]):
                    raise ValidationError(f"inputs.{name}[{k}]: whole numbers in a key have at most 53 bits", code="SQ-207")
                try:
                    repeated = key in table
                except TypeError:
                    raise ValidationError(f"inputs.{name}[{k}]: the key must be made of texts and numbers", code="SQ-207") from None
                if repeated:
                    raise ValidationError(f"inputs.{name}[{k}]: the key {key!r} is given twice", code="SQ-207")
                table[key] = row[-1]
            v = table
        elif "list[(" in kind and isinstance(v, list):
            v = [_tuples(r) for r in v]
        out[name] = v
    return out


def encode_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """The JSON form of Python inputs: the opposite of ``decode_inputs``."""
    from .contracts import to_jsonable

    def rows(v):
        if isinstance(v, Mapping) and any(not isinstance(k, str) for k in v):
            return [[*(k if isinstance(k, tuple) else (k,)), to_jsonable(x)] for k, x in v.items()]
        return to_jsonable(v)
    return {k: rows(v) for k, v in inputs.items()}


# ------------------------------------------------------------------ documents
def request_schema(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": {"inputs": inputs_schema(manifest), "options": OPTIONS}, "required": ["inputs"], "additionalProperties": False}


_TEXT, _NUMBER, _ANY = {"type": "string"}, {"type": "number"}, {}
_NULLABLE = lambda s: {"anyOf": [s, {"type": "null"}]}  # noqa: E731
ERROR = {"type": "object", "properties": {"error": {"type": "object", "properties": {"code": _TEXT, "message": _TEXT, "remediation": _TEXT, "type": _TEXT, "details": {"type": "object"}}, "required": ["code", "message"]}, "request_id": _TEXT}, "required": ["error"]}
QUOTE = {"type": "object", "properties": {"price": _NUMBER, "currency": _TEXT, "basis": _TEXT, "tariff": _TEXT}, "required": ["price", "currency", "basis", "tariff"]}
JOB = {"type": "object", "properties": {"id": _TEXT, "function": _TEXT, "version": _TEXT, "state": {"type": "string", "enum": ["waiting", "running", "done", "failed", "cancelled"]}, "attempts": {"type": "integer"}, "created": _NUMBER, "project": _NULLABLE(_TEXT),
                                        "region": _TEXT, "quote": QUOTE, "charged": _NULLABLE(_NUMBER), "error": _NULLABLE({"type": "object"})},
       "required": ["id", "function", "version", "state", "attempts", "created", "region", "quote", "charged", "error"]}
PLAN = {"type": "object", "properties": {"function": _TEXT, "version": _TEXT, "mode": _TEXT, "solver": _TEXT, "resources": {"type": "object"}, "reasons": {"type": "array", "items": _TEXT}, "warnings": {"type": "array", "items": _TEXT}, "quote": QUOTE},
        "required": ["function", "version", "mode", "solver", "resources", "reasons", "warnings", "quote"]}
RESULT = {"type": "object", "properties": {"job": _TEXT, "function": _TEXT, "version": _TEXT, "status": _TEXT, "solution": _ANY, "objective": _NULLABLE(_NUMBER), "feasible": _NULLABLE({"type": "boolean"}), "passport": {"type": "object"}},
          "required": ["job", "function", "version", "status", "solution", "objective", "feasible", "passport"]}
_STATUS = {400: "The request does not fit the contract.", 401: "No valid token.", 403: "The token does not allow this.", 404: "Unknown address, function or job.", 409: "The job is not in a state for this.", 413: "The body is too large.",
           402: "The budget or the price limit does not allow this job.", 415: "The body is not JSON.", 422: "The function refuses these inputs.", 429: "Too many requests or jobs. Retry-After says when to come back.", 503: "The service is not ready."}


def _answer(name: str, *errors: int, code: int = 200, text: str = "Success") -> dict[str, Any]:
    ref = lambda n: {"content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{n}"}}}}  # noqa: E731
    return {str(code): {"description": text, **ref(name)}, **{str(e): {"description": _STATUS[e], **ref("Error")} for e in (401, 403, 429, *errors)}}


def openapi(names=None) -> dict[str, Any]:
    """The OpenAPI 3.1 document of the service."""
    from . import __version__
    schemas: dict[str, Any] = {"Error": ERROR, "Quote": QUOTE, "Job": JOB, "Plan": PLAN, "Result": RESULT, "Options": OPTIONS,
                               "Function": {"type": "object", "properties": {"name": _TEXT, "version": _TEXT, "title": _TEXT, "description": _TEXT, "maturity": _TEXT, "inputs": {"type": "object"}}, "required": ["name", "version", "title", "inputs"]},
                               "Health": {"type": "object", "properties": {"status": _TEXT, "contract": _TEXT, "version": _TEXT, "checks": {"type": "object"}}, "required": ["status", "contract", "version"]},
                               "Usage": {"type": "object", "properties": {"period": _TEXT, "currency": _TEXT, "budget": _NULLABLE(_NUMBER), "charged": _NUMBER, "reserved": _NUMBER, "rows": {"type": "array", "items": {"type": "object"}}}, "required": ["period", "currency", "budget", "charged", "reserved", "rows"]}}
    schemas["Functions"] = {"type": "object", "properties": {"functions": {"type": "array", "items": {"$ref": "#/components/schemas/Function"}}}, "required": ["functions"]}
    schemas["Jobs"] = {"type": "object", "properties": {"jobs": {"type": "array", "items": {"$ref": "#/components/schemas/Job"}}, "next": _NULLABLE(_TEXT)}, "required": ["jobs", "next"]}
    job = {"name": "job", "in": "path", "required": True, "schema": {"type": "string", "pattern": "^q_[0-9a-f]{16}$"}}
    key = {"name": "Idempotency-Key", "in": "header", "required": False, "schema": {"type": "string", "pattern": "^[!-~]{1,200}$"}, "description": "The same key with the same request gives the same job, however often it is sent."}
    paths: dict[str, Any] = {
        "/v1/health": {"get": {"operationId": "health", "summary": "Is the service ready?", "security": [], "responses": {k: v for k, v in _answer("Health", 503).items() if k in ("200", "503")}}},
        "/v1/functions": {"get": {"operationId": "listFunctions", "summary": "All functions with their inputs", "responses": _answer("Functions")}},
        "/v1/jobs": {"get": {"operationId": "listJobs", "summary": "Own jobs, newest first", "parameters": [{"name": "after", "in": "query", "required": False, "schema": job["schema"]}, {"name": "limit", "in": "query", "required": False, "schema": {"type": "integer", "minimum": 1, "maximum": 200}}], "responses": _answer("Jobs", 400)}},
        "/v1/jobs/{job}": {"parameters": [job], "get": {"operationId": "getJob", "summary": "State of a job", "responses": _answer("Job", 404)}, "delete": {"operationId": "cancelJob", "summary": "Cancel a job", "responses": _answer("Job", 404, 409, code=202, text="Accepted")}},
        "/v1/jobs/{job}/result": {"parameters": [job], "get": {"operationId": "getResult", "summary": "Result of a finished job", "responses": _answer("Result", 404, 409)}},
        "/v1/usage": {"get": {"operationId": "getUsage", "summary": "Cost of this month, by project and function", "responses": _answer("Usage")}},
    }
    for m in _manifests(names):
        name = m["name"]
        schemas[f"{name}.request"] = request_schema(m)
        body = {"required": True, "content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{name}.request"}}}}
        about = {"summary": m["title"], "tags": [m["domain"]], "requestBody": body}
        paths[f"/v1/functions/{name}/jobs"] = {"post": {"operationId": f"run.{name}", **about, "description": " ".join(filter(None, [m["description"], m["limitations"]])), "parameters": [key], "responses": _answer("Job", 400, 402, 413, 415, 422, code=202, text="The job was stored.")}}
        paths[f"/v1/functions/{name}/plan"] = {"post": {"operationId": f"plan.{name}", **about, "description": "Checks the inputs and gives solver, size and price without running anything.", "responses": _answer("Plan", 400, 413, 415, 422)}}
    return {"openapi": "3.1.0", "info": {"title": "Sansqrit functions", "version": CONTRACT_VERSION, "description": f"Made from the function manifests of Sansqrit {__version__}. Answers may gain fields within version 1; programs must ignore fields they do not know.", "license": {"name": "MIT", "identifier": "MIT"}},
            "servers": [{"url": "/"}], "security": [{"token": []}], "paths": paths, "components": {"securitySchemes": {"token": {"type": "http", "scheme": "bearer"}}, "schemas": schemas}}


def tool_name(function: str) -> str:
    """MCP clients differ in the letters they take; this form works in all of them."""
    return function.replace(".", "-")


def mcp_tools(names=None) -> list[dict[str, Any]]:
    """Every function as a tool, with the request and answer schemas of the REST interface, and three tools for long jobs."""
    done = {"type": "object", "properties": {"job": JOB, "result": _NULLABLE(RESULT)}, "required": ["job", "result"]}
    one = {"type": "object", "properties": {"job": {"type": "string", "pattern": "^q_[0-9a-f]{16}$"}}, "required": ["job"], "additionalProperties": False}
    out = [{"name": tool_name(m["name"]), "title": m["title"], "description": " ".join(filter(None, [m["description"], m["limitations"], "If it takes long, the answer has the job but no result; ask later with job_result."])), "inputSchema": request_schema(m), "outputSchema": done,
            "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False}} for m in _manifests(names)]
    look = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
    return out + [{"name": "job_result", "title": "State and result of a job", "description": "The result is null while the job is not finished.", "inputSchema": one, "outputSchema": done, "annotations": look},
                  {"name": "job_cancel", "title": "Cancel a job", "description": "Stops a waiting or running job of your own.", "inputSchema": one, "outputSchema": done, "annotations": {**look, "readOnlyHint": False, "destructiveHint": True}},
                  {"name": "usage", "title": "Cost of this month", "description": "Budget and cost by project and function.", "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}, "annotations": look}]


def fingerprint(document: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ compatibility
def _narrower(old: Mapping[str, Any], new: Mapping[str, Any], where: str, out: list[str]) -> None:
    """Values allowed by the old request schema that the new one refuses."""
    if "anyOf" in old or "anyOf" in new:
        for s in old.get("anyOf", [old]):
            if s not in new.get("anyOf", [new]):
                trials = []
                for t in new.get("anyOf", [new]):
                    found: list[str] = []
                    _narrower(s, t, where, found)
                    trials.append(found)
                if all(trials):
                    out.append(min(trials, key=len)[0])
        return
    if new.get("type") and old.get("type") != new["type"] and not (old.get("type") == "integer" and new["type"] == "number"):
        out.append(f"{where}: takes {new['type']} instead of {old.get('type', 'anything')}")
        return
    if "enum" in new and not set(map(str, old.get("enum", ["another value"]))) <= set(map(str, new["enum"])):
        out.append(f"{where}: fewer values are allowed")
    if "pattern" in new and new["pattern"] != old.get("pattern"):
        out.append(f"{where}: another pattern")
    for word, sign in (("minimum", 1), ("exclusiveMinimum", 1), ("minItems", 1), ("maximum", -1), ("maxLength", -1)):
        if word in new and (word not in old or sign * new[word] > sign * old[word]):
            out.append(f"{where}: {word} is stricter")
    for name in new.get("required", ()):
        if name not in old.get("required", ()):
            out.append(f"{where}: {name} is now required")
    for name, s in old.get("properties", {}).items():
        if name in new.get("properties", {}):
            _narrower(s, new["properties"][name], f"{where}.{name}", out)
        elif new.get("additionalProperties") is False:
            out.append(f"{where}: {name} is not taken any more")
    if "items" in new:
        _narrower(old.get("items", {}), new["items"], where + "[]", out)


def _wider(old: Mapping[str, Any], new: Mapping[str, Any], where: str, out: list[str]) -> None:
    """What a program reading the old answer schema can no longer rely on. New fields are allowed."""
    if "anyOf" in old or "anyOf" in new:
        for s in new.get("anyOf", [new]):
            if s not in old.get("anyOf", [old]):
                trials = []
                for t in old.get("anyOf", [old]):
                    found: list[str] = []
                    _wider(t, s, where, found)
                    trials.append(found)
                if all(trials):
                    out.append(min(trials, key=len)[0])
        return
    if old.get("type") and new.get("type") != old["type"] and not (old["type"] == "number" and new.get("type") == "integer"):
        out.append(f"{where}: gives {new.get('type', 'anything')} instead of {old['type']}")
        return
    if "enum" in old and not set(new.get("enum", ["another value"])) <= set(old["enum"]):
        out.append(f"{where}: new values")
    for name in old.get("required", ()):
        if name not in new.get("required", ()):
            out.append(f"{where}: {name} may be missing")
    for name, s in old.get("properties", {}).items():
        if name in new.get("properties", {}):
            _wider(s, new["properties"][name], f"{where}.{name}", out)
    if "items" in old:
        _wider(old["items"], new.get("items", {}), where + "[]", out)


def _open(document: Mapping[str, Any], schema: Any) -> Any:
    """The schema with its references replaced."""
    if isinstance(schema, Mapping):
        if "$ref" in schema:
            return _open(document, document["components"]["schemas"][schema["$ref"].rsplit("/", 1)[1]])
        return {k: _open(document, v) for k, v in schema.items()}
    return [_open(document, v) for v in schema] if isinstance(schema, list) else schema


def breaking_changes(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[str]:
    """Everything in ``new`` that can stop a correct program written for ``old``. An empty list means compatible."""
    out: list[str] = []
    for path, methods in old["paths"].items():
        for method, a in methods.items():
            if method == "parameters":
                continue
            where = f"{method.upper()} {path}"
            b = new["paths"].get(path, {}).get(method)
            if b is None:
                out.append(f"{where}: is gone")
                continue
            if "requestBody" in b:
                of = lambda d, x: _open(d, x["requestBody"]["content"]["application/json"]["schema"]) if "requestBody" in x else {"type": "object"}  # noqa: E731
                _narrower(of(old, a), of(new, b), f"{where} request", out)
            given = lambda d, x, p: {(q["in"], q["name"]): q for q in _open(d, [*x.get("parameters", []), *d["paths"][p].get("parameters", [])])}  # noqa: E731
            before, after = given(old, a, path), given(new, b, path)
            for k, q in after.items():
                if k not in before:
                    if q.get("required"):
                        out.append(f"{where}: needs the new parameter {k[1]}")
                else:
                    if q.get("required") and not before[k].get("required"):
                        out.append(f"{where}: {k[1]} is now required")
                    _narrower(before[k]["schema"], q["schema"], f"{where} {k[1]}", out)
            out += [f"{where}: {k[1]} is not taken any more" for k in before if k not in after]
            if a.get("security", old.get("security")) == [] and b.get("security", new.get("security")) != []:
                out.append(f"{where}: now needs a token")
            for code, r in a["responses"].items():
                if code[0] != "2":
                    continue
                if code not in b["responses"]:
                    out.append(f"{where}: no longer answers {code}")
                else:
                    of = lambda d, x: _open(d, x["content"]["application/json"]["schema"])  # noqa: E731
                    _wider(of(old, r), of(new, b["responses"][code]), f"{where} answer", out)
    return out


__all__ = ["CONTRACT_VERSION", "OPTIONS", "input_schema", "inputs_schema", "request_schema", "check", "decode_inputs", "encode_inputs", "openapi", "mcp_tools", "tool_name", "fingerprint", "breaking_changes"]
