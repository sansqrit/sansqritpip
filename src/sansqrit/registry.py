"""Function registry: ``sq.search``, ``sq.describe``, ``sq.plan``, ``sq.get``, ``sq.run`` (FP-13; register API-001..API-004,
API-007, API-017, API-018, API-033, API-034; gap G-16).

One planner and one execution path for every function: validate -> plan -> preflight
(cost cap, memory budget) -> execute -> verify -> passport. Functions listed in the
roadmap but not implemented are registered with maturity ``not_available``; they are
searchable and describable, and running them raises :class:`FeatureNotAvailableError`.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from .contracts import to_jsonable
from .contracts import (CostQuote, EvidencePassport, ExecutionMode, ExecutionRequest, FunctionManifest, Maturity, Plan,
                        Result, environment_versions)
from .errors import ExecutionModeError, FeatureNotAvailableError, UnknownFunctionError, ValidationError


class DecisionFunction:
    """Base class for registered functions. Subclasses set ``manifest`` and implement ``plan`` and ``execute``."""

    manifest: FunctionManifest
    #: input names accepted besides the manifest's declared inputs (for example spreadsheet sheet names)
    extra_inputs: tuple[str, ...] = ()

    def validate(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return inputs

    def check_input_names(self, inputs: Mapping[str, Any]) -> None:
        """Refuse unknown input names instead of silently ignoring them (a typo must never change the answer)."""
        declared = {p.name for p in self.manifest.inputs}
        if not declared:
            return
        allowed = declared | set(self.extra_inputs) | {"data"}
        unknown = sorted(k for k in inputs if k not in allowed)
        if unknown:
            import difflib
            hints = {u: difflib.get_close_matches(u, sorted(allowed), n=1) for u in unknown}
            hint = "; ".join(f"{u!r}: did you mean {h[0]!r}?" for u, h in hints.items() if h)
            raise ValidationError(f"{self.manifest.name} does not take input(s) {unknown}",
                                  code="SQ-202", remediation=hint or f"Accepted inputs: {sorted(allowed)}",
                                  details={"unknown": unknown, "accepted": sorted(allowed)})

    def takes_time_limit(self, options: Mapping[str, Any]) -> bool:
        """Whether ``time_limit`` can be given together with these options. A service stops the others from outside."""
        return True

    def plan(self, inputs: dict[str, Any], request: ExecutionRequest) -> Plan:  # pragma: no cover - abstract
        raise NotImplementedError

    def execute(self, inputs: dict[str, Any], request: ExecutionRequest, plan: Plan) -> Result:  # pragma: no cover
        raise NotImplementedError


class UnavailableFunction(DecisionFunction):
    """Catalogued but not implemented: describable, never runnable."""

    def __init__(self, manifest: FunctionManifest, reason: str) -> None:
        self.manifest = manifest
        self.reason = reason

    def _raise(self) -> None:
        raise FeatureNotAvailableError(
            f"{self.manifest.name} is in the Sansqrit roadmap but not available in this release: {self.reason}",
            details={"function": self.manifest.name, "register_ids": list(self.manifest.register_ids)})

    def plan(self, inputs, request):  # type: ignore[override]
        self._raise()

    def execute(self, inputs, request, plan):  # type: ignore[override]
        self._raise()


@dataclass
class _Entry:
    fn: DecisionFunction
    aliases: tuple[str, ...] = ()


_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def _overlap(query: set[str], text: set[str]) -> int:
    """Count query words found in text, allowing simple stem matches (schedule ~ scheduling, route ~ routing)."""
    n = 0
    for q in query:
        if q in text or (len(q) >= 4 and any(t.startswith(q[:max(4, len(q) - 3)]) for t in text if len(t) >= 4)):
            n += 1
    return n


class FunctionRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, dict[str, _Entry]] = {}  # name -> version -> entry
        self._aliases: dict[str, str] = {}
        self._loaded = False
        self._deprecated: dict[tuple[str, str], str] = {}

    def deprecate(self, name: str, message: str) -> None:
        """Mark one version, given as ``name@version``. It keeps working and gives the same results, with a DeprecationWarning."""
        if "@" not in name or not message.strip():
            raise ValidationError("give name@version and a message that says what to use instead")
        m = self._resolve(name).manifest
        self._deprecated[m.name, m.version] = message

    # ---------------------------------------------------------- register
    def register(self, fn: DecisionFunction, *, aliases: Iterable[str] = (), replace: bool = False) -> DecisionFunction:
        m = fn.manifest
        versions = self._entries.setdefault(m.name, {})
        if m.version in versions and not replace:
            existing = versions[m.version].fn
            if existing.manifest.available and not m.available:
                return existing  # never let a catalog placeholder shadow an implementation
            if not replace and existing.manifest.available:
                raise ValidationError(f"{m.name} v{m.version} is already registered")
        versions[m.version] = _Entry(fn, tuple(aliases))
        for a in aliases:
            self._aliases[a] = m.name
        return fn

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        from . import decision  # noqa: F401  (registers built-in functions)
        from .catalog import industry  # noqa: F401  (registers catalogued industry functions)

    def _resolve(self, name: str) -> DecisionFunction:
        self._ensure_loaded()
        version = None
        if "@" in name:
            name, version = name.split("@", 1)
        name = self._aliases.get(name, name)
        if name not in self._entries:
            close = [n for n in self.names(include_unavailable=True) if name.split(".")[-1] in n][:5]
            raise UnknownFunctionError(f"no function named {name!r}" + (f"; did you mean {close}?" if close else ""))
        versions = self._entries[name]
        if version is None:
            version = sorted(versions, key=_version_key)[-1]
        if version not in versions:
            raise UnknownFunctionError(f"{name} has no version {version!r}; available: {sorted(versions)}")
        return versions[version].fn

    def takes_time_limit(self, name: str, options: Mapping[str, Any]) -> bool:
        return self._resolve(name).takes_time_limit(options)

    # ------------------------------------------------------------ query
    def names(self, *, include_unavailable: bool = False) -> list[str]:
        self._ensure_loaded()
        out = []
        for n, versions in self._entries.items():
            fn = versions[sorted(versions, key=_version_key)[-1]].fn
            if include_unavailable or fn.manifest.available:
                out.append(n)
        return sorted(out)

    def manifests(self, *, include_unavailable: bool = True) -> list[FunctionManifest]:
        return [self._resolve(n).manifest for n in self.names(include_unavailable=include_unavailable)]

    def search(self, query: str = "", *, domain: str | None = None, maturity: str | None = None,
               available_only: bool = False, limit: int = 20) -> list[dict[str, Any]]:
        """Rank functions by keyword overlap with name, title, description, keywords and register ids."""
        q = _tokens(query)
        scored = []
        for m in self.manifests():
            if domain and m.domain != domain and not m.name.startswith(domain + "."):
                continue
            if maturity and m.maturity.value != maturity:
                continue
            if available_only and not m.available:
                continue
            name_t = _tokens(m.name)
            text_t = _tokens(" ".join([m.title, m.description, " ".join(m.keywords), " ".join(m.register_ids), m.domain]))
            score = 3 * _overlap(q, name_t) + _overlap(q, text_t) if q else 1
            if query and query.lower() in m.name.lower():
                score += 5
            if score > 0:
                score += 0.5 if m.available else 0.0
                scored.append((score, m))
        scored.sort(key=lambda t: (-t[0], t[1].name))
        return [{"name": m.name, "version": m.version, "title": m.title, "domain": m.domain, "maturity": m.maturity.value,
                 "available": m.available, "score": s} for s, m in scored[:limit]]

    def describe(self, name: str) -> dict[str, Any]:
        fn = self._resolve(name)
        d = fn.manifest.to_dict()
        if isinstance(fn, UnavailableFunction):
            d["not_available_reason"] = fn.reason
        if (fn.manifest.name, fn.manifest.version) in self._deprecated:
            d["deprecated"] = self._deprecated[fn.manifest.name, fn.manifest.version]
        return d

    def get(self, name: str) -> Callable[..., Result]:
        """Return a callable bound to ``name``; raises immediately if the function is not available."""
        fn = self._resolve(name)
        if not fn.manifest.available:
            fn.plan({}, ExecutionRequest(fn.manifest.name))  # raises FeatureNotAvailableError

        def call(data: Any = None, **kwargs: Any) -> Result:
            return self.run(f"{fn.manifest.name}@{fn.manifest.version}" if "@" in name else fn.manifest.name, data, **kwargs)
        call.__name__ = fn.manifest.name.replace(".", "_")
        call.__doc__ = f"{fn.manifest.title}\n\n{fn.manifest.description}\n\nExample: {fn.manifest.example}"
        return call

    # --------------------------------------------------------- execution
    def build_request(self, name: str, data: Any = None, *, mode: str | ExecutionMode = "auto", solver: str | None = None,
                      seed: int | None = None, time_limit: float | None = None, max_cost: float | None = 0.0,
                      max_memory_bytes: int | None = None, compare_quantum: bool = False, allow_fallback: bool = False,
                      tags: Mapping[str, str] | None = None, **inputs: Any) -> ExecutionRequest:
        fn = self._resolve(name)
        merged: dict[str, Any] = {}
        if data is not None:
            if isinstance(data, Mapping):
                merged.update(data)
            else:
                merged["data"] = data
        merged.update(inputs)
        try:
            mode_e = ExecutionMode(mode.value if isinstance(mode, ExecutionMode) else str(mode))
        except ValueError:
            raise ValidationError(f"unknown mode {mode!r}; choose from {[m.value for m in ExecutionMode]}") from None
        _check_options(solver=solver, seed=seed, time_limit=time_limit, max_cost=max_cost, max_memory_bytes=max_memory_bytes, compare_quantum=compare_quantum, allow_fallback=allow_fallback)
        # A pinned call stays pinned: a version registered later must not answer it.
        function = f"{fn.manifest.name}@{fn.manifest.version}" if "@" in name else fn.manifest.name
        return ExecutionRequest(function, merged, mode_e, solver, seed, time_limit, max_cost, max_memory_bytes,
                                compare_quantum, allow_fallback, dict(tags or {}))

    def plan(self, name: str, data: Any = None, **kwargs: Any) -> Plan:
        """Dry run: validate inputs and show solver, mode, resources and cost without executing."""
        req = self.build_request(name, data, **kwargs)
        fn = self._resolve(req.function)
        if fn.manifest.available:
            fn.check_input_names(req.inputs)
        inputs = _validate(fn, req)
        plan = fn.plan(inputs, req)
        self._check_mode(fn, req)
        self._check_solver(fn, req, plan)
        return plan

    @staticmethod
    def _check_solver(fn: DecisionFunction, req: ExecutionRequest, plan: Plan) -> None:
        """An explicitly requested solver must be the one that runs; never ignore the request silently."""
        if req.solver and req.solver != plan.solver:
            if req.solver not in fn.manifest.solvers:
                msg = f"solver {req.solver!r} is not available for {fn.manifest.name}"
            else:
                msg = (f"{fn.manifest.name} chooses its solver itself in mode {plan.mode.value!r} "
                       f"(it would use {plan.solver!r}); {req.solver!r} cannot be selected")
            raise ValidationError(msg, code="SQ-204", details={"requested": req.solver, "planned": plan.solver,
                                                                "solvers": list(fn.manifest.solvers)},
                                  remediation=f"Leave solver unset, or pick one the function accepts.")

    def _check_mode(self, fn: DecisionFunction, req: ExecutionRequest) -> None:
        m = fn.manifest
        if req.mode != ExecutionMode.AUTO and req.mode not in m.modes:
            raise ExecutionModeError(
                f"{m.name} does not support mode {req.mode.value!r}; supported: {[x.value for x in m.modes]}",
                details={"supported": [x.value for x in m.modes]})

    def run(self, name: str, data: Any = None, *, store: bool = False, idempotency_key: str | None = None,
            **kwargs: Any) -> Result:
        """Validate, plan, preflight, execute and verify. ``store=True`` records the job in the local state store."""
        req = self.build_request(name, data, **kwargs)
        if store or idempotency_key:
            from .jobs.manager import JobManager
            return JobManager.default().run(req, idempotency_key=idempotency_key)
        return self.execute_request(req)

    def execute_request(self, req: ExecutionRequest, *, on_state: Callable[[str, str], None] | None = None) -> Result:
        from .preflight import enforce_budget
        fn = self._resolve(req.function)
        if not fn.manifest.available:
            fn.plan({}, req)
        old = self._deprecated.get((fn.manifest.name, fn.manifest.version))
        if old:
            import warnings
            warnings.warn(f"{fn.manifest.name}@{fn.manifest.version} is deprecated: {old}", DeprecationWarning, stacklevel=3)
        self._check_mode(fn, req)
        fn.check_input_names(req.inputs)
        inputs = _validate(fn, req)
        if on_state:
            on_state("validated", "inputs validated")
        plan = fn.plan(inputs, req)
        self._check_solver(fn, req, plan)
        if on_state:
            on_state("planned", f"solver {plan.solver}, mode {plan.mode.value}")
        enforce_budget(plan.cost, req.max_cost)
        if req.max_memory_bytes is not None and plan.resources.memory_bytes > req.max_memory_bytes:
            from .errors import ResourceLimitExceeded
            raise ResourceLimitExceeded(f"plan needs ~{plan.resources.memory_bytes:,} bytes (budget {req.max_memory_bytes:,})",
                                        details={"plan": plan.to_dict()})
        if on_state:
            on_state("running", "executing")
        t0 = time.perf_counter()
        result = fn.execute(inputs, req, plan)
        elapsed = time.perf_counter() - t0
        p = result.passport
        if p is not None:
            p.runtime_seconds = elapsed
            p.input_hash = req.input_hash()
            p.seed = req.seed
            p.requested_mode = req.mode.value
            p.overrides = _overrides(req, plan)
            p.versions = environment_versions()
            p.function_version = fn.manifest.version
            if p.cost is None or (p.cost.amount == 0 and plan.cost.amount):
                p.cost = plan.cost
            p.maturity = fn.manifest.maturity.value if p.maturity == Maturity.BETA.value else p.maturity
        result.request = req
        return result


def _check_options(**o: Any) -> None:
    """Refuse options of a wrong type or range before anything is planned."""
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v == v
    rules = {"solver": (lambda v: isinstance(v, str) and bool(v), "the name of a solver"), "seed": (lambda v: _integer(v) and v >= 0, "an integer of at least 0"),
             "time_limit": (lambda v: number(v) and v > 0, "a positive number of seconds"), "max_cost": (lambda v: number(v) and v >= 0, "an amount of at least 0"),
             "max_memory_bytes": (lambda v: _integer(v) and v > 0, "a positive number of bytes")}
    for name, (good, want) in rules.items():
        if o[name] is not None and not good(o[name]):
            raise ValidationError(f"{name} must be {want}, not {o[name]!r}", code="SQ-206", details={"option": name})
    for name in ("compare_quantum", "allow_fallback"):
        if not isinstance(o[name], bool):
            raise ValidationError(f"{name} must be True or False, not {o[name]!r}", code="SQ-206", details={"option": name})


def _integer(v: Any) -> bool:
    import operator
    if isinstance(v, bool):
        return False
    try:
        operator.index(v)
        return True
    except TypeError:
        return False


def _overrides(req: ExecutionRequest, plan: Plan) -> dict[str, Any]:
    """Options that differ from their defaults, with what the plan made of them."""
    default = ExecutionRequest(req.function)
    out = {k: getattr(req, k) for k in ("solver", "seed", "time_limit", "max_cost", "max_memory_bytes", "compare_quantum", "allow_fallback") if getattr(req, k) != getattr(default, k)}
    if req.mode != default.mode:
        out["mode"] = {"requested": req.mode.value, "planned": plan.mode.value}
    return out


def _validate(fn: DecisionFunction, req: ExecutionRequest) -> dict[str, Any]:
    """Run a function's input validation; wrong types or shapes become ValidationError, never a raw TypeError."""
    from .errors import SansqritError
    try:
        return fn.validate(dict(req.inputs))
    except SansqritError:
        raise
    except (TypeError, ValueError, KeyError, IndexError, AttributeError) as exc:
        raise ValidationError(f"{fn.manifest.name}: invalid input ({type(exc).__name__}: {exc})", code="SQ-205",
                              remediation=f"Check the input types against sq.describe({fn.manifest.name!r}).",
                              details={"error": type(exc).__name__}) from exc


def _version_key(v: str) -> tuple:
    parts = []
    for x in re.split(r"[.\-]", v):
        parts.append((0, int(x)) if x.isdigit() else (1, x))
    return tuple(parts)


REGISTRY = FunctionRegistry()


def register(fn: DecisionFunction, **kwargs: Any) -> DecisionFunction:
    return REGISTRY.register(fn, **kwargs)


def search(query: str = "", **kwargs: Any) -> list[dict[str, Any]]:
    """Find functions by keyword (``sq.search("routing")``)."""
    return REGISTRY.search(query, **kwargs)


def describe(name: str) -> dict[str, Any]:
    """Manifest of a function: inputs, outputs, maturity, modes, solvers, register ids, example."""
    return REGISTRY.describe(name)


def plan(name: str, data: Any = None, **kwargs: Any) -> Plan:
    """Show what ``run`` would do (solver, mode, resources, cost) without executing."""
    return REGISTRY.plan(name, data, **kwargs)


def get(name: str) -> Callable[..., Result]:
    """Callable for a function name (``route = sq.get("logistics.vehicle_routing")``)."""
    return REGISTRY.get(name)


def run(name: str, data: Any = None, **kwargs: Any) -> Result:
    """Run a registered function: ``sq.run("logistics.vehicle_routing", data, mode="auto")``."""
    return REGISTRY.run(name, data, **kwargs)


def list_functions(*, include_unavailable: bool = False) -> list[str]:
    return REGISTRY.names(include_unavailable=include_unavailable)


def make_passport(fn_name: str, plan: Plan, *, solver: str, status: str, executed_mode: ExecutionMode | str,
                  objective: float | None = None, baseline_solver: str | None = None,
                  baseline_objective: float | None = None, gap: float | None = None, verdict_text: str = "",
                  verified: bool = False, checks: list[dict[str, Any]] | None = None, fallback_used: bool = False,
                  maturity: str | None = None) -> EvidencePassport:
    mode = executed_mode.value if isinstance(executed_mode, ExecutionMode) else executed_mode
    return EvidencePassport(fn_name, plan.function_version, plan.mode.value, mode, solver, status, baseline_solver,
                            baseline_objective, objective, gap, verdict_text, verified, list(checks or []),
                            cost=plan.cost if plan.cost else CostQuote(), fallback_used=fallback_used,
                            maturity=maturity or Maturity.BETA.value)


def generate_code(name: str, data: Any = None, **kwargs: Any) -> str:
    """Reproducible Python for a run (API-019). Inputs must be JSON-serialisable."""
    import json as _json
    from .contracts import to_jsonable
    req = REGISTRY.build_request(name, data, **kwargs)
    inputs = _json.dumps(to_jsonable(req.inputs), indent=4, sort_keys=True, allow_nan=False)
    opts = []
    if req.mode != ExecutionMode.AUTO:
        opts.append(f"mode={req.mode.value!r}")
    for k in ("solver", "seed", "time_limit", "max_memory_bytes"):
        v = getattr(req, k)
        if v is not None:
            opts.append(f"{k}={v!r}")
    opts.append(f"max_cost={req.max_cost!r}")
    if req.allow_fallback:opts.append("allow_fallback=True")
    if req.tags:opts.append(f"tags={req.tags!r}")
    if req.compare_quantum:
        opts.append("compare_quantum=True")
    from . import __version__
    extra = ", " + ", ".join(opts) if opts else ""
    return (f"# generated by sansqrit {__version__}\nimport sansqrit as sq\nimport json\n\ninputs = json.loads({inputs!r})\n\n"
            f"result = sq.run({req.function!r}, inputs{extra})\nprint(result.summary())\n")


def compare_scenarios(name: str, scenarios: Mapping[str, Mapping[str, Any]], *, base: Mapping[str, Any] | None = None,
                      **kwargs: Any) -> list[dict[str, Any]]:
    """Run one function on several named input variants and tabulate the outcomes (GL-005, REV-009)."""
    rows = []
    for label, overrides in scenarios.items():
        inputs = {**(base or {}), **overrides}
        try:
            r = REGISTRY.run(name, inputs, **kwargs)
            rows.append({"scenario": label, "status": r.status, "objective": r.objective, "verified": r.feasible,
                         "solver": r.passport.solver if r.passport else None,
                         "input_hash": r.passport.input_hash if r.passport else None,
                         "inputs": to_jsonable(dict(inputs)), "overrides": to_jsonable(dict(overrides)),
                         "solution": to_jsonable(r.solution),
                         **{k: v for k, v in r.report.items() if isinstance(v, (int, float, str))}})
        except Exception as exc:  # report and continue with the other scenarios
            code = getattr(exc, "code", "SQ-999")
            rows.append({"scenario": label, "status": "error", "error": f"{code}: {exc}",
                         "inputs": to_jsonable(dict(inputs)), "overrides": to_jsonable(dict(overrides))})
    return rows
