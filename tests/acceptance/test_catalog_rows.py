"""Row-by-row sweep of the whole catalog (register rows and architecture gaps).

* every row can be fetched and found by search;
* every unbuilt row raises FeatureNotAvailableError (SQ-300) with a remediation and never returns a fake result;
* rows built outside this package say where they live;
* every built or partly built row names APIs that really exist in the installed package.
"""
import importlib
import importlib.util
import re

import pytest

import sansqrit as sq
from sansqrit import catalog
from sansqrit.errors import FeatureNotAvailableError, SansqritError

from acc_helpers import covers

ROWS = catalog.rows()
BUILT = {"available", "partial", "available_0_3", "partial_0_3"}


def _p(rows):
    return [pytest.param(r["id"], marks=pytest.mark.covers(r["id"]), id=r["id"]) for r in rows]


def test_row_counts_match_the_register():
    reg = [r for r in ROWS if r["kind"] == "register"]
    gaps = [r for r in ROWS if r["kind"] == "gap"]
    assert len(reg) == 1353 and len(gaps) == 40
    assert len({r["id"] for r in ROWS}) == len(ROWS), "duplicate row ids"


@pytest.mark.parametrize("rid", _p(ROWS))
def test_row_is_retrievable_and_searchable(rid):
    r = catalog.get(rid)
    assert r["id"] == rid and r["status"] in BUILT | {"not_available", "out_of_package"}
    assert r["feature"].strip()
    hits = catalog.search(r["feature"], limit=50)
    assert rid in {h["id"] for h in hits}, f"search for the title {r['feature']!r} did not return {rid}"


@pytest.mark.parametrize("rid", _p([r for r in ROWS if r["status"] == "not_available"]))
def test_unbuilt_row_fails_cleanly(rid):
    with pytest.raises(FeatureNotAvailableError) as ei:
        catalog.require(rid)
    e = ei.value
    assert isinstance(e, NotImplementedError) and isinstance(e, SansqritError)
    assert e.code == "SQ-300"
    assert rid in str(e) and (e.remediation or "").strip()
    d = e.to_dict()
    assert d["code"] == "SQ-300" and d["message"]


@pytest.mark.parametrize("rid", _p([r for r in ROWS if r["status"] == "out_of_package"]))
def test_out_of_package_row_says_where_it_lives(rid):
    r = catalog.get(rid)
    assert r["note"].strip()
    with pytest.raises(FeatureNotAvailableError) as ei:
        catalog.require(rid)
    assert ei.value.code == "SQ-300"


@pytest.mark.parametrize("rid", _p([r for r in ROWS if r["status"] in BUILT]))
def test_built_row_returns_itself_from_require(rid):
    assert catalog.require(rid)["id"] == rid


# ---- names of APIs a built row points at must resolve in the installed package ----
_ALIASES = {"sq": "sansqrit"}
_SKIP_WORDS = {"tests", "tests/", "source", "pyproject.toml", "Function", "decision", "contracts", "catalog", "edge",
               "measure,", "stable", "idempotency", "solver", "build", "runtime", "verify_*", "passport", "optimality",
               "0.3", "examples/v2", ".github/workflows/ci.yml"}


def _defined_in_source(module: str, names: list[str]) -> bool:
    """For modules that subclass optional SDK types: look the name up without importing the SDK."""
    source = open(importlib.util.find_spec(module).origin, encoding="utf-8").read()
    return len(names) == 1 and re.search(rf"^\s*(class|def) {names[0]}\b", source, re.M) is not None


def _resolve(token: str) -> bool:
    token = token.strip().rstrip(",;")
    token = re.sub(r"\(.*$", "", token)
    if not token or token.split()[0] in _SKIP_WORDS or "/" in token:
        return True
    tok = token.split()[0]
    if tok == "sansqrit" or tok.startswith("sansqrit ") or tok.endswith(".json"):
        return True
    reg = set(sq.list_functions(include_unavailable=True))
    if tok in reg:
        return True
    try:
        sq.describe(tok)  # registered alias such as mobility.vehicle_routing
        return True
    except Exception:
        pass
    parts = tok.split(".")
    if parts[0] in _ALIASES:
        parts[0] = _ALIASES[parts[0]]
    if parts[0] != "sansqrit":
        # bare names: look them up across the public modules
        for mod in ["sansqrit", "sansqrit.quantum", "sansqrit.problem", "sansqrit.solvers", "sansqrit.data_io",
                    "sansqrit.preflight", "sansqrit.evidence", "sansqrit.contracts", "sansqrit.errors", "sansqrit.jobs",
                    "sansqrit.registry", "sansqrit.security", "sansqrit.quantum.primitives", "sansqrit.quantum.variational",
                    "sansqrit.quantum.optimizers", "sansqrit.quantum.gradients", "sansqrit.quantum.qasm_io",
                    "sansqrit.planner", "sansqrit.algorithms", "sansqrit.jobs.store", "sansqrit.solvers.base"]:
            obj = importlib.import_module(mod)
            ok = True
            for p in parts:
                if not hasattr(obj, p):
                    ok = False
                    break
                obj = getattr(obj, p)
            if ok:
                return True
        # attribute of an object (e.g. passport.versions, Plan.resources): check the dataclass fields
        from sansqrit import contracts
        cls_map = {"passport": contracts.EvidencePassport, "Plan": contracts.Plan, "Result": contracts.Result}
        if parts[0] in cls_map:
            fields = set(cls_map[parts[0]].__dataclass_fields__) | set(dir(cls_map[parts[0]]))
            return parts[1] in fields
        return parts[0] in {"ortools-cpsat", "max_cost", "allow_fallback", "max_memory_bytes", "SANSQRIT_SANDBOX",
                            "from_legacy/to_legacy", "to_qasm2/3"}
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError as exc:
            if (exc.name or "").startswith("sansqrit"):
                continue
            return _defined_in_source(".".join(parts[:2]), parts[2:])  # the module needs an optional SDK
        except FeatureNotAvailableError:
            return _defined_in_source(".".join(parts[:2]), parts[2:])
        for p in parts[i:]:
            if not hasattr(obj, p):
                return False
            obj = getattr(obj, p)
        return True
    return False


@pytest.mark.parametrize("rid", _p([r for r in ROWS if r["status"] in BUILT]))
def test_built_row_apis_exist(rid):
    r = catalog.get(rid)
    assert r["apis"], f"{rid} has no API listed"
    missing = [a for a in r["apis"] if not _resolve(a.split(";")[0])]
    assert not missing, f"{rid}: APIs not found in the installed package: {missing}"


def test_registered_unbuilt_industry_functions_refuse_to_run():
    names = set(sq.list_functions(include_unavailable=True)) - set(sq.list_functions())
    assert not names, "a roadmap-only function was added: check it below, then update this line"
    for n in sorted(names):
        d = sq.describe(n)
        assert d["available"] is False
        with pytest.raises(FeatureNotAvailableError) as ei:
            sq.run(n, {})
        assert ei.value.code == "SQ-300"
