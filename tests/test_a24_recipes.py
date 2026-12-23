"""Pinned versions, validated options in the passport, recipes and signed catalogues."""
import importlib.util
import json
import threading
import warnings
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

import sansqrit as sq
from sansqrit.contracts import ExecutionMode, FunctionManifest, Plan, Result, to_jsonable
from sansqrit.errors import ResourceLimitExceeded, SecurityError, UnknownFunctionError, ValidationError
from sansqrit.recipes_a24 import Recipe, Step, compose, fetch_catalogue, open_catalogue, sign_catalogue
from sansqrit.registry import REGISTRY, DecisionFunction, FunctionRegistry, make_passport

KEY = b"k" * 32
GOLDEN = json.loads((Path(__file__).parent / "data/pinned_calls_a22.json").read_text(encoding="utf-8"))


def close(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(close, a, b))
    return a == pytest.approx(b, rel=1e-6, abs=1e-6) if isinstance(a, float) and isinstance(b, (int, float)) else a == b


# ------------------------------------------------------------------ pinned calls and deprecation
@pytest.mark.parametrize("call", GOLDEN["calls"], ids=lambda c: c["function"])
def test_pinned_calls_give_the_results_of_2_0_0a22(call):
    assert GOLDEN["made_with"] == "2.0.0a22"
    r = sq.run(call["function"], call["inputs"], **call["options"])
    # The reference was made with OR-Tools, which does not prove routes optimal; without it the exact solver does.
    proven = "routing" in call["function"] and importlib.util.find_spec("ortools") is None
    assert r.passport.solver == "highs" or not proven
    assert r.status == ("optimal" if proven else call["status"]) and r.objective == pytest.approx(call["objective"], rel=1e-6) and r.request.function == call["function"]
    if "routing" not in call["function"] and "maxcut" not in call["function"]:  # these have several equally good answers
        assert close(call["solution"], to_jsonable(r.solution))


class Echo(DecisionFunction):
    def __init__(self, version, factor):
        self.manifest = FunctionManifest("test.echo", version, "Echo", "Test function", "test", solvers=("plain",))
        self.factor = factor

    def plan(self, inputs, request):
        return Plan("test.echo", self.manifest.version, ExecutionMode.CLASSICAL, "plain", None)

    def execute(self, inputs, request, plan):
        return Result("test.echo", "ok", {"value": self.factor * inputs["x"]}, passport=make_passport("test.echo", plan, solver="plain", status="ok", executed_mode="classical"))


def test_a_pinned_call_never_runs_a_newer_version():
    r = FunctionRegistry()
    r._loaded = True
    r.register(Echo("1.0.0", 1)); old = r.run("test.echo@1.0.0", x=2)
    r.register(Echo("2.0.0", 10))
    assert r.run("test.echo@1.0.0", x=2).solution == old.solution == {"value": 2} and r.run("test.echo", x=2).solution == {"value": 20}
    assert r.get("test.echo@1.0.0")(x=3).solution == {"value": 3} and r.run("test.echo@1.0.0", x=2).passport.function_version == "1.0.0"
    assert r.run("test.echo@1.0.0", x=2).passport.input_hash == old.passport.input_hash != r.run("test.echo", x=2).passport.input_hash
    r.deprecate("test.echo@1.0.0", "use version 2, which multiplies by ten")
    with pytest.warns(DeprecationWarning, match="use version 2"):
        assert r.run("test.echo@1.0.0", x=2).solution == {"value": 2}
    assert "use version 2" in r.describe("test.echo@1.0.0")["deprecated"] and "deprecated" not in r.describe("test.echo")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r.run("test.echo", x=2)
    with pytest.raises(UnknownFunctionError):
        r.run("test.echo@3.0.0", x=2)
    with pytest.raises(ValidationError):
        r.deprecate("test.echo", "no version")


# ------------------------------------------------------------------ options
def test_options_are_recorded_in_the_passport(tmp_path):
    data = {"values": [3, 4], "weights": [2, 3], "capacity": 4}
    assert sq.run("optimization.knapsack", data).passport.overrides == {}
    r = sq.run("optimization.knapsack", data, seed=4, time_limit=9, mode="classical", max_memory_bytes=10 ** 9)
    assert r.passport.overrides == {"seed": 4, "time_limit": 9, "max_memory_bytes": 10 ** 9, "mode": {"requested": "classical", "planned": "classical"}}
    assert json.loads(r.to_json())["passport"]["overrides"]["seed"] == 4


@pytest.mark.parametrize("option,value", [("seed", -1), ("seed", 1.5), ("seed", True), ("time_limit", 0), ("time_limit", "9"), ("time_limit", float("nan")), ("max_cost", -1), ("max_memory_bytes", 0), ("solver", 3), ("solver", ""),
                                          ("compare_quantum", "no"), ("allow_fallback", 1)])
def test_bad_options_are_refused_before_planning(option, value):
    with pytest.raises(ValidationError, match=option) as e:
        sq.run("optimization.knapsack", values=[1], weights=[1], capacity=1, **{option: value})
    assert e.value.code == "SQ-206"
    with pytest.raises(ValidationError):
        sq.run("optimization.knapsack", values=[1], weights=[1], capacity=1, solver="unknown-solver")


# ------------------------------------------------------------------ recipes
def budget_recipe():
    """Money buys 2 units per coin; the units are the capacity of a knapsack."""
    return Recipe("buy-and-pack", "1.0", [
        Step("buy", "optimization.linear_program", {"c": [-1.0], "A_ub": [[0.5]], "b_ub": [{"$input": "money"}]}),
        Step("pack", "optimization.knapsack", {"values": {"$input": "values"}, "weights": {"$input": "weights"}, "capacity": {"$step": "buy", "path": "solution.x.x0"}}, {"seed": 1})])


def test_a_recipe_chains_functions_and_records_where_values_came_from():
    r = budget_recipe().pin()
    assert r.arguments == ("money", "values", "weights") and r.resolve() == {"buy": "optimization.linear_program@1.0.0", "pack": "optimization.knapsack@1.0.0"}
    out = r.run(money=2.5, values=[3, 4, 5], weights=[2, 3, 4])
    direct = sq.run("optimization.knapsack", values=[3, 4, 5], weights=[2, 3, 4], capacity=5.0)
    assert out.ok and out.output == direct.to_dict()["solution"] and out["buy"].objective == pytest.approx(-5) and out.provenance["recipe_digest"] == r.digest
    assert [(s["step"], s["from_steps"], s["options"]) for s in out.provenance["steps"]] == [("buy", [], {}), ("pack", ["buy"], {"seed": 1})]
    assert out.provenance["steps"][1]["input_hash"] == out["pack"].passport.input_hash
    again = Recipe.from_dict(json.loads(json.dumps(r.to_dict())))
    assert again.digest == r.digest and again.run(money=2.5, values=[3, 4, 5], weights=[2, 3, 4]).output == out.output


def test_two_functions_as_one():
    both = compose("optimization.linear_program", "optimization.knapsack", connect={"capacity": "solution.x.x0"}, optional=["first.c", "first.A_ub", "first.b_ub", "second.names"])
    assert both.arguments == ("A_ub", "b_ub", "c", "names", "values", "weights")
    out = both.run(c=[-1.0], A_ub=[[1.0]], b_ub=[5.0], values=[3, 4, 5], weights=[2, 3, 4], names=["a", "b", "c"])
    assert out.output["selected"] == ["a", "b"]
    same = compose("optimization.knapsack", "optimization.knapsack", connect={"capacity": "solution.value"})
    assert same.arguments == ("capacity", "first_values", "first_weights", "second_values", "second_weights")
    for bad in ({"connect": {}}, {"connect": {"nothing": "x"}}, {"connect": {"capacity": "x"}, "optional": ["first.nothing"]}):
        with pytest.raises(ValidationError):
            compose("optimization.linear_program", "optimization.knapsack", **bad)


def test_pins_are_enforced():
    r = budget_recipe()
    with pytest.raises(ValidationError, match="not pinned"):
        r.run(money=1, values=[1], weights=[1])
    d = r.pin().to_dict()
    d["steps"][0]["manifest"] = "0" * 64
    with pytest.raises(ValidationError, match="described differently"):
        Recipe.from_dict(d).run(money=1, values=[1], weights=[1])
    d = r.pin().to_dict()
    d["steps"][0]["function"] = "optimization.linear_program@9.9.9"
    with pytest.raises(UnknownFunctionError):
        Recipe.from_dict(d).resolve()


def test_reductions_and_reference_errors():
    step = Step("a", "optimization.knapsack", {"values": [3, 4], "weights": [2, 3], "capacity": 9})
    run = lambda ref: Recipe("r", "1", [step], output=ref).pin().run().output
    assert run({"$step": "a", "path": "solution.selected", "take": "count"}) == 2 and run({"$step": "a", "path": "solution.load", "take": "sum", "times": 2}) == 10
    assert run({"total": {"$step": "a", "path": "objective"}, "note": "x"}) == {"total": 7.0, "note": "x"}
    for ref, text in (({"$step": "a", "path": "solution.nothing"}, "is not one of"), ({"$step": "a", "path": "solution.selected.5"}, "is not one of"), ({"$step": "a", "path": "solution.selected", "take": "sum"}, "cannot be computed")):
        with pytest.raises(ValidationError, match=text):
            run(ref)
    for steps, output in (([step, step], None), ([Step("a", "f", {"x": {"$step": "b"}})], None), ([Step("a", "f", {}, {"host": 1})], None), ([], None), ([step], {"$step": "z"}), ([step], {"$step": "a", "code": "1"}), ([step], {"$step": "a", "take": "eval"})):
        with pytest.raises(ValidationError):
            Recipe("r", "1", steps, output=output)


def test_the_step_is_noted_also_before_python_3_11():
    from sansqrit.recipes_a24 import _note

    class Old(Exception):
        """Behaves like an exception of Python 3.10."""
        def __getattribute__(self, name):
            if name == "add_note":
                raise AttributeError(name)
            return super().__getattribute__(name)

    exc = Old("x")
    _note(exc, "first")
    _note(exc, "second")
    assert exc.__notes__ == ["first", "second"]


def test_a_failing_step_is_named_and_stops_the_run():
    r = Recipe("r", "1", [Step("bad", "optimization.linear_program", {"c": [1.0], "A_ub": [[1.0], [-1.0]], "b_ub": [1.0, -2.0]}), Step("next", "optimization.knapsack", {"values": [1], "weights": [1], "capacity": 1})]).pin()
    with pytest.raises(Exception) as e:
        r.run()
    assert "bad" in str(e.value) + "".join(getattr(e.value, "__notes__", ()))


# ------------------------------------------------------------------ catalogues
def signed(**kw):
    return sign_catalogue([budget_recipe().pin()], **{"key": KEY, "publisher": "acme", "sequence": 3, "expires": "2099-01-01", **kw})


def test_a_catalogue_opens_with_its_key_or_digest():
    data = signed()
    c = open_catalogue(data, key=KEY, publisher="acme", newer_than=2)
    assert list(c.recipes) == ["buy-and-pack@1.0"] and c.sequence == 3
    assert open_catalogue(data, digest=c.digest).recipes["buy-and-pack@1.0"].run(money=2.5, values=[3, 4, 5], weights=[2, 3, 4]).ok


def test_tampered_or_stale_catalogues_are_refused():
    data = signed()
    d = json.loads(data)
    def edited(change):
        e = json.loads(data); change(e); return json.dumps(e).encode()
    cases = [edited(lambda e: e["body"].update(sequence=4)), edited(lambda e: e["body"]["recipes"][0]["steps"][0].update(function="optimization.knapsack@1.0.0")), edited(lambda e: e.update(signature="0" * 64)),
             edited(lambda e: e["body"].pop("expires")), edited(lambda e: e.update(extra=1)), data[:-5], b"[]", data.replace(b'"publisher"', b'"publisher": "x", "publisher"', 1)]
    for bad in cases:
        with pytest.raises(SecurityError):
            open_catalogue(bad, key=KEY)
        with pytest.raises(SecurityError):
            open_catalogue(bad, digest=open_catalogue(data, key=KEY).digest)
    for kw in ({}, {"key": b"x" * 32}, {"key": KEY, "publisher": "other"}, {"key": KEY, "newer_than": 3}, {"key": KEY, "now": datetime(2100, 1, 1, tzinfo=timezone.utc)}):
        with pytest.raises(SecurityError):
            open_catalogue(data, **kw)
    with pytest.raises(ResourceLimitExceeded):
        open_catalogue(b" " * (1 << 20) + data, key=KEY)
    with pytest.raises(ValidationError):
        open_catalogue(data, key=b"short")
    assert d["body"]["publisher"] == "acme"


def test_a_signed_catalogue_still_cannot_bring_code():
    """Even with the right key: unknown functions, extra fields and unknown options are refused, and nothing is imported."""
    from sansqrit.recipes_a24 import _signature
    base = json.loads(signed())["body"]
    def attempt(change):
        body = json.loads(json.dumps(base)); change(body["recipes"][0]["steps"][0])
        return json.dumps({"body": body, "signature": _signature(KEY, body)}).encode()
    for change in (lambda s: s.update(function="os.system@1"), lambda s: s.update(code="import os"), lambda s: s.update(options={"hook": "os.system"}), lambda s: s.update(inputs={"c": {"$step": "buy", "path": "__class__"}})):
        with pytest.raises((ValidationError, UnknownFunctionError)):
            open_catalogue(attempt(change), key=KEY)


def test_download():
    data = signed()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/moved":
                self.send_response(302); self.send_header("Location", "/ok"); self.end_headers()
                return
            self.send_response(200 if self.path in ("/ok", "/big") else 404); self.end_headers()
            self.wfile.write(data if self.path == "/ok" else b" " * (1 << 21) if self.path == "/big" else b"")

        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        assert fetch_catalogue(base + "/ok", key=KEY).publisher == "acme"
        for path, error in (("/moved", ValidationError), ("/none", ValidationError), ("/big", ResourceLimitExceeded)):
            with pytest.raises(error):
                fetch_catalogue(base + path, key=KEY)
    finally:
        server.shutdown(); server.server_close()
    with pytest.raises(ValidationError, match="downloaded"):
        fetch_catalogue(base + "/ok", key=KEY, timeout=2)
    for url in ("http://example.com/c", "ftp://example.com/c", "file:///c", "https://user:pw@example.com/c"):
        with pytest.raises(SecurityError):
            fetch_catalogue(url, key=KEY)
    with pytest.raises(SecurityError, match="key"):
        fetch_catalogue("https://example.com/c")


def test_the_shared_registry_was_not_changed():
    assert "test.echo" not in REGISTRY.names(include_unavailable=True)
