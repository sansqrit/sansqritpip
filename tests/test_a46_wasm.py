"""G-06: plugins are signed, and the sandbox gives them nothing but numbers."""
import os

import pytest

from sansqrit.errors import ResourceLimitExceeded, SecurityError, ValidationError
from sansqrit.wasm_a46 import WasmHost, public_bytes, sign_plugin

if os.environ.get("SANSQRIT_REQUIRE_WASM"):
    import cryptography  # noqa: F401
    import wasmtime
else:
    pytest.importorskip("cryptography")
    wasmtime = pytest.importorskip("wasmtime")
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402

ADD = """(module
  (func (export "add") (param i32 i32) (result i32) local.get 0 local.get 1 i32.add)
  (func (export "hidden") (result i32) i32.const 1))"""
LOOP = '(module (func (export "spin") (loop br 0)))'
GROW = """(module (memory (export "memory") 1)
  (func (export "grow") (param i32) (result i32) local.get 0 memory.grow)
  (func (export "peek") (param i32) (result i32) local.get 0 i32.load))"""
DEEP = '(module (func $f (export "deep") call $f))'
WASI = """(module (import "wasi_snapshot_preview1" "fd_write" (func (param i32 i32 i32 i32) (result i32)))
  (func (export "add") (result i32) i32.const 1))"""

KEY = Ed25519PrivateKey.generate()


def package(text, exports, key=KEY):
    return sign_plugin(bytes(wasmtime.wat2wasm(text)), name="t.x", version="1", exports=exports, private_key=key)


def host(**settings):
    return WasmHost([public_bytes(KEY)], **settings)


def test_a_signed_plugin_runs_and_only_its_declared_functions():
    plugin = host().load(package(ADD, ["add"]))
    assert plugin.call("add", 2, 3) == 5 and (plugin.name, plugin.exports) == ("t.x", ("add",))
    for bad in (("hidden",), ("add", "1", 2), ("add", 1)):
        with pytest.raises((ValidationError, ResourceLimitExceeded)):
            plugin.call(*bad)


def test_unsigned_changed_and_untrusted_code_is_refused():
    good = package(ADD, ["add"])
    other = bytes(wasmtime.wat2wasm(LOOP))
    import base64

    changes = [
        {k: v for k, v in good.items() if k != "signature"},
        {**good, "signature": "00" * 64},
        {**good, "module": base64.b64encode(other).decode()},
        {**good, "manifest": {**good["manifest"], "exports": ["add", "hidden"]}},
        package(ADD, ["add"], key=Ed25519PrivateKey.generate()),
    ]
    for bad in changes:
        with pytest.raises(SecurityError):
            host().load(bad)
    with pytest.raises(ValidationError):
        host().load(package(ADD, ["missing"]))
    with pytest.raises(ValidationError):
        WasmHost([])


def test_a_plugin_that_asks_for_the_computer_is_refused():
    with pytest.raises(SecurityError, match="imports"):
        host().load(package(WASI, ["add"]))


def test_instructions_memory_and_depth_are_limited():
    with pytest.raises(ResourceLimitExceeded, match="instructions"):
        host(instructions=100_000).load(package(LOOP, ["spin"])).call("spin")
    grow = host(memory_bytes=4 * 65536).load(package(GROW, ["grow", "peek"]))
    assert grow.call("grow", 2) == 1 and grow.call("grow", 100) == -1  # over the limit: refused to the plugin
    assert grow.call("grow", 3) == 1  # every call starts with a fresh memory
    with pytest.raises(ResourceLimitExceeded):
        grow.call("peek", 10_000_000)  # outside its own memory
    with pytest.raises(ResourceLimitExceeded):
        host().load(package(DEEP, ["deep"])).call("deep")


def test_a_revoked_module_is_not_loaded(tmp_path):
    from sansqrit.assurance_a46 import Revocations

    signed = package(ADD, ["add"])
    revoked = Revocations(tmp_path / "r.jsonl")
    host(revocations=revoked).load(signed)
    revoked.add(signed["manifest"]["sha256"], kind="plugin", by="ana", reason="wrong sum")
    with pytest.raises(SecurityError, match="revoked"):
        host(revocations=revoked).load(signed)
