"""Signed WebAssembly plugins that run with no access to the computer.

A plugin is one WebAssembly module and a manifest, signed with Ed25519. The host checks the signature before the runtime
sees a byte, refuses any module that imports something (so it cannot open files, sockets or processes, or read the
environment), and gives every call a fresh memory, a limit of instructions and a limit of memory. Arguments and results
are numbers. Needs ``pip install 'sansqrit[plugins]'``.

    package = sign_plugin(wasm_bytes, name="acme.add", version="1", exports=["add"], private_key=key)
    host = WasmHost(trusted={public_bytes(key)})
    host.load(package).call("add", 2, 3)
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
from typing import Any, Iterable, Mapping

from .errors import FeatureNotAvailableError, ResourceLimitExceeded, SecurityError, ValidationError

_MAX_MODULE = 4 * 1024 * 1024


def _libraries():
    try:
        import wasmtime
        from cryptography.hazmat.primitives.asymmetric import ed25519
    except ImportError:
        raise FeatureNotAvailableError("signed plugins need wasmtime and cryptography: pip install 'sansqrit[plugins]'") from None
    return wasmtime, ed25519


def public_bytes(private_key: Any) -> bytes:
    return private_key.public_key().public_bytes_raw()


def _message(manifest: Mapping[str, Any]) -> bytes:
    return b"sansqrit wasm plugin 1\n" + json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def sign_plugin(wasm: bytes, *, name: str, version: str, exports: Iterable[str], private_key: Any) -> dict[str, Any]:
    exports = sorted(exports)
    if not name.strip() or not version.strip() or not exports or not wasm:
        raise ValidationError("a plugin has a name, a version, at least one export and a module")
    manifest = {"name": name, "version": version, "exports": exports, "sha256": hashlib.sha256(wasm).hexdigest()}
    return {"manifest": manifest, "module": base64.b64encode(wasm).decode(), "key": public_bytes(private_key).hex(),
            "signature": private_key.sign(_message(manifest)).hex()}


class WasmHost:
    def __init__(self, trusted: Iterable[bytes], *, instructions: int = 10_000_000, memory_bytes: int = 16 * 1024 * 1024, revocations: Any = None):
        self.trusted = frozenset(trusted)
        if not self.trusted or not all(isinstance(k, bytes) and len(k) == 32 for k in self.trusted):
            raise ValidationError("name the public keys you trust (32 bytes each)")
        if not 1_000 <= instructions <= 10**12 or not 65536 <= memory_bytes <= 1 << 31:
            raise ValidationError("the instruction limit is 1,000 to 10^12 and the memory limit 64 KiB to 2 GiB")
        self.instructions, self.memory_bytes, self.revocations = instructions, memory_bytes, revocations

    def load(self, package: Mapping[str, Any]) -> "WasmPlugin":
        wasmtime, ed25519 = _libraries()
        try:
            manifest = dict(package["manifest"])
            key = bytes.fromhex(package["key"])
            signature = bytes.fromhex(package["signature"])
            wasm = base64.b64decode(package["module"], validate=True)
        except (KeyError, TypeError, ValueError, binascii.Error):
            raise SecurityError("not a signed plugin: manifest, module, key and signature are needed") from None
        if key not in self.trusted:
            raise SecurityError("the plugin is signed with a key that is not trusted")
        try:
            ed25519.Ed25519PublicKey.from_public_bytes(key).verify(signature, _message(manifest))
        except Exception:
            raise SecurityError("the signature does not match the manifest") from None
        if len(wasm) > _MAX_MODULE:
            raise ResourceLimitExceeded("a module has at most 4 MiB")
        if hashlib.sha256(wasm).hexdigest() != manifest.get("sha256"):
            raise SecurityError("the module is not the one that was signed")
        if self.revocations is not None:
            self.revocations.check(wasm)
        config = wasmtime.Config()
        config.consume_fuel = True
        engine = wasmtime.Engine(config)
        try:
            module = wasmtime.Module(engine, wasm)
        except wasmtime.WasmtimeError as e:
            raise ValidationError(f"not a valid WebAssembly module: {str(e).splitlines()[0]}") from None
        if module.imports:
            raise SecurityError("the module asks for imports; a sandboxed plugin gets none: " + ", ".join(f"{i.module}.{i.name}" for i in module.imports)[:200])
        offered = {e.name for e in module.exports}
        if set(manifest["exports"]) - offered:
            raise ValidationError(f"the module does not export {sorted(set(manifest['exports']) - offered)}")
        return WasmPlugin(self, wasmtime, engine, module, manifest)


class WasmPlugin:
    def __init__(self, host: WasmHost, wasmtime: Any, engine: Any, module: Any, manifest: Mapping[str, Any]):
        self._host, self._wasmtime, self._engine, self._module = host, wasmtime, engine, module
        self.name, self.version, self.exports = manifest["name"], manifest["version"], tuple(manifest["exports"])

    def call(self, export: str, *numbers: int | float) -> Any:
        if export not in self.exports:
            raise ValidationError(f"the plugin declares {list(self.exports)}, not {export!r}")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in numbers):
            raise ValidationError("arguments are numbers")
        w = self._wasmtime
        store = w.Store(self._engine)
        store.set_fuel(self._host.instructions)
        store.set_limits(memory_size=self._host.memory_bytes, table_elements=10_000, instances=1, tables=4, memories=1)
        try:
            function = w.Instance(store, self._module, []).exports(store)[export]
            return function(store, *numbers)
        except (w.Trap, w.WasmtimeError) as e:
            lines = str(e).splitlines()
            reason = next((x.strip() for x in reversed(lines) if x.strip()), "trap")
            if store.get_fuel() == 0 or "fuel" in str(e):
                raise ResourceLimitExceeded("the plugin used up its instructions") from None
            raise ResourceLimitExceeded(f"the plugin was stopped: {reason[:200]}") from None
        except TypeError as e:
            raise ValidationError(f"the arguments do not fit {export}: {e}") from None
