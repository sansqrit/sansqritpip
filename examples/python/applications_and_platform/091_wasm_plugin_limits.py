# needs: wasmtime, cryptography
"""A sandboxed plugin gets no imports and only a limited amount of work.

A module that wants host access or loops forever is stopped.
"""
import wasmtime
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import sansqrit as sq
from sansqrit.errors import ResourceLimitExceeded, SecurityError
from sansqrit.wasm_a46 import public_bytes

key = Ed25519PrivateKey.from_private_bytes(bytes([7]) * 32)  # demo key only
host = sq.WasmHost(trusted={public_bytes(key)}, instructions=10_000)


def package(text, name):
    return sq.sign_plugin(bytes(wasmtime.wat2wasm(text)), name=name, version="1",
                          exports=["run"], private_key=key)


nosy = package('(module (import "env" "open" (func)) (func (export "run")))', "demo.nosy")
spin = package('(module (func (export "run") (loop br 0)))', "demo.spin")
stopped = []
try:
    host.load(nosy)
except SecurityError as exc:
    stopped.append(exc.message)
try:
    host.load(spin).call("run")
except ResourceLimitExceeded as exc:
    stopped.append(exc.message)

assert "env.open" in stopped[0]
assert "instructions" in stopped[1]
print(stopped)
