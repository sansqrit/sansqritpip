# needs: wasmtime, cryptography
"""Running a signed WebAssembly plugin in a sandbox.

Only a trusted key and an unaltered module are accepted.
"""
import base64

import wasmtime
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import sansqrit as sq
from sansqrit.errors import SecurityError
from sansqrit.wasm_a46 import public_bytes

wasm = bytes(wasmtime.wat2wasm("""(module (func (export "area") (param i32 i32) (result i32)
    local.get 0 local.get 1 i32.mul))"""))
key = Ed25519PrivateKey.from_private_bytes(bytes(range(32)))  # demo key only
package = sq.sign_plugin(wasm, name="demo.area", version="1", exports=["area"], private_key=key)
host = sq.WasmHost(trusted={public_bytes(key)})
area = host.load(package).call("area", 6, 7)

stranger = sq.WasmHost(trusted={public_bytes(Ed25519PrivateKey.from_private_bytes(bytes(32)))})
altered = dict(package, module=base64.b64encode(wasm + b"\x00\x02\x01x").decode())
refused = []
for target, item in ((stranger, package), (host, altered)):
    try:
        target.load(item)
    except SecurityError as exc:
        refused.append(exc.message)

assert area == 42
assert "not trusted" in refused[0] and "not the one that was signed" in refused[1]
print(area, refused)
