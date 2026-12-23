"""ML-KEM against the official test cases of NIST (ACVP-Server, FIPS 203), and its behaviour with damaged input.

The first case of each parameter set is kept here as SHA3-256 digests. With SANSQRIT_NIST_VECTORS set to a folder that holds
``ML-KEM-keyGen-FIPS203.json`` and ``ML-KEM-encapDecap-FIPS203.json`` (the files internalProjection.json), all cases are run."""
import json
import os
from hashlib import sha3_256
from pathlib import Path

import pytest

from sansqrit.errors import ValidationError
from sansqrit.mlkem_a34 import SETS, decapsulate, encapsulate, exchange, keygen, sizes

b = bytes.fromhex
KNOWN = {
    "ML-KEM-512": ("65C47C5081A788044013AEBD3F969BB255F31333E028C5EA76AEB049BA086A67F79E9F443EA5C7A8E687AB79CF36AC521F40B777BB09730508BAF649506E8CEC", "a40cee75ef2579d6967434938ec07aea908da0071f2bf67055db084ca0243099", "41aff4274f42d029dedd49210b51939dd594a20a4414d2dbdef84c12c13e5c8c"),
    "ML-KEM-768": ("662F991D44C84D2580DD89393968EC2DDD33B905195C3596EC5293CD714F78CBC843F5583D31B7593C28859DA3A127764D124352B6A7CC5B87D74FFC22894E05", "fc9cb40f71a8c3d42287012fa224bba234ce4ca619b72a9a5641e610ebb871e5", "9a9ad7b1d349aebd64272a4a9a7deca30d83b4be65ce0468f87295025bfb4def"),
    "ML-KEM-1024": ("7C8871D318C2C067887104C7E51C86D10F91CE1EBBFDC1C05584468E878D1114EF0634E59C78932B723A17FD4053A08B61CEAA9ABEF3B2B16E0D4BABEE33A2A0", "7317f1a84d2704463868105b28de355928f470034babb4002af8db751a5b20a0", "3b987086d8bfeb3085d160d86f7dbf5e0e6bcf1d5acdbacbf05dddb120fabb0e"),
}


@pytest.mark.parametrize("name", SETS)
def test_official_keys_and_both_sides_agree(name):
    seed, public, secret = KNOWN[name]
    k = keygen(name, seed=b(seed))
    assert sha3_256(k.public).hexdigest() == public and sha3_256(k.secret).hexdigest() == secret and k.name == name
    size = sizes(name)
    for _ in range(20):
        k = keygen(name)
        shared, message = encapsulate(k.public)
        assert decapsulate(k.secret, message) == shared and len(shared) == 32
        assert (len(k.public), len(k.secret), len(message)) == (size["public"], size["secret"], size["message"])
    assert repr(k.secret) not in repr(k) and "secret" not in repr(k)


def test_changed_input():
    k = keygen()
    shared, message = encapsulate(k.public)
    for at in (0, 500, len(message) - 1):
        other = bytearray(message)
        other[at] ^= 1
        got = decapsulate(k.secret, bytes(other))
        assert got != shared and got == decapsulate(k.secret, bytes(other)) and len(got) == 32  # no error tells the sender of a changed message anything
    assert decapsulate(keygen().secret, message) != shared
    damaged = bytearray(k.secret)
    damaged[1200] ^= 1
    for f in (lambda: decapsulate(bytes(damaged), message), lambda: encapsulate(b"\xff" * 1152 + bytes(32)), lambda: encapsulate(k.public[:-1]), lambda: decapsulate(k.secret, message[:-1]), lambda: keygen("ML-KEM-2"), lambda: keygen(seed=b"1"), lambda: encapsulate(k.public, randomness=b"1")):
        with pytest.raises(ValidationError):
            f()


def test_cost_of_an_exchange():
    k = keygen()
    shared, message = encapsulate(k.public)
    r = exchange(0.01, 1e6)
    assert r["bytes"] == len(k.public) + len(message) == 2272 and r["seconds"] == pytest.approx(0.02 + 8 * 2272 / 1e6)
    with pytest.raises(ValidationError):
        exchange(-1, 1)


def test_all_official_cases():
    folder = os.environ.get("SANSQRIT_NIST_VECTORS")
    if not folder:
        pytest.skip("SANSQRIT_NIST_VECTORS is not set")
    done = 0
    for g in json.loads((Path(folder) / "ML-KEM-keyGen-FIPS203.json").read_text(encoding="utf-8"))["testGroups"]:
        for t in g["tests"]:
            k = keygen(g["parameterSet"], seed=b(t["d"]) + b(t["z"]))
            assert k.public == b(t["ek"]) and k.secret == b(t["dk"])
            done += 1
    for g in json.loads((Path(folder) / "ML-KEM-encapDecap-FIPS203.json").read_text(encoding="utf-8"))["testGroups"]:
        for t in g["tests"]:
            kind = g["function"]
            if kind == "encapsulation":
                assert encapsulate(b(t["ek"]), randomness=b(t["m"])) == (b(t["k"]), b(t["c"]))
            elif kind == "decapsulation":
                assert decapsulate(b(t["dk"]), b(t["c"])) == b(t["k"])
            else:
                try:
                    encapsulate(b(t["ek"])) if kind.startswith("encap") else decapsulate(b(t["dk"]), bytes(sizes(g["parameterSet"])["message"]))
                    fine = True
                except ValidationError:
                    fine = False
                assert fine == t["testPassed"]
            done += 1
    assert done >= 200
