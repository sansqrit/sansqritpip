"""Alpha 39: what jobs cost and for whom, and sign-in with company accounts."""
import base64
import hashlib
import json
import threading
import time
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sansqrit.errors import BudgetExceededError, JobStateError, SecurityError, ValidationError
from sansqrit.identity_a39 import Grant, IdentityProvider, allows, fetch_keys, verify_es256, verify_rs256
from sansqrit.usage_a39 import Tariff, UsageBook, micros, money, period, read_receipts

TARIFF = Tariff("t1", {"job": "0.01", "second": "0.002"})


@pytest.fixture
def book(tmp_path):
    return UsageBook(tmp_path / "usage.db", tariff=TARIFF)


# ------------------------------------------------------------------ accounts
def test_amounts_are_exact():
    assert micros("0.1") + micros("0.2") == micros("0.3") == 300_000 and micros(0.1) == 100_000 and micros(Decimal("1.0000005"), up=True) == 1_000_001
    assert TARIFF.price({"job": 1, "second": 12.5}) == 35_000 and TARIFF.price({"second": 0.0001}) == 1  # rounded up once
    for bad in (True, None, "x", -1, "nan", float("inf"), 10 ** 10):
        with pytest.raises(ValidationError):
            micros(bad)
    for bad in ({"gpu": 1}, {"second": -1}, {"second": True}, {"second": float("nan")}):
        with pytest.raises(ValidationError):
            TARIFF.price(bad)


def test_reserve_settle_release_and_refund(book):
    book.set_budget("acme", "1")
    assert book.reserve("acme", "a", "0.6", project="north")["reserved"] == 0.6
    assert book.reserve("acme", "a", "0.6", project="north")["reserved"] == 0.6  # repeated, not doubled
    with pytest.raises(BudgetExceededError) as info:
        book.reserve("acme", "b", "0.5")
    assert info.value.details == {"left": 0.4, "needed": 0.5}
    assert book.settle("acme", "a", {"job": 1, "second": 20})["charged"] == 0.05
    assert book.settle("acme", "a", {"job": 1, "second": 20})["charged"] == 0.05
    with pytest.raises(JobStateError):
        book.settle("acme", "a", {"job": 1, "second": 21})
    book.reserve("acme", "b", "0.95")
    assert book.release("acme", "b")["reserved"] == 0 and book.release("acme", "b")["state"] == "released"
    assert book.refund("acme", "a", "0.02", reason="late", key="r1")["charged"] == 0.03 == book.refund("acme", "a", "0.02", reason="late", key="r1")["charged"]
    for amount, reason, key in (("0.031", "all of it", ""), ("0.01", "", ""), ("0", "nothing", ""), ("0.01", "another amount", "r1")):
        with pytest.raises(ValidationError):
            book.refund("acme", "a", amount, reason=reason, key=key)
    with pytest.raises(JobStateError):
        book.release("acme", "a")
    assert [e["kind"] for e in book.entries("acme")] == ["reserved", "charged", "reserved", "released", "refund"]


def test_parallel_reservations_never_pass_the_budget(book):
    book.set_budget("acme", "1")
    done, start = [], threading.Barrier(12)

    def ask(k):
        start.wait()
        try:
            UsageBook(book.path, tariff=TARIFF).reserve("acme", f"j{k}", "0.3")
            done.append(k)
        except BudgetExceededError:
            pass
    threads = [threading.Thread(target=ask, args=(k,)) for k in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(done) == 3 and book.report("acme")["reserved"] == 0.9


def test_costs_belong_to_one_tenant_project_function_and_person(book):
    book.set_budget("acme", "1", project="north")
    for k, (tenant, project, function, actor, seconds) in enumerate((("acme", "north", "f", "ana", 10), ("acme", "north", "g", "ben", 20), ("acme", "south", "f", "ana", 30), ("other", "north", "f", "eve", 40))):
        book.reserve(tenant, f"j{k}", "0.5", project=project, function=function, actor=actor)
        book.settle(tenant, f"j{k}", {"second": seconds})
    r = book.report("acme")
    assert {(x["project"], x["function"]): x["charged"] for x in r["rows"]} == {("north", "f"): 0.02, ("north", "g"): 0.04, ("south", "f"): 0.06} and r["charged"] == 0.12
    assert {x["actor"]: x["charged"] for x in book.report("acme", by=("actor",))["rows"]} == {"ana": 0.08, "ben": 0.04} and book.report("other")["charged"] == 0.08
    with pytest.raises(BudgetExceededError, match="project north"):
        book.reserve("acme", "x", "0.95", project="north")
    book.reserve("acme", "x", "0.95", project="south")
    with pytest.raises(ValidationError):
        book.report("acme", by=("name; DROP TABLE jobs",))


def test_a_charge_above_the_reservation_is_kept_and_shown(book):
    book.reserve("acme", "a", "0.01")
    book.settle("acme", "a", charge="0.5")
    assert book.report("acme")["above_reservation"] == ["a"] and book.report("acme")["charged"] == 0.5


def test_receipts_are_compared_line_by_line(book, tmp_path):
    for k, charge in enumerate(("0.10", "0.20", "0.30", "0.40")):
        book.reserve("acme", f"j{k}", "1")
        book.sent("acme", f"j{k}", "prov", f"p{k}")
        book.settle("acme", f"j{k}", charge=charge)
    with pytest.raises(ValidationError, match="another job"):
        book.reserve("acme", "z", "0")
        book.sent("acme", "z", "prov", "p0")
    (tmp_path / "bill.csv").write_text("job,cost,cur\np0,0.10,USD\np1,0.25,USD\np1,-0.05,USD\np2,0.31,USD\nq9,7,USD\n", encoding="utf-8-sig")
    r = book.reconcile("prov", read_receipts(tmp_path / "bill.csv", id="job", amount="cost", currency="cur"))
    assert [x["job"] for x in r["matched"]] == ["j0", "j1"] and [x["job"] for x in r["different"]] == ["j2"] and [x["job"] for x in r["without_receipt"]] == ["j3"]
    assert r["unknown_receipts"] == [{"id": "q9", "amount": 7.0}] and not r["agrees"] and r["charged"] == 1.0
    assert book.reconcile("prov", [{"id": f"p{k}", "amount": f"0.{k + 1}", "currency": "USD"} for k in range(4)])["agrees"]
    with pytest.raises(ValidationError, match="EUR"):
        book.reconcile("prov", [{"id": "p0", "amount": "1", "currency": "EUR"}])


def test_old_bills_name_their_tariff_and_open_jobs_are_found(book):
    book.reserve("acme", "a", "1")
    assert book.job("acme", "a")["tariff"] == "t1" and book.open_jobs() == [("acme", "a")] and book.open_jobs(older_than=60) == []
    with pytest.raises(ValidationError, match="tariff t1"):
        UsageBook(book.path, tariff=Tariff("t2", {"job": "9", "second": "9"})).settle("acme", "a", {"job": 1})
    assert money(micros("2.5")) == 2.5 and len(period()) == 7 and period(0) == "1970-01"


# ------------------------------------------------------------------ signatures
b64 = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=").decode()  # noqa: E731
#: RFC 7515, appendix A.3: a token signed with ES256
RFC_KEY = {"kty": "EC", "crv": "P-256", "x": "f83OJ3D2xF1Bg8vub9tLe1gHMzV76e8Tus9uPHvRVEU", "y": "x_FEzRu9m36HLN_tue659LNpXW6pCyStikYjKIWI5a0"}
RFC_TEXT = "eyJhbGciOiJFUzI1NiJ9.eyJpc3MiOiJqb2UiLA0KICJleHAiOjEzMDA4MTkzODAsDQogImh0dHA6Ly9leGFtcGxlLmNvbS9pc19yb290Ijp0cnVlfQ"
RFC_SIGN = "DtEhU3ljbEg8L38VWAfUAqOyKAM6-Xx-F4GawxaepmXFCgfTjDxw5djxLa8ISlSApmWQxfKTUJqPP3-Kg6NU1Q"
raw = lambda t: base64.urlsafe_b64decode(t + "=" * (-len(t) % 4))  # noqa: E731


def test_es256_with_the_published_example():
    assert verify_es256(RFC_KEY, RFC_TEXT.encode(), raw(RFC_SIGN))
    s = bytearray(raw(RFC_SIGN))
    for k in (0, 31, 32, 63):
        bad = bytearray(s)
        bad[k] ^= 1
        assert not verify_es256(RFC_KEY, RFC_TEXT.encode(), bytes(bad))
    assert not verify_es256(RFC_KEY, RFC_TEXT.encode() + b".", bytes(s)) and not verify_es256(RFC_KEY, RFC_TEXT.encode(), bytes(64)) and not verify_es256(RFC_KEY, RFC_TEXT.encode(), bytes(s[:63]))
    assert not verify_es256({**RFC_KEY, "x": RFC_KEY["y"]}, RFC_TEXT.encode(), bytes(s))  # not a point of the curve


def test_the_sums_of_points_agree_with_plain_formulas():
    """The quick formulas against the textbook ones with division, also for equal and opposite points."""
    from sansqrit.identity_a39 import _G, _N, _P, _add, _double, _sum

    def plain(a, b):
        if a is None or b is None:
            return b if a is None else a
        if a[0] == b[0] and (a[1] + b[1]) % _P == 0:
            return None
        m = (3 * a[0] ** 2 - 3) * pow(2 * a[1], -1, _P) if a == b else (b[1] - a[1]) * pow(b[0] - a[0], -1, _P)
        x = (m * m - a[0] - b[0]) % _P
        return x, (m * (a[0] - x) - a[1]) % _P
    flat = lambda p: None if not p[2] else (p[0] * pow(p[2], -2, _P) % _P, p[1] * pow(p[2], -3, _P) % _P)  # noqa: E731
    table, g = [None], (*_G, 1)
    for _ in range(12):
        table.append(plain(table[-1], _G))
    for j in range(6):
        for k in range(6):
            assert flat(_sum(j, g, k, _double(g))) == table[j + 2 * k] if j + 2 * k < 13 else True
    assert flat(_sum(_N, g, 0, g)) is None and flat(_sum(_N - 1, g, 1, g)) is None and flat(_add(g, (_G[0], _P - _G[1], 1))) is None and flat(_add(g, g)) == table[2]


def _prime(n):
    """The next prime, for keys that are used in these tests only."""
    n |= 1
    while any(n % p == 0 for p in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)) or any(pow(a, n - 1, n) != 1 for a in (2, 3, 5)):
        n += 2
    return n


@pytest.fixture(scope="module")
def rsa():
    """A key pair for tests; its primes are not random, so it protects nothing."""
    p, q, e = _prime((1 << 1023) + (1 << 1022) + (1 << 1000)), _prime((1 << 1023) + (1 << 1022) + (1 << 1001)), 65537
    n, d = p * q, pow(e, -1, (p - 1) * (q - 1))

    def sign(message, hashed=None, padding=None):
        digest = bytes.fromhex("3031300d060960864801650304020105000420") + (hashed or hashlib.sha256(message).digest())
        block = padding or b"\x00\x01" + b"\xff" * (256 - len(digest) - 3) + b"\x00" + digest
        return pow(int.from_bytes(block, "big"), d, n).to_bytes(256, "big")
    return {"kty": "RSA", "kid": "k1", "alg": "RS256", "use": "sig", "n": b64(n.to_bytes(256, "big")), "e": b64(b"\x01\x00\x01")}, sign


def test_rs256_takes_only_the_one_valid_padding(rsa):
    key, sign = rsa
    good, digest = sign(b"text"), bytes.fromhex("3031300d060960864801650304020105000420") + hashlib.sha256(b"text").digest()
    assert verify_rs256(key, b"text", good) and not verify_rs256(key, b"texT", good) and not verify_rs256(key, b"text", good + b"\x00") and not verify_rs256(key, b"text", bytes(256))
    short = b"\x00\x01" + b"\xff" * 8 + b"\x00" + digest  # rest after the digest, as in known forgeries
    assert not verify_rs256(key, b"text", sign(b"", padding=short + bytes(256 - len(short))))
    n = int.from_bytes(raw(key["n"]), "big")
    assert int.from_bytes(good, "big") + n >= 1 << 2048 or not verify_rs256(key, b"text", (int.from_bytes(good, "big") + n).to_bytes(256, "big"))
    assert not verify_rs256({**key, "n": b64((n >> 1100 | 1).to_bytes(119, "big"))}, b"text", good[:119])  # far too short a key


# ------------------------------------------------------------------ tokens
NOW = 1_800_000_000.0
GROUPS = {"plan": Grant("acme", ("planner",), functions=("logistics.*",), projects=("north",)), "all": Grant("acme", ("planner",), projects=("lab",)), "adm": Grant("acme", ("admin", "auditor")), "out": Grant("other", ("planner",))}


@pytest.fixture
def issue(rsa):
    key, sign = rsa

    def make(head=None, signer=sign, **claims):
        c = {"iss": "https://login.example", "aud": "sansqrit", "sub": "u-1", "iat": NOW - 10, "exp": NOW + 600, "groups": ["plan"], **claims}
        text = f"{b64(json.dumps({'alg': 'RS256', 'kid': 'k1', **(head or {})}).encode())}.{b64(json.dumps({k: v for k, v in c.items() if v is not None}).encode())}"
        return f"{text}.{b64(signer(text.encode()))}"
    return make


@pytest.fixture
def provider(rsa):
    return IdentityProvider("https://login.example", audience="sansqrit", keys=[rsa[0]], groups=GROUPS, clock=lambda: NOW)


def test_rights_come_from_the_group_list(provider, issue):
    who = provider.verify(issue())
    assert (who.tenant, who.roles, who.scopes, who.subject) == ("acme", ("planner",), ((("logistics.*",), ("north",)),), "u-1") and who.actor.startswith("sso.") and "u-1" not in who.actor
    assert provider.verify(issue(groups=["plan", "all", "adm", "unknown"])).roles == ("admin", "auditor", "planner")
    assert provider.verify(issue(aud=["x", "sansqrit"])).actor == who.actor != provider.verify(issue(sub="u-2")).actor


@pytest.mark.parametrize("change", [
    {"iss": "https://other.example"}, {"aud": "another"}, {"aud": None}, {"exp": NOW - 61}, {"exp": None}, {"exp": "never"}, {"iat": NOW + 61}, {"iat": None}, {"nbf": NOW + 61}, {"nbf": "soon"},
    {"exp": NOW + 10 ** 6}, {"sub": None}, {"sub": 5}, {"groups": []}, {"groups": ["unknown"]}, {"groups": ["plan", "out"]}, {"groups": None}, {"groups": {"plan": 1}},
    {"head": {"alg": "none"}}, {"head": {"alg": "HS256"}}, {"head": {"alg": ["RS256"]}}, {"head": {"kid": "k2"}}, {"head": {"kid": None}}, {"head": {"alg": "ES256"}}, {"head": {"crit": ["b64"]}}, {"signer": lambda m: b""}, {"signer": lambda m: bytes(256)}])
def test_every_wrong_token_is_refused(provider, issue, change):
    with pytest.raises(SecurityError):
        provider.verify(issue(**change))


def test_unreadable_and_changed_tokens(provider, issue):
    good = issue()
    head, body, sign = good.split(".")
    other = b64(json.dumps({**json.loads(raw(body)), "groups": ["adm"]}).encode())
    for bad in ("", "a.b", good + ".x", f"{head}.{other}.{sign}", f"{head}.{body}.{sign}=", f"{head}.{body}", f"{b64(b'[]')}.{body}.{sign}", "x" * 20000, None, f"{head}.{b64(b'[' * 9000)}.{sign}"):
        with pytest.raises(SecurityError):
            provider.verify(bad)
    # the last letter has unused bits: another spelling of the same signature is not the same token
    twin = next(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_" if c != sign[-1] and raw(sign[:-1] + c) == raw(sign))
    with pytest.raises(SecurityError):
        provider.verify(f"{head}.{body}.{sign[:-1]}{twin}")


def test_an_hmac_made_with_the_public_key_is_refused(provider, issue, rsa):
    import hmac
    with pytest.raises(SecurityError):
        provider.verify(issue(head={"alg": "HS256"}, signer=lambda m: hmac.new(rsa[0]["n"].encode(), m, "sha256").digest()))


def test_scopes_of_two_groups_are_not_mixed():
    scopes = [[["logistics.*"], ["north"]], [["*"], ["lab"]]]
    assert allows(scopes, "logistics.tsp", "north") and allows(scopes, "energy.x", "lab") and not allows(scopes, "energy.x", "north") and not allows([], "a", "b")
    for bad in (lambda: Grant("acme", ("king",)), lambda: Grant("acme", ()), lambda: Grant("a b", ("planner",)), lambda: IdentityProvider("", audience="a", keys=[], groups=GROUPS)):
        with pytest.raises(ValidationError):
            bad()


class Issuer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, keys):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                s = self.server
                s.asked.append(self.path)
                if s.redirect:
                    self.send_response(302)
                    self.send_header("Location", s.redirect)
                    self.end_headers()
                    return
                d = json.dumps({"/.well-known/openid-configuration": {"issuer": s.name, "jwks_uri": f"{s.url}/keys"}, "/keys": {"keys": s.keys}}[self.path]).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(d)))
                self.end_headers()
                self.wfile.write(d)
        super().__init__(("127.0.0.1", 0), H)
        self.keys, self.asked, self.redirect, self.url = keys, [], None, f"http://127.0.0.1:{self.server_address[1]}"
        self.name = self.url
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()


def test_keys_are_loaded_changed_and_not_asked_for_all_the_time(rsa, issue):
    s = Issuer([{**rsa[0], "kid": "old"}])
    try:
        p = IdentityProvider(s.url, audience="sansqrit", keys=fetch_keys(s.url), groups=GROUPS, clock=lambda: NOW, refresh_seconds=3600)
        for _ in range(5):
            with pytest.raises(SecurityError):
                p.verify(issue(iss=s.url))
        assert len(s.asked) == 2  # unknown key names do not turn the service into a load on the issuer
        s.keys, p._asked = [rsa[0]], -float("inf")
        assert p.verify(issue(iss=s.url)).tenant == "acme" and p.verify(issue(iss=s.url)) and len(s.asked) == 4
        s.redirect = "http://127.0.0.1:1/"
        with pytest.raises(SecurityError, match="redirect"):
            fetch_keys(s.url)()
        s.redirect, s.name = None, "https://another.example"
        with pytest.raises(SecurityError, match="another issuer"):
            fetch_keys(s.url)()
        with pytest.raises(SecurityError, match="https"):
            fetch_keys("http://login.example")()
    finally:
        s.shutdown()
        s.server_close()
    p = IdentityProvider(s.url, audience="sansqrit", keys=fetch_keys(s.url, timeout=1), groups=GROUPS, clock=lambda: NOW)
    with pytest.raises(SecurityError) as info:
        p.verify(issue(iss=s.url))
    assert info.value.code == "SQ-707"


def test_a_withdrawn_key_stops_working_and_an_unreachable_issuer_is_not_a_wrong_token(rsa, issue, monkeypatch):
    clock, keys = [1000.0], [rsa[0]]

    def load():
        if keys is None:
            raise OSError("no route")
        return keys
    monkeypatch.setattr("sansqrit.identity_a39.time.monotonic", lambda: clock[0])
    p = IdentityProvider("https://login.example", audience="sansqrit", keys=load, groups=GROUPS, clock=lambda: NOW, key_seconds=900)
    token = issue()
    assert p.verify(token).tenant == "acme"
    keys = []  # the issuer withdraws the key
    clock[0] += 899
    assert p.verify(token)
    clock[0] += 2
    with pytest.raises(SecurityError) as info:
        p.verify(token)
    assert info.value.code == "SQ-705"
    keys = [rsa[0]]
    clock[0] += 61
    assert p.verify(token)
    keys = None  # and now it cannot be reached
    clock[0] += 901
    for _ in range(3):  # also when it was not asked again just now
        with pytest.raises(SecurityError, match="OSError") as info:
            p.verify(token)
        assert info.value.code == "SQ-707"
    keys = [rsa[0]]
    clock[0] += 61
    assert p.verify(token)


def test_tokens_of_an_independent_library():
    """PyJWT and cryptography make the keys and the tokens; this code only checks them."""
    jwt, ec, rsa_ = pytest.importorskip("jwt"), pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ec"), pytest.importorskip("cryptography.hazmat.primitives.asymmetric.rsa")
    for alg, private in (("RS256", rsa_.generate_private_key(65537, 2048)), ("ES256", ec.generate_private_key(ec.SECP256R1())), ("ES256", ec.generate_private_key(ec.SECP256R1()))):
        make = {"RS256": jwt.algorithms.RSAAlgorithm, "ES256": jwt.algorithms.ECAlgorithm}[alg]
        public = {**json.loads(make.to_jwk(private.public_key())), "kid": "x"}
        public.pop("key_ops", None)
        p = IdentityProvider("https://i.example", audience="sansqrit", keys=[public], groups=GROUPS, clock=lambda: NOW)
        for n in range(10):
            token = jwt.encode({"iss": "https://i.example", "aud": "sansqrit", "sub": f"u{n}", "iat": NOW, "exp": NOW + 60, "groups": ["adm"]}, private, algorithm=alg, headers={"kid": "x"})
            assert p.verify(token).subject == f"u{n}"


# ------------------------------------------------------------------ what a review of the service found
def test_a_job_that_cost_nothing_needs_no_receipt_and_a_receipt_needs_its_fields(book):
    book.reserve("acme", "a", "1")
    book.sent("acme", "a", "prov", "p1")
    book.release("acme", "a", reason="failed there")
    r = book.reconcile("prov", [])
    assert r["agrees"] and [x["job"] for x in r["free"]] == ["a"] and r["without_receipt"] == []
    assert not book.reconcile("prov", [{"id": "p1", "amount": "0.5", "currency": "USD"}])["agrees"]  # the provider asks for money after all
    for bad in ({"id": "p1", "amount": "1"}, {"id": "p1", "currency": "USD"}, {"id": "p1", "amount": "1", "cur": "USD", "x": 1}):
        with pytest.raises(ValidationError):
            book.reconcile("prov", [bad])


def test_a_slow_issuer_does_not_hold_up_people_with_a_known_key(rsa, issue):
    waiting, go, loads = threading.Event(), threading.Event(), []

    def load():
        loads.append(1)
        if len(loads) > 1:
            waiting.set()
            go.wait(20)
        return [rsa[0]]
    p = IdentityProvider("https://login.example", audience="sansqrit", keys=load, groups=GROUPS, clock=lambda: NOW, refresh_seconds=0)
    good = issue()
    assert p.verify(good)
    p._keys = [{**rsa[0], "kid": "other"}]  # now the kid of ``good`` is unknown and causes a load that hangs
    t = threading.Thread(target=lambda: p.verify(good))
    t.start()
    assert waiting.wait(20)
    p._keys = [rsa[0]]
    start = time.monotonic()
    assert p.verify(good) and time.monotonic() - start < 1
    go.set()
    t.join()


def test_a_freed_reservation_can_be_made_again_with_another_amount(book):
    book.reserve("acme", "a", "1")
    with pytest.raises(ValidationError, match="another reservation"):
        book.reserve("acme", "a", "2")
    book.release("acme", "a")
    assert book.reserve("acme", "a", "2")["reserved"] == 2 and book.reserve("acme", "a", "2")["reserved"] == 2
    with pytest.raises(ValidationError, match="another reservation"):
        book.reserve("acme", "a", "1")
