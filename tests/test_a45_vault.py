"""GL-081: secrets from a vault or the system keyring, an audit trail that replays, and security refusals."""
import json
import os
import pickle
import urllib.request
import uuid

import pytest

from sansqrit.errors import SecurityError, ValidationError, VerificationError
from sansqrit.vault_a45 import OSKeyring, SecretStore, VaultKV, verify_audit
from servers_a45 import server, until


class Memory:
    def read(self, name, version=None):
        if name == "jobs/absent":
            raise KeyError(name)
        return {"token": "VERY-SECRET-VALUE"}, 3


def test_a_value_never_shows_and_every_request_is_logged(tmp_path):
    log = tmp_path / "audit.jsonl"
    store = SecretStore(Memory(), log, actor="nightly", allow=["jobs/*"])
    secret = store.get("jobs/ibm")
    assert secret.reveal() == {"token": "VERY-SECRET-VALUE"} and secret.version == 3
    assert "VERY" not in repr(secret) + str(secret) + f"{secret}"
    with pytest.raises((SecurityError, pickle.PicklingError)):
        pickle.dumps(secret)
    with pytest.raises(SecurityError):
        store.get("admin/root")
    for name in ("../up", "jobs/../x", "", "jobs/a b", 5):
        with pytest.raises(ValidationError):
            store.get(name)
    with pytest.raises(KeyError):
        store.get("jobs/absent")
    assert "VERY" not in log.read_text(encoding="utf-8")
    replay = verify_audit(log, expected_head=store.head)
    assert replay["outcomes"] == {"read": 1, "not allowed": 1, "bad name": 5, "failed: KeyError": 1}
    assert all(e["actor"] == "nightly" for e in replay["entries"])
    again = SecretStore(Memory(), log, actor="other", allow=["jobs/*"])
    assert again.head == store.head
    again.get("jobs/ibm")
    assert len(verify_audit(log)["entries"]) == 9
    with pytest.raises(VerificationError):
        verify_audit(log, expected_head=store.head)


def test_edits_of_the_log_are_found(tmp_path):
    log = tmp_path / "audit.jsonl"
    store = SecretStore(Memory(), log, actor="a", allow=["*"])
    for name in ("one", "two", "three"):
        store.get(name)
    lines = log.read_text(encoding="utf-8").splitlines()
    for changed in (lines[1:], [lines[0], lines[2]], [lines[0].replace('"a"', '"b"'), *lines[1:]], [*lines, "junk"]):
        log.write_text("\n".join(changed) + "\n", encoding="utf-8")
        with pytest.raises(VerificationError):
            verify_audit(log)
        with pytest.raises(VerificationError):
            store.get("one")  # nothing is handed out over a damaged log
    log.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")  # shortened: only the kept head shows it
    verify_audit(log)
    with pytest.raises(VerificationError):
        verify_audit(log, expected_head=store.head)


def test_the_vault_client_refuses_unsafe_use(monkeypatch):
    monkeypatch.delenv("VAULT_TOKEN", raising=False)
    with pytest.raises(SecurityError):
        VaultKV("http://vault.example:8200", token="t")
    with pytest.raises(ValidationError):
        VaultKV("http://127.0.0.1:8200")
    with pytest.raises(ValidationError):
        VaultKV("file:///x", token="t")
    with pytest.raises(ValidationError):
        VaultKV("http://127.0.0.1:8200", token="t", mount="../sys")
    with pytest.raises(ValidationError):
        VaultKV("http://127.0.0.1:9", token="t", seconds=2).read("a")


def test_a_real_vault(tmp_path):
    url = server("SANSQRIT_VAULT")
    root = os.environ["SANSQRIT_VAULT_ROOT_TOKEN"]

    def call(path, body, method="POST"):
        request = urllib.request.Request(f"{url}/v1/{path}", data=json.dumps(body).encode(), method=method, headers={"X-Vault-Token": root})
        with urllib.request.urlopen(request, timeout=20) as r:
            return json.loads(r.read() or b"{}")

    name = "jobs/" + uuid.uuid4().hex
    until(lambda: call(f"secret/data/{name}", {"data": {"token": "first"}}))
    call(f"secret/data/{name}", {"data": {"token": "second"}})
    store = SecretStore(VaultKV(url, token=root), tmp_path / "a.jsonl", actor="ci", allow=["jobs/*"])
    assert store.get(name).reveal() == {"token": "second"} and store.get(name, version=1).reveal() == {"token": "first"}
    with pytest.raises(KeyError):
        store.get("jobs/none")
    call("sys/policies/acl/only-reports", {"policy": 'path "secret/data/reports/*" { capabilities = ["read"] }'}, "PUT")
    narrow = call("auth/token/create", {"policies": ["only-reports"], "no_default_policy": True, "ttl": "5m"})["auth"]["client_token"]
    limited = SecretStore(VaultKV(url, token=narrow), tmp_path / "b.jsonl", actor="ci-narrow", allow=["jobs/*"])
    with pytest.raises(SecurityError):
        limited.get(name)
    assert verify_audit(tmp_path / "b.jsonl")["outcomes"] == {"failed: SecurityError": 1}
    text = (tmp_path / "a.jsonl").read_text() + (tmp_path / "b.jsonl").read_text()
    assert "first" not in text and "second" not in text and narrow not in text


def test_the_system_keyring():
    server("SANSQRIT_KEYRING")  # opt in: this writes and removes one entry of the user's keyring
    keyring = pytest.importorskip("keyring")
    service = "sansqrit-test-" + uuid.uuid4().hex
    keyring.set_password(service, "api", "value-1")
    try:
        assert OSKeyring(service).read("api") == ("value-1", None)
        with pytest.raises(KeyError):
            OSKeyring(service).read("absent")
        with pytest.raises(ValidationError):
            OSKeyring(service).read("api", 1)
    finally:
        keyring.delete_password(service, "api")
