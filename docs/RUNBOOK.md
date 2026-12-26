# Runbook: outages, wrong science and recovery

Two kinds of incident, handled differently.

## 1. The service is down or slow

Nothing was wrong with the results. Restore service.

1. `python -m sansqrit.operations_a39` shows service levels; keep the request identifiers of failures.
2. If data is damaged or lost, restore the newest backup that passes its check into an empty folder:

```text
check_backup("backups/monday", key)        # every file against its SHA-256 and the seal
restore("backups/monday", "service", key)  # into an empty folder
```

3. Rehearse this at least monthly with `drill(folder, key)`. A drill restores into an empty folder and checks metadata,
   manifests and blobs; a backup older than a day or a restore slower than ten minutes fails it.

## 2. A result was wrong

Restarting does not help, and the service may look healthy. Act on the artifact.

1. **Stop it.** Roll the function or model back (`Releases.rollback`, `ModelRegistry.rollback`).
2. **Revoke it** by its SHA-256, so that nothing loads it again:

```text
Revocations("revoked.jsonl").add(digest, kind="model", by="your name", reason="what was wrong")
```

Loaders that are given this list refuse the artifact (`WasmHost(revocations=...)`, `model_card`, and your own code
with `Revocations.check`).

3. **Find who used it**: the audit records and result passports name the function, version and digest.
4. **Tell them** which results are affected and what is uncertain. Do not silently recompute and replace.
5. Add a test that fails on the wrong behaviour before releasing the repair.

## Limits

One computer and its backups. There is no automatic failover to another region, and nothing here contacts anyone for you.
