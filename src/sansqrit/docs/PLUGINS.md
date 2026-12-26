# Plugins

A plugin adds decision functions or compiler passes without changing Sansqrit. It is an ordinary Python package with two extras.

1. An entry point in the group `sansqrit.plugins` that names a function returning
   `{"functions": [DecisionFunction, ...], "passes": [CompilerPass, ...]}`.
2. A file `sansqrit_plugin.json` in the package:

```json
{
  "schema": "sansqrit.plugin/2",
  "id": "acme.tools",
  "version": "1.0",
  "api": 1,
  "functions": ["acme.double"],
  "passes": ["acme.drop_identity"],
  "contracts": {
    "acme.double": {"inputs": {"x": 21}, "solution": 42},
    "acme.drop_identity": {"supports": ["Clifford gates", "global phase"]}
  }
}
```

## Approve and load

Sansqrit reads the file and hashes the package without importing it. A plugin loads only after someone approves that exact hash.

```python
import secrets

from sansqrit import PluginManager

key = secrets.token_bytes(32)  # keep this secret, and reuse it to check approvals later
manager = PluginManager(key)  # add unsandboxed_python=True before load; without it nothing is imported
for plugin in manager.discover():
    print(plugin["id"], plugin["digest"], plugin["problem"])
    # after reviewing the code:
    # record = manager.approve(plugin["id"], plugin["digest"], approved_by="your name")
    # manager.load(plugin["id"])
    # print(manager.conformance(plugin["id"])["conforms"])
print(manager.replay())
```

A plugin of this kind is ordinary Python with the full rights of the process, so `load` is **off by default**: it needs
`PluginManager(key, unsandboxed_python=True)`. Turn it on only for code you trust like your own. Plugins that run in a sandbox
are signed WebAssembly ones (`sansqrit.wasm_a46`).

These are refused before any plugin code runs: no approval, an approval signed with another key, any changed or added file, a
different version, an `api` number this release does not know, an id used by two packages, a name that already exists, and
another module with the same import name earlier on the path.

`conformance` runs the test case in `contracts` for every declared name. A function must return its stated solution in every mode
it lists. A pass must keep the meaning of a circuit with each construct it claims, and of 20 random Clifford circuits.

## Evidence

- Workload: wheels built in the test, installed with pip into an empty folder, and loaded in separate Python processes.
- Threshold: no refused plugin may leave a trace. Each test plugin writes a file with an environment secret when it is imported.
- Audit: `replay` recomputes the hash chain of the log. A changed, removed or reordered entry is refused. A log with its end cut
  off looks valid, so store the last hash elsewhere.
- Tests: `tests/test_a23_plugins.py`.

## Limits

An approved plugin is ordinary Python with all rights of your process. There is no sandbox for it. Approve only code you have
reviewed. Conformance shows that the stated test cases hold, not that the plugin is correct or safe.
