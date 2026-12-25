# Architecture as it is (Alpha 46)

This page describes what exists. Where it differs from the original specification, this page is right; the original
files are kept unchanged as history.

## Surfaces: what a person uses

| Surface | Status |
|---|---|
| Python library (`import sansqrit`) | the shipped product |
| `.sq` language (`sansqrit.dsl`) | shipped; checked by the editor support (`sansqrit.editor_a44`) |
| Command line (`sansqrit`) | shipped |
| Notebooks (`sansqrit.notebook_a23`) | shipped helpers; no hosted notebook service |
| Visual builder | a separate repository, `sansqrit/sansqritPy`: Node.js server and plain JavaScript with its own simulator. It is not written in Rust or WebAssembly, and its results are not those of the Python engine until the two are joined |

The specification rows AS-052 to AS-054 call the builder Rust/WASM. That was never true of the published code, and no
Rust source exists to publish.

## Layers

```mermaid
flowchart TB
  S["Surfaces: library, .sq, command line, notebooks, (builder)"]
  W["Workflows: decision functions, studies, experiments"]
  C["Compiler: passes, routing, translation, checks"]
  X["Execution: simulators, emulator, provider adapters"]
  M["Inside execution: Matrix Intelligence Core (lookup and reuse)"]
  F["Foundations, used by every layer: identity, tenants, budgets, audit, secrets, plugins, release review"]
  S --> W --> C --> X
  X --- M
  F -.- S
  F -.- W
  F -.- C
  F -.- X
```

- **Operations are not a layer of their own.** What the specification drew as "Enterprise Operations" is part of the
  foundations (`sansqrit.operations_a39`), beside identity, budgets and audit.
- **The Matrix Intelligence Core is inside the simulators**, not between compiler and orchestrator. It is a cache and
  storage optimisation (`sansqrit.matrix_engine`, `sansqrit.reuse_a35`). It is used where a measurement shows that it is
  faster than computing again, and not otherwise.

## Local mode and service mode

In local mode every call runs in the calling process: there is no gateway, no load balancer and no network. A gateway
exists only if you start the service (`sansqrit.gateway_a39`, `sansqrit.gateway_server_a39`) or the workspace
(`sansqrit.workspace_a45`).

Writing results back to a business system is off until a target is named, and then needs a request, an approval by
another person and an application that writes once (`sansqrit.governance_a25`). Export to a file first
(`sansqrit.data_io`).

## Extending

Python plugins (`sansqrit.plugins_a23`) are imported only after a signed approval of their exact files; an approved one
is ordinary Python and is **not** sandboxed. WebAssembly plugins (`sansqrit.wasm_a46`) are signed and sandboxed.

## Known gaps

- The internal job queue has no tenant column; who owns a job is recorded by the gateway.
- A matrix token (`sansqrit.store_a27`) can contain a small matrix itself. Recipe and digest tokens contain no data.
