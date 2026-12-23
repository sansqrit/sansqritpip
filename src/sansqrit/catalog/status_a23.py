"""A23: verified closures only. Tests are in tests/test_a23_*.py; limits are part of each note."""
CHANGES = {}


def add(ids, apis, note):
    for key in ids.split():
        CHANGES[key] = ("available", ["sansqrit." + a if a[0] != "/" else a[1:] for a in apis.split()], note)


# ---- plugins
P = "plugins_a23.PluginManager"
add("API-038", f"{P}.load {P}.approve", "An unapproved, changed or forged plugin is never imported: installed test wheels that write an environment secret on import leave no trace. An approved plugin is ordinary Python and is not sandboxed.")
add("GL-083", f"{P}.approve {P}.replay", "HMAC-signed approval of one exact file digest, and a hash-chained log that is replayed and refuses edited, removed or reordered entries. Workload, threshold and evidence are in docs/PLUGINS.md. A cut-off end needs the last hash kept elsewhere.")
add("API-005", f"{P}.discover", "Entry points in the group sansqrit.plugins; duplicate ids, wrong versions and unknown API numbers are refused without importing the package.")
add("API-036", f"{P}.load registry.DecisionFunction", "A function from an installed third-party wheel appears in search, describe and run without changing the core.")
add("CMP-026", f"{P}.load compiler_passes.PassManager", "A compiler pass from an installed third-party wheel runs in the pass manager without changing the core.")
add("CMP-151 COM-034", f"{P}.conformance", "Runs the contract a plugin ships for each function and pass. A sample wheel conforms; wrong answers, invented constructs, passes that change a circuit and missing contracts do not. Conformance covers the stated cases, not general correctness.")

# ---- compiler and languages
add("CMP-004 ADD-009", "controlflow_a23.compile_program controlflow_a23.interpret controlflow_a23.FlowGraph", "Programs with if, bounded while and counted for on measured bits compile to a block graph that agrees with a separate exact interpreter, on fixtures and random programs, with and without routing; Qiskit Aer agrees on the exported programs. No break, continue or arithmetic on classical bits.")
add("CMP-150", "formats_a23.format_support", "docs/FORMATS.md: a runnable example for each stable format and a table of supported and refused constructs. Tests try every cell of the table with the real exporters and readers.")
add("V2-150", "braket_a23.run_braket", "End-to-end run on the Braket local simulator. A cloud device is refused until the call is repeated with a ticket for exactly that circuit, device and shot count; the smoke test with credentials is a separate test that is off by default. The cloud path has run against a stand-in only, never against AWS.")

# ---- documentation and notebooks
add("V2-183", "/tools/check_docs.py /tools/build_api_index.py", "Every snippet, command and link of the current documents is run or requested in CI, version statements are compared with the package, and an index lists every public function. Snippets for a missing GPU are reported as not run.")
add("COM-033 V2-182", "/tools/run_demos.py", "Eight starter notebooks and the example scripts run from a clean environment in new kernels. Each result states what was executed and its classical reference. All data are generated.")
add("V2-185", "notebook_a23.explore quantum.CircuitIR._repr_svg_", "Moving a slider binds the circuit and runs it again; a circuit above the qubit or gate limit is refused before the run. Exact simulation up to 20 qubits.")

# ---- instances and performance
add("COM-016", "instances_a23.load_instance", "TSPLIB95, Solomon, G-set and OR-Library files. Unknown keywords are refused, evaluate checks every constraint and solve refuses constraints its solver cannot respect. Published optima of burma14, ulysses16, P-n16-k8 and ft06 are reproduced.")
add("V2-168 API-043 CMP-143", "/tools/performance_gate.py", "The released version and the working tree run in turn on the same machine, compiler targets included. A slowdown counts only if median and fastest time both exceed the limit in two measurements; different answers are not compared; accepted slowdowns need a named approval. The limit is an option.")
