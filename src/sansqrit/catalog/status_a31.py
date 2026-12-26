"""A31: verified closures only. Tests are in tests/test_a31_*.py, measurements in docs/CORE_REPORT.md."""
CHANGES = {}


def add(ids, apis, note):
    for key in ids.split():
        CHANGES[key] = ("available", ["sansqrit." + a if not a.startswith("tools/") else a for a in apis.split()], note)


# ---- core and planner
add("ME-001", "planner_a31.enter planner_a31.ENGINES planner_a31.execute", "Every engine passes one entry before it allocates a state; a test reads this from the source. All declared engines agree with full matrices on random circuits.")
add("ME-005 CG-013", "planner_a31.plan_execution planner_a31.ExecutionPlan.explain planner_a31.memory_budget", "The plan names engine, forecast bytes and the reason against every other engine. Approximation needs permission and reports a bound. The budget holds for the first allocation, not for the whole process.")
add("ME-006", "core_a31.core_mode core_a31.current_mode", "The old loop stays available with SANSQRIT_CORE=reference. The whole test suite passes with the new core, the old one and the mode that compares both.")
add("ME-049", "routes_a31.algorithm_routes", "39 library algorithms run on the new and the old core, right with both, with a maturity label that fits. This found and fixed wrong results of the 0.3 phase estimation and superdense coding.")
# ---- expressions, templates, exact numbers
add("CMP-084 MR-013", "expression_a31.ExpressionGraph expression_a31.sharing_study", "Equal expressions are one node. Dense results and single rows agree with full matrices; 500 qubits only for rows that stay small. Nodes, additions and seconds are reported, and limits raise errors.")
add("LUT-02", "exact_a31.exact_gate exact_a31.exact_state exact_a31.exactly_equal", "All gates in integers and roots of unity, for angles that are multiples of pi/256. Unitarity and norms are proved, not measured. Other angles are refused.")
add("ME-015", "template_a31.Template template_a31.TemplateRegistry", "Read-only registry with checked schema and digest. A plan refuses another version or another formula.")
add("ME-016", "template_a31.parse_formula template_a31.format_formula", "A grammar for sums of products with its own parser. 1,500 random formulas survive writing and reading; 15 kinds of invalid text are refused.")
add("ME-025", "template_a31.Template.plan", "Expansion stops at limits for terms and bytes, after a given time, and when it is cancelled. Tests cover each case.")
add("ME-063 MR-015", "widths_a31.width_row widths_a31.reconcile_widths widths_a31.catalog_footprint", "Exact integers for 1 to 500 qubits, compared with the formulas of a workbook. All gates on all places are counted and only 44 patterns stored; small widths are built completely to check the counts.")
# ---- caches and tables
add("CG-035 ME-028", "cache_a31.WorkCache cache_a31.CostModel cache_a31.admission_study", "Admission by predicted seconds and bytes, limits for values and process, dropping by tag. Saves time only with repeats, and is not faster than keeping the most recent results, with about half the stored results.")
add("MS-026", "cache_a31.SubgraphCache", "Decision diagrams kept across circuits and calls. A changed angle, order or number type never uses an old result; cold and warm runs are compared.")
add("LUT-03", "scalars_a31.ScalarTable scalars_a31.scalar_study", "A table is used only if a measurement at its creation shows that it is faster, with the time to fill it included.")
add("MS-016", "scalars_a31.zfp_pack scalars_a31.zfp_unpack scalars_a31.zfp_study", "Every bit comes back, also NaN and -0. Size and speed for each family of arrays next to zlib, which was smaller in six of seven families.")
add("LUT-06", "mkl_a31.reuse_study mkl_a31.MklPlan product_a27.FixedSide", "Compared with Intel MKL, which keeps the structure of a product too. With one fixed factor the numeric step was faster than MKL's on two of five workloads, equal on one, slower on two. MKL plans much faster.")
# ---- circuits
add("CG-010", "partition_a31.plan_partition partition_a31.amplitudes partition_a31.mean", "Circuits cut into groups and joined again, with slices when memory is short. Amplitudes and means agree with whole vectors, and with other engines on 60 qubits. Plans that do not fit are refused.")
add("ME-053", "forms_a31.explain_forms forms_a31.circuit_origin", "Lists the replacements that turn one circuit into an equal one, each checked by its matrix, up to 8 qubits. The origin is reported as unavailable when the circuit does not carry it.")
add("COM-009", "sweep_a31.Sweep sweep_a31.compiled_sweep sweep_a31.sweep_study", "Many settings of one circuit at once, prepared once and kept in a cache. Cold and warm times against single runs, all states equal.")
add("COM-013", "sweep_a31.account sweep_a31.Timing", "Adds up loading, running, shots, readout and reconstruction for a wanted precision, and checks the precision by simulation. The times of the machine are your input.")
add("COM-008", "device_a24.choose_backend", "Only backends that can run the circuit within price, queue and age of the data are accepted, each refusal with its reasons. Unknown prices fail a budget. Nothing is submitted.")
# ---- derivatives and compiled loops
add("CG-025", "qnode_a31.qnode qnode_a31.QNode.jacobian qnode_a31.QNode.report", "Python functions of circuits with exact derivatives of means, variances and probabilities, and standard errors with shots. Same values and derivatives as PennyLane to 1e-12.")
add("ADD-010", "qnode_a31.circuit_slopes qnode_a31.qnode jit_a31.jax_energy", "Derivatives through measurements, resets, conditions and a classical loop around the circuit, compared with finite differences. JAX compiles the same programs.")
add("ADD-008", "jit_a31.compile_training jit_a31.training_study", "All steps of a variational training in one compiled function. Same energies as step by step; compile, cold and warm times are reported.")
add("MR-017", "jit_a31.kernel_study", "Compiling, moving the numbers, calculating, memory and error for 64 and 32 bits against NumPy, with the number of calls after which it pays. Often it does not.")
# ---- studies and release
add("MR-004 MR-025", "study_a31.family_study study_a31.schmidt_ranks", "Eight families in all forms: forecast, measured memory and time, largest bond, error, and the reason of every failure. Bonds are compared with the smallest possible ones.")
add("MR-009", "study_a31.bond_growth", "Bonds needed at growing depth, largest tensor, and the error of cut bonds next to its bound. Exact trains are refused above a limit; cutting needs permission.")
add("MR-024", "study_a31.clifford_study", "Random Clifford circuits up to 200 qubits: means exact, shot statistics as close as a perfect sampler, build time and memory. Gates outside the family are refused by name.")
add("CMP-107", "versions_a31.version_table versions_a31.need tools/tested_versions.py", "CI installs the oldest and newest listed versions of 18 packages and runs the comparisons with both. Missing packages are named with the install command. Versions in between are not tested.")
add("MR-028 LUT-20 ME-068", "tools/core_report.py", "Measured report with a machine-readable copy; CI repeats the comparisons. It names the established work behind each part, claims nothing new, and shows slower and refused cases.")
