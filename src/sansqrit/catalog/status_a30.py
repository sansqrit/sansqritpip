"""A30: verified closures only. Tests are in tests/test_a30_*.py, the comparison of compilers in docs/COMPILER_BOARD.md."""
CHANGES = {}


def add(ids, apis, note):
    for key in ids.split():
        CHANGES[key] = ("available", ["sansqrit." + a if not a.startswith("tools/") else a for a in apis.split()], note)


# ---- rules and passes
add("CMP-069", "rewrite_a30.rewrite rewrite_a30.catalogue rewrite_a30.Rule", "90 rules, each proved when loaded, phase included. They match through gates that commute and keep parameters free. Tests cover matches, near misses, measurements and conditions.")
add("LUT-07", "rewrite_a30.normal_form rewrite_a30.form_key", "One order and spelling for circuits that differ only in the order of commuting gates. Same matrix as the original. Two circuits that are equal for deeper reasons can keep different keys.")
add("CG-032", "rewrite_a30.rewrite pipeline_a30.expected_loss pipeline_a30.PassChooser.study", "Rewriting checked against full matrices on seeded circuits. The study reports expected loss from device error rates, two-qubit gates and compile time for each sequence of passes.")
add("CG-003", "pipeline_a30.AnalysisManager pipeline_a30.Analysis pipeline_a30.run_passes", "Typed analyses are kept until a pass changes the program. Circles, wrong types and lost instructions raise an error, and check=True recomputes what a pass promised to keep.")
add("CG-002", "pipeline_a30.PassChooser pipeline_a30.PassChooser.study", "A linear rule learned from compiled examples. On new circuits and devices: 14 to 18 % less expected loss than the default, about the same as the best fixed sequence, a fifth of the time of trying all.")
add("CMP-008", "pipeline_a30.compile_source pipeline_a30.SourceArtifact.where", "Every output instruction leads to its line in the .sq program, through all passes. Removed lines carry a reason, and errors name the line. Swaps added by routing are marked as such.")
# ---- the shape of a circuit
add("CMP-073", "shape_a30.pack_support shape_a30.train_in_order shape_a30.structure_study", "Against the general compiler: adders 16 instead of 65,536 amplitudes, chains bond 4 instead of 256 or more. The search circuits keep their peak and only the work falls. All states are equal.")
add("CMP-083", "shape_a30.pauli_circuit shape_a30.ansatz_compile", "Three hardware ansatz types and UCCSD against the unoptimized reference, overlap 1 within 1e-9. UCCSD needs 23 instead of 64 two-qubit gates for 4 modes and 59 instead of 272 for 6.")
# ---- looking into the compiler
add("CMP-148", "report_a30.explain_page report_a30.report_document", "One page without scripts that contains the compiled artifact and its digest. Tests count gates again from the exported text and with Qiskit. A changed page is refused.")
add("CMP-147", "service_a30.CompileServer service_a30.CompileService", "HTTP on this computer only, with a token. Tested with real processes: cancelling waiting and running jobs, bad input with source lines, versions that never change, restarts and damaged files.")
add("CMP-015", "report_a30.canvas_source service_a30.CompileServer", "Circuit editor in the browser, served by the compile service. The same edits give the same circuit and result as the written program. The editor's logic is tested in Node.js.")
add("CG-024", "metrics_a30.MetricLog metrics_a30.MetricWriter", "Numbered events without gaps, also after a killed process. Slow readers thin out gauges, which are counted, and hold back counters. Cancelling, takeover and separate tenants are tested.")
add("CMP-144", "board_a30.correctness_board board_a30.board_table tools/compiler_board.py", "Every compiler on every circuit, checked for all inputs and measurement results. Wrong, refused and unchecked results stay in the table. There is no total score and no average speed.")
add("CMP-152", "tools/reproducible_build.py", "Two builds with pinned tools are equal to the last byte, and CI compares every packed file with recorded hashes. Reasons for differences are documented. The archives are not signed: that needs the owner's key.")
