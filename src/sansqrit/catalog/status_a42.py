"""A42: verified closures. Tests are in tests/test_a42_*.py."""
CHANGES = {}


def add(ids, apis, note, status="available"):
    for key in ids.split():
        CHANGES[key] = (status, ["sansqrit." + a for a in apis.split()], note)


add("GL-015", "proofs_a42.prove_infeasible proofs_a42.check_proof proofs_a42.prove_bound proofs_a42.objective_gap", "Proofs of no solution and of objective limits for linear and integer problems, checked with fractions. Unbounded variables or node limits give unknown. No outside certification.")
add("GL-020", "override_a42.repair_plan", "Closest feasible plan to a manual change with pins, then best objective, compared with no override; linear problems. Solves anew, no warm start; no user study.")
add("V2-146", "lessons_a42.run_lesson lessons_a42.check_answer", "Six games and lessons computed by the simulator and compared with textbook values, with stated assumptions and a command line. Ideal simulation; no classroom trial.")
add("V2-084", "distributed_a42.ShardedRun", "State vector split over 2 or 4 local processes, equal to the single-process result, exchanged bytes counted. One computer, not a network cluster; no speed gain claimed.")
add("V2-085", "distributed_a42.ShardedRun", "A killed worker is replaced and the run resumes from a checkpoint; repeated loss or a silent worker ends with an error. Local processes; the coordinator itself is restarted by hand.")
add("DATA-014", "sciformat_a42.Quantity sciformat_a42.save_quantities sciformat_a42.load_quantities", "Units, dimension names, coordinates and metadata survive NetCDF 3, NPZ and HDF5 (h5py); own unit list and schema, not CF conventions. Large integers are refused in NetCDF.")
add("GL-084", "sbom_a42.build_sbom sbom_a42.license_report sbom_a42.audit_sbom", "CycloneDX list with transitive dependencies of the installed packages, license rule and replay that finds changes. Declared metadata only; unsigned; no legal or vulnerability review.")
add("REV-003", "drafting_a42.draft_problem", "A small fixed form of English becomes a linear problem with listed assumptions; contradictions and unread lines are refused. Not a language model.")
add("REV-005", "workflow_a42.write_builder workflow_a42.run_workflow workflow_a42.export_workflow workflow_a42.replay", "A local page builds a selection workflow without code; the definition and result export and replay. One workflow type; page functions tested in Node, not by users.")
add("REV-006", "workflow_a42.sample_sandbox", "One command writes made-up data, a definition and the builder page and runs them offline in seconds.")
add("REV-007", "glossary_a42.Glossary", "Column names are mapped only when unambiguous; shared synonyms, double claims and look-alike spellings are reported for a person to decide.")
add("CMP-120", "quil_a42.to_quil quil_a42.check_quil", "Every gate of the circuit IR written as Quil, parsed by pyQuil 4 and compared by unitary with its reference simulator. No QVM or device; no conditions or resets.")
add("ME-070", "matrix_a20.encode_row matrix_a20.SparseChunkStore", "Storage format documented in MATRIX_FORMAT.md, checked by a reader written from the page against the library and SciPy. No outside implementer has used it.")
