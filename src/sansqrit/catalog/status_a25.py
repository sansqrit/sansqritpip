"""A25: verified closures only. Tests are in tests/test_a25_*.py; limits are part of each note."""
CHANGES = {}


def add(ids, apis, note):
    for key in ids.split():
        CHANGES[key] = ("available", ["sansqrit." + a for a in apis.split()], note)


# ---- industry studies: tuned on other seeds, compared on held-out instances, with time, price, intervals and rule checks
STUDY = "industry_a25.study industry_a25.CASES"
QUBO = "QUBO by simulated annealing against {} on held-out generated instances: business measures, violations, end-to-end time, cost at a stated price, bootstrap intervals. {}Small instances, no company data, no quantum advantage claimed."


def studies(ids, baseline, extra=""):
    add(ids, STUDY, QUBO.format(baseline, extra))


studies("IND-005 IND-006 IND-025 IND-035 IND-037 IND-040 IND-044 IND-052 IND-054 IND-061 IND-062 IND-066 IND-068 IND-071 IND-072 IND-074 IND-078 IND-086 IND-092 IND-097 IND-098 IND-105 IND-106",
        "a MILP solved with HiGHS")
studies("IND-022 IND-050 IND-058 IND-070 IND-091 IND-095 IND-107", "CP-SAT")
studies("IND-051 IND-088 IND-093", "OR-Tools routing")
studies("IND-041", "graph optimization (shortest paths over repaired sets)")
studies("IND-075", "min-cost flow")
studies("IND-076", "graph colouring (DSATUR with local search)", "The colouring baseline is a heuristic, not an optimum. ")
studies("IND-048 IND-089", "an LP with continuous amounts", "The QUBO chooses from discrete amounts. ")
studies("IND-090", "a MILP with continuous amounts", "The hybrid method chooses from discrete amounts. ")
studies("IND-031 IND-046", "a MINLP solved by enumeration with a convex program for each choice", "Hybrid method: the QUBO makes the discrete choices. ")
add("IND-100", STUDY, "Classical search for the order of the migration against CP-SAT on held-out generated instances: risk, cost, violations, time, price, intervals. No quantum method is involved.")

# ---- tenants, approval, audit and retention
LOCAL = " Local library on one SQLite file; not a server or an identity provider."
add("DATA-054 COM-020 GL-085", "governance_a25.Workspace governance_a25.Session", "Every call goes through a signed-in session bound to one tenant. Reading, approving, applying and reusing results across tenants is refused, and equal inputs have different digests." + LOCAL)
add("DATA-056 REV-010 GL-087", "governance_a25.Session governance_a25.SqliteTarget", "Reviewer inbox with roles and reasons; nobody decides on their own request. Nothing is written before a signed approval of exactly these rows; states or entries edited in the file are refused." + LOCAL)
add("DATA-058", "governance_a25.SqliteTarget governance_a25.FileTarget", "Rows and receipt are written in one transaction. A crash before or after the write followed by retries leaves each row once. Other targets must keep the same promise.")
add("DATA-055", "governance_a25.Session", "Signed, chained entries give actor, function version, solver, digests, decisions and writeback of a run; replay repeats it and compares. Changed, removed and cut-off entries are found." + LOCAL)
add("DATA-026", "governance_a25.RedactingFilter governance_a25.Session", "Named fields and credentials are removed from log messages, arguments and errors; the audit record holds digests only. Tested with planted values. A restricted value in free text without its field name is not recognised.")
add("DATA-060", "governance_a25.Session", "Expired data is refused at once; purge deletes inputs, results, files and requests of the tenant, and the bytes are gone from the database file. Backups, disks that keep old blocks and rows already written to targets are not covered.")
add("COM-026", "governance_a25.Session governance_a25.Workspace", "Deletion, minimisation (keep, pseudonymise, drop) and role checks are tested, also after rights are removed. Pseudonyms are not anonymous data, and this is no legal assessment.")
add("COM-030", "governance_a25.Session governance_a25.HIGH_STAKES", "Results of listed high-stakes functions cannot be written before a second person approved a review of purpose, data, validation, limits and monitoring for that version. The list can be changed; the content of a review is judged by people.")
