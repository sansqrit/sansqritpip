"""A26: verified closures only. Tests are in tests/test_a26_*.py; limits are part of each note."""
CHANGES = {}


def add(ids, apis, note):
    for key in ids.split():
        CHANGES[key] = ("available", ["sansqrit." + a for a in apis.split()], note)


# ---- solving under a deadline, repair and parts
add("REV-011", "decide_a26.tournament decide_a26.Tournament", "HiGHS, CP-SAT, a diving heuristic and annealing on one problem: checked quality, time, and cost at a price you state. A proven best is named only with a proof; solvers that cannot run are listed with the reason.")
add("REV-012", "decide_a26.solve_before decide_a26.DeadlineError", "A quick method answers first and the main one replaces it if it is better in time; otherwise DeadlineError reports the failure. Solvers run in processes that are ended at the deadline.")
add("DATA-049", "decide_a26.DeadlineRouter", "Chooses solvers from their measured times and reports deadline misses and actual latency per route. It learns only from the runs of this object, on this computer.")
add("REV-015", "decide_a26.warm_start decide_a26.improve", "Cold and warm starts are run with equal effort and their quality is compared after each round. A warm start may be no better, and the report says so.")
add("REV-019", "decide_a26.repair", "Closest valid plan for whole and continuous variables, with pinned decisions; broken rules, feasibility and objective are reported before and after. Compared with enumeration on small problems.")
add("REV-020", "decide_a26.certify decide_a26.dual_bound", "Optimality is reported only if a bound closes the gap: from the solver for MILP, or from its dual prices, recomputed here for LP. Heuristics are labelled as such.")
add("COM-005", "decide_a26.decompose", "Lagrangian prices for shared rules between blocks; the joined plan is checked against all rules and the loss is bounded, or measured against the whole problem with compare=True. Linear problems.")
add("DATA-047", "decide_a26.reoptimize", "Adapts the old plan to a changed problem and compares value, time and changed decisions with a full solution. The full solution may be faster for small problems.")

# ---- getting data in
add("DATA-007", "fetch_a26.read_rest", "Paged JSON services: Retry-After, 429, 502 to 504, broken connections and overlapping pages leave no duplicates and no gaps on a local test server with injected faults. GET only.")
add("DATA-063", "fetch_a26.check_url fetch_a26.check_file fetch_a26.load_checked", "Refuses other schemes, hosts and ports and names that lead to private networks; refuses mislabelled files, archive bombs, macros, XML entities, formulas and deep JSON. Not a virus scanner.")
add("DATA-053", "fetch_a26.SecretStore fetch_a26.from_file fetch_a26.from_env", "The credential is read again at every use and once more after 401, so rotation needs no change of code. Sources are environment, files or your own function; no vault product was tested.")
add("COM-021", "fetch_a26.SecretStore fetch_a26.Secret", "Credentials show no value, cannot be copied, are removed from logs in plain, quoted, base64 and hex form, and data that holds one is refused before it is stored. No QPU account or vault product was used.")
add("COM-025 DATA-061", "fetch_a26.deployment_check fetch_a26.offline", "A reference workload (planning, circuits, simulation, export) gives recorded results without a network. CI repeats it on Linux and Windows, Python 3.10 to 3.14, with base and full installation.")
add("REV-028", "fetch_a26.offline", "Connections and look-ups to other computers raise an error and are recorded, in all threads that use Python sockets. Other processes and compiled network code need a firewall.")

# ---- running every day
LOCAL = " Local library on SQLite files."
add("DATA-045", "operate_a26.ByteQueue", "A queue bounded in bytes that lets producers wait or refuses them. 30 MB through a 1 MB queue kept measured peak memory near the budget without losing a message.")
add("DATA-027", "operate_a26.summarise_csv", "Counts, sums and limits per group of a CSV file of any length, with groups beyond a limit on disk. Measured peak memory stayed below 2 MB for a larger file. Only this kind of summary.")
add("DATA-048", "operate_a26.Trigger", "Quiet time, longest wait, least distance and runs per hour; one run at a time across processes. Events of a failed or killed run are delivered again." + LOCAL)
add("DATA-050", "operate_a26.compare_schemas operate_a26.accept_rows", "Optional new fields are accepted and reported; new units, types, defaults, limits, names and required fields count as breaking. A sender that changes meaning without any of these is not noticed.")
add("DATA-052", "operate_a26.Workflow operate_a26.Task", "Finished steps are stored and not repeated after failure or crash. An interrupted action that must not be repeated stops the run until a person says what happened." + LOCAL)
add("REV-022", "operate_a26.Workflow governance_a25.SqliteTarget", "Injected faults of a local stand-in provider and of the writer, before and after their work, leave each row once. The provider must accept a key per request. No real provider was used.")
add("DATA-059", "operate_a26.Monitor operate_a26.Rule", "Alerts above a limit after a number of checks, once, with an end; missing data also alerts. Alerts wait while the receiver is down. The receiver is a function you provide.")
add("DATA-062", "operate_a26.Monitor operate_a26.percentile", "Percentiles from the event to the decision, including waiting and failures; a percentile that needs more values than exist is not given.")
add("COM-024", "operate_a26.job_times operate_a26.Monitor", "Queue, compute, transfer, failed attempts and retry waits of real queue jobs, which add up to the whole time. Covers the local job queue, not cloud providers.")
add("REV-026", "operate_a26.SpendGate", "A price from the dated tariff table comes first; above a limit another person approves exactly this price. Orders start once and must fit the total. Names are taken as given; no paid job was run.")
add("REV-025", "operate_a26.ValueLedger", "Forecast ranges and realized values are separate entries and totals. Realized value is computed from measured costs of a finished period with the digest of its evidence; periods cannot overlap.")
add("REV-024", "operate_a26.check_claim operate_a26.require_claim", "Blocks 'faster', 'better' and 'quantum advantage' unless paired runs, a named baseline, whole times, a sign test and, for advantage, hardware, scaling and reproduction support it. It trusts the numbers entered.")

# ---- data sets, encodings and limits
add("COM-018", "datasets_a26.DatasetRegistry", "Licence, source, version, disjoint splits by group and digest; changed files are refused. Three synthetic sets are built in; public sets are added with the licence and digest you state.")
add("COM-017", "datasets_a26.TimeSeries datasets_a26.ScenarioSet", "Times with zone, units and intervals are kept through conversion, joining and storage; gaps stay visible. Weights of scenarios must add up to 1 and reach the expected result.")
add("DATA-031", "datasets_a26.choose_encoding", "Basis, angle and amplitude circuits are built, simulated and counted; other shapes and values are refused with a reason. Costs are before routing, and nothing is said about the use for learning.")
add("DATA-032", "datasets_a26.plan_job datasets_a26.JobLimits", "Qubits, two-qubit gates, depth, shots, memory and price are checked before a job starts, and all exceeded limits are named. Counts are before routing for a device.")
add("REV-032", "datasets_a26.Funnel", "Counts fixed steps after agreement, with a random number per user and the day; other text is refused, small numbers are withheld, and nothing is sent. No customers have used it.")
