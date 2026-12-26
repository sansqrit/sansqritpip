"""A39: verified closures. Tests are in tests/test_a39_*.py."""
CHANGES = {}


def add(ids, apis, note, status="available"):
    for key in ids.split():
        CHANGES[key] = (status, ["sansqrit." + a for a in apis.split()], note)


# ---- one contract for Python, REST and MCP
add("API-035", "gateway_server_a39.GatewayServer gateway_server_a39.McpTools contract_a39.mcp_tools", "113 functions over REST and as MCP tools with equal schemas and rights. The official MCP client runs them in three modes. One computer, no cloud test.")
add("V2-157", "gateway_server_a39.GatewayServer contract_a39.openapi gateway_a39.Limits", "REST with a valid OpenAPI 3.1 document. Requests that are too large, too expensive or above the budget are refused before anything is stored. Alpha; loopback or TLS.")
add("COM-019", "client_a39.Client contract_a39.breaking_changes contract_a39.openapi", "Python client and REST give the results of the library. Every build is compared with the stored first document of contract 1.0; twelve kinds of breaking changes are found.")
add("REV-031", "client_a39.Client contract_a39.openapi", "Answers match the contract; lost requests, lost answers, 429, 502 and 503 lead to one job and one charge. Tested with the service here, not with a customer system.")
add("G-13", "gateway_a39.Gateway contract_a39.decode_inputs client_a39.Client", "Same manifests, inputs and results in process and as a service; the service adds rights, limits, a queue and one process per job.")
add("G-26", "gateway_a39.Gateway operations_a39.otlp operations_a39.send_spans", "Cost and ids of stored files on every span and log line of the service; OTLP spans parsed by the official OpenTelemetry definition. Library calls keep their own events.")
# ---- people, money, places
add("GL-080", "identity_a39.IdentityProvider identity_a39.Grant gateway_a39.Gateway", "OpenID Connect tokens (RS256, ES256) with groups to roles, functions and projects; 27 kinds of wrong tokens refused, checked with PyJWT. No real identity provider was used.")
add("GL-031", "usage_a39.UsageBook service_cases_a39.service_case", "Cost per tenant, project, function and person; bills equal the traces within 0.00001 for nine jobs of three tenants, 0.03 s of bookkeeping per job. The tariff is yours.")
add("GL-028", "usage_a39.UsageBook service_cases_a39.service_case", "Cancelled jobs: free if they never ran, else by the second; processes end within 0.4 s; refunds only once and never above the charge. No refund of a real provider.")
add("GL-079", "gateway_server_a39.GatewayServer client_a39.Client", "Loopback without, private addresses only with a certificate, client certificates, host and origin checks. Tested with TLS on one computer; audit chain checked.")
add("GL-082 REV-029", "operations_a39.Residency gateway_a39.Gateway", "Jobs, plans, backups and places outside the regions of a tenant are refused and recorded. The operator states where the computer stands; that cannot be checked.")
# ---- operation
add("GL-088", "operations_a39.backup operations_a39.restore operations_a39.drill", "Copy of a running service, sealed; the drill restores it and reads every audit chain, stored file, result and account, and says how much time would be lost. One computer.")
add("GL-089", "operations_a39.service_levels operations_a39.Objective", "Availability and speed of the last days against an objective, error budget, and alerts from a long and a short window; tested with made-up histories.")
add("GL-090", "operations_a39.Releases gateway_a39.Gateway", "Active version of each function with reasons and history, rollback, replay from the audit record, and a warning when packages or the model differ from the release.")
add("REV-034", "operations_a39.Releases operations_a39.restore contract_a39.breaking_changes", "Written policy; tests open a stored folder of this release, refuse a newer format and go back by backup, and take a function version back. No support contract.")
# ---- hybrid runs
add("COM-007", "hybrid_a39.run_hybrid hybrid_a39.HybridRun hybrid_a39.QueuePlace", "Runs go on after a crash at every step, also of a killed process: no job sent or charged twice. Jobs of unknown fate stop the run. IBM only against a stand-in.")
add("GL-024", "hybrid_a39.plan_deadline hybrid_a39.seen_waits hybrid_a39.deadline_study", "Cheapest place that ends in time, from past waits: 99% in time (90% wanted) at 41% of the cost of the quickest place, on 7760 decisions with made-up waits.")
add("GL-029", "hybrid_a39.CountStore service_cases_a39.reuse_case", "Counts kept per circuit, place and calibration; only missing shots are measured. 9% cheaper in a grid search for QAOA, 1 ms per stored point. Simulated.")
add("GL-030", "hybrid_a39.Policy hybrid_a39.HybridRun service_cases_a39.failover_case", "Another place on failure within price, region and time limits: 57 of 60 jobs instead of 33 with made-up outages, paid only for results, 0.09 s per job. Simulated places.")
# ---- needs bills of a provider
add("COM-023 REV-027", "usage_a39.UsageBook usage_a39.read_receipts", "Budgets hold for parallel jobs and bills are compared line by line with a provider file, tested with made-up bills. Open: a real bill of a provider.", "partial")
