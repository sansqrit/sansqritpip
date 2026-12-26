import sansqrit as sq

res = sq.jobs.submit("optimization.maxcut", edges=[(0, 1), (1, 2), (2, 3), (3, 0)], idempotency_key="example-1")
job = sq.jobs.get(res.job_id)
print(job.state, [h["to_state"] for h in job.history])
print(sq.jobs.replay(res.job_id)["reproduced"])

print(sq.catalog.summary())
for row in sq.catalog.search("parameter shift"):
    print(row["id"], row["status"], row["apis"])

print(sq.quote("aws_braket", "iqm_garnet", shots=2000))
try:
    # Roadmap items that are not built refuse to run instead of returning a made-up answer.
    sq.catalog.require(sq.catalog.rows(status="not_available")[0]["id"])
except sq.FeatureNotAvailableError as exc:
    print(exc.code, exc)
