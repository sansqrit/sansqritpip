"""A queue key makes repeated submissions harmless.

The same request returns the same job; a different one is refused.
"""
from sansqrit.errors import ValidationError
from sansqrit.jobs.queue_a24 import JobQueue

queue = JobQueue("queue.db")
edges = {"edges": [[0, 1], [1, 2], [2, 0]], "n_nodes": 3}
first = queue.submit("optimization.maxcut", edges, key="run-9", tenant="lab")
again = queue.submit("optimization.maxcut", edges, key="run-9", tenant="lab")

refused = []
for tenant, inputs in (("lab", {"edges": [[0, 1]], "n_nodes": 2}), ("other", edges)):
    try:
        queue.submit("optimization.maxcut", inputs, key="run-9", tenant=tenant)
    except ValidationError as exc:
        refused.append(exc.message)

assert first == again
assert len(queue.status(first)["events"]) == 1
assert len(refused) == 2 and first not in refused[1]
print(first, refused[1])
queue.state.close()
