"""Cancelling a waiting job in the queue and reading its history.

A cancelled job cannot be cancelled or requeued, and has no result.
"""
from sansqrit.errors import JobStateError, ValidationError
from sansqrit.jobs.queue_a24 import JobQueue

queue = JobQueue("queue.db")
job = queue.submit("optimization.linear_program", {"c": [1], "b_ub": [2], "A_ub": [[1]]},
                   max_attempts=5, backoff=2.0, timeout=30)
queue.cancel(job)
status = queue.status(job)

refused = 0
for action in (queue.cancel, queue.requeue, queue.result):
    try:
        action(job)
    except JobStateError:
        refused += 1
try:
    queue.submit("optimization.linear_program", {"c": [1]}, max_attempts=0)
except ValidationError:
    refused += 1

assert status["state"] == "cancelled" and status["attempts"] == 0
assert status["max_attempts"] == 5
assert [e["event"] for e in status["events"]] == ["submitted", "cancelled"]
assert refused == 4 and queue.dead_letters() == []
print([e["event"] for e in status["events"]])
queue.state.close()
