"""A job queue shared by two organisations.

One tenant cannot see, cancel or learn about another tenant's job.
"""
import sansqrit as sq
from sansqrit.errors import JobStateError

queue = sq.JobQueue("queue.db")
data = {"values": [6, 5], "weights": [3, 2], "capacity": 4}
mine = queue.submit("optimization.knapsack", data, tenant="north")
theirs = queue.submit("optimization.knapsack", data, tenant="south")

messages = []
for job in (theirs, "q_0000000000000000"):
    for action in (queue.status, queue.cancel, queue.result):
        try:
            action(job, tenant="north")
        except JobStateError as exc:
            messages.append(exc.message.replace(job, "?"))

assert mine != theirs
assert len(messages) == 6 and len(set(messages)) == 1
assert queue.status(theirs, tenant="south")["state"] == "waiting"
print(messages[0])
queue.state.close()
