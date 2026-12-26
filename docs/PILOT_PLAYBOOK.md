# Pilot playbook

A pilot answers one question with numbers agreed before the work starts. `sansqrit.pilot_a46.Pilot` holds the answers
and refuses to promote a pilot while anything is missing.

## Write down first (cannot be changed later)

| Item | What to record |
|---|---|
| Owner | the one person responsible; they cannot approve their own pilot |
| Data rights | whose data, what may be done with it, where it is processed, when it is deleted |
| Baseline | the metric, today's value and exactly how it was measured |
| Exit criteria | for each metric the value that must be reached (`at_least` or `at_most`) |
| Made-up data | say so; a rehearsal can never be promoted |

## During the pilot

- Measure the same way as the baseline. Keep the file that shows each value; its SHA-256 is recorded.
- Report failures and limits as they are. A criterion that is missed blocks promotion.

## Exit

- A second person promotes, with a reason: `pilot.promote(by=..., reason=...)`.
- If it is blocked, `pilot.missing()` lists why. Stop, extend with a new pilot file, or change the approach; do not
  change the terms.

## Support during a pilot

Agree a named contact on both sides, how to report a fault, and the answer time. A wrong result is handled by the
[runbook](RUNBOOK.md), section 2. No support promise exists beyond what is written into the pilot's agreement.
