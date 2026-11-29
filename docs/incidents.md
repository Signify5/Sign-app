# Incidents and postmortems

An incident is anything that breaks the live site or its data: a failed health check that stays failed, a bad deploy, a leaked secret, or a privacy or licence problem.

## Process

1. **Stop the damage first.** Follow `docs/rollback.md`. Fixing the cause can wait until the site works again.
2. **Keep a timeline as you go.** Note times in UTC: when it started, when it was seen, each action taken, when it was fixed.
3. **Write the postmortem within a week** of the fix, using the template below. Proposed deadline; the owner may change it.
4. **Blameless.** Describe what the system allowed, not who made the mistake.
5. **Each action item gets an owner and a due date**, and goes into an issue on the repository so it is not lost.
6. **Store it in this folder** as `docs/incidents/YYYY-MM-DD-short-name.md`. Do not include secrets, personal data or local file paths.

## Template

```markdown
# Incident: <short title>

- Date (UTC): YYYY-MM-DD
- Duration: <start> to <end> (UTC)
- Severity: <owner decides: for example, site down, wrong content, data or privacy issue>
- Detected by: <health check run / a user / the owner>
- Status: <resolved / monitoring / open>

## Summary

One paragraph: what users saw and for how long.

## Impact

Who or what was affected. Include numbers only if you measured them.

## Timeline (UTC)

- HH:MM - what happened
- HH:MM - what was done

## Root cause

What broke, and why the checks, tests or review did not catch it.

## Resolution

What fixed it (revert, re-run, data change). Link the commits and the workflow run.

## Verification

How you confirmed the fix: `python .github/scripts/site_check.py` output, a manual visit, a test run.

## What went well

## What went badly

## Action items

| Action | Owner | Due | Issue |
| --- | --- | --- | --- |
| | | | |
```

## Notes

- A failed scheduled health check is the first sign of many incidents. See `docs/monitoring.md` for how the owner is notified.
- Keep postmortems short. A page is enough for most incidents.
