# Monitoring and alerts

## What is checked

`.github/workflows/site-health.yml` runs `.github/scripts/site_check.py` against https://signify5.github.io/Sign-app/. The script checks:

| Check | Pass condition |
| --- | --- |
| `index.html` | HTTP 200, HTML, at least 100 KB, contains `<title>Signify`, no template placeholders such as `/*LIBRARY*/` left, and has a reference with a size and a SHA-1 prefix for `signs.bin` and `body.bin` (both required) and for every other `.bin` file it names |
| `privacy.html` | HTTP 200, HTML, contains the `<h1>Privacy</h1>` heading, no placeholders |
| `terms.html` | HTTP 200, HTML, contains the `<h1>Terms of use</h1>` heading, no placeholders |
| `signs-core.bin` | Checked when `index.html` references it (the split sign pack): HTTP 200, byte size equals the size in `index.html`, SHA-1 prefix equals the one in `index.html`. A missing file fails. |
| `signs.bin` | HTTP 200, byte size equals the size in `index.html`, SHA-1 prefix equals the one in `index.html` |
| `body.bin` | Same as `signs.bin`, for the body file |

The data files are found from `index.html` itself, so a new data file the page references is checked without changing the script. The live site may still have the older two-file layout (only `signs.bin` and `body.bin`) until the first deploy of the split pack. That layout passes, because `signs-core.bin` is only checked when the page names it. A referenced file that the server does not have fails the run.

Each request is tried up to 3 times, with waits of 5 and 15 seconds, before a check fails. Requests use a `health=` query value so a cached copy is not reused.

Run it yourself at any time:

```bash
python .github/scripts/site_check.py
```

It needs only Python 3.11 or newer. Exit code 0 means every check passed; 1 means at least one failed, and the output says which.

## When it runs

- Every 30 minutes, at minute 7 and minute 37 past the hour (UTC). GitHub may start scheduled runs late when its load is high.
- On demand: Actions tab, "Site health check", "Run workflow".

## How you get told about a failure

- A failed run shows as a red X in the Actions tab, with a table in the run's summary.
- GitHub notifies the account that first created the scheduled workflow. If someone else later changes the `schedule` line, notifications go to that person instead. If the workflow is disabled and re-enabled, they go to whoever re-enabled it. (GitHub docs: "Notifications for workflow runs".)
- Whether that notification arrives as an email depends on that account's notification settings.
- Nobody else gets notified. There is no pager, SMS or chat alert. Adding one would need a third-party service or a custom step, and neither has been added.

## Things that can make the monitor go quiet

- **Schedules are disabled after 60 days with no repository activity.** In a public repository, GitHub disables scheduled workflows when no repository activity has happened for 60 days (GitHub docs: events that trigger workflows). The docs do not say whether scheduled runs count as activity, so do not rely on them to keep it on. Check the Actions tab at least once a month. If the schedule is disabled, re-enable it there.
- **GitHub outages.** The check runs on GitHub's own runners. If GitHub Actions is down, no check runs and no alert is sent.
- **The check cannot see the browser.** It checks the files and their sizes and hashes. It does not run the 3D signer, the microphone button or the page scripts.

## Cost

Standard GitHub-hosted runners are free in public repositories (GitHub billing docs). Each run downloads about 5.5 MB from the site, about 7.9 GB a month in total at this schedule. See `docs/running-cost.md`.

## Related

- `docs/rollback.md`: what to do after a failed check.
- `docs/incidents.md`: how to write up an incident.
