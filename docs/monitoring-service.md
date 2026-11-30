# Setting up the usage and error collector

This guide is for the owner. It turns on the site's own usage and error reports, which go to a small Cloudflare Worker with a D1 database. The code is in `monitoring/`. Nothing here is turned on by the code alone: until you do the steps below, the production site has no reports client and says so on its privacy page.

Nothing in this guide was run against a real Cloudflare account. The local tests use a SQLite stand-in for D1 (see `tests/monitoring/`). Check the current Cloudflare free-plan limits before you rely on them, because they can change.

## What you will have when it is done

- A Worker at `https://signify-telemetry.<your-subdomain>.workers.dev` that accepts reports only from `https://signify5.github.io`.
- A D1 database named `signify-telemetry` that keeps reports for 30 days. A daily scheduled job deletes older rows.
- A dashboard at `https://signify-telemetry.<your-subdomain>.workers.dev/dashboard`, locked by a secret token.
- An hourly GitHub Actions check that fails when there are more than 25 errors in 24 hours, or a p99 timing above 15 seconds. The limits can be changed (step 9).

## Before you start

- A Cloudflare account (free plan). Creating it is your decision and your account. Do not share the token.
- Node.js 20 or newer on your computer. The steps use `npx wrangler`, Cloudflare's command-line tool. It is downloaded by `npx` when you first run it. It is not added to this repository.
- Push access to the GitHub repository, to set variables and secrets.

Run every command below from the `monitoring/` folder unless a step says otherwise.

## 1. Log in to Cloudflare

```bash
cd monitoring
npx wrangler login
```

A browser window opens. Approve the login.

## 2. Create the D1 database

```bash
npx wrangler d1 create signify-telemetry
```

The output ends with a `database_id` line, for example `database_id = "1234abcd-..."`. Copy that id.

Open `monitoring/wrangler.toml` and replace `REPLACE-WITH-YOUR-D1-DATABASE-ID` with your id. Keep the quotes.

## 3. Create the tables

```bash
npx wrangler d1 execute signify-telemetry --remote --file=schema.sql
```

This creates the `events`, `rate_windows` and `daily_rows` tables. Every statement in the file is idempotent, so running it again is harmless. Run it before step 5 whenever the schema has changed. The Worker writes to `daily_rows`, so a Worker deployed on an older schema answers reports with `500` (the site drops them, and nothing else breaks).

## 4. Choose the dashboard token

Make a long random token (at least 16 characters; 64 hex characters is typical). The dashboard login has no attempt limit, so a short or guessable token is the real risk. Do not put it in the repository, in a URL or in a chat. The simplest way is a password manager's generator, or:

```bash
openssl rand -hex 32
```

Keep the value. You will enter it in step 6 and in step 8.

## 5. Deploy the Worker

```bash
npx wrangler deploy
```

The output shows the Worker's address, for example `https://signify-telemetry.<your-subdomain>.workers.dev`. Copy it, without a trailing slash.

## 6. Set the dashboard token on the Worker

```bash
npx wrangler secret put DASHBOARD_TOKEN
```

Paste the token from step 4 when asked. The token is stored by Cloudflare as a secret. It is not in `wrangler.toml` and not in the repository. If the dashboard still shows `503` a minute later, run `npx wrangler deploy` again.

## 7. Check the Worker

Open `https://<worker address>/dashboard` in a browser. The page asks for the token. Enter it. You should see zero counts and no errors.

Without the token, `https://<worker address>/api/summary` returns `401`. That is expected.

## 8. Tell GitHub where the collector is

In the GitHub repository go to **Settings, Secrets and variables, Actions**.

1. On the **Variables** tab, add a repository variable named `TELEMETRY_URL` with the Worker address from step 5 (no trailing slash, and `https`). The next production deploy puts the reports client into the site. The hourly alert refuses any address that is not `https` (plain `http` is allowed only for localhost), so the token never travels in clear text.
2. On the **Secrets** tab, add a repository secret named `MONITOR_TOKEN` with the same token from step 4. The hourly alert uses it to read the dashboard summary.

Optional variables for the alert (the defaults are used when they are not set):

- `MAX_ERRORS_24H`: fail when the last 24 hours have more errors than this (default `25`).
- `MAX_P99_MS`: fail when a timing's 99th percentile is above this many milliseconds (default `15000`).

## 9. Deploy the site

Run **Actions, Deploy GitHub Pages, Run workflow** on `main`, or push to `main`. The production build reads `TELEMETRY_URL`. The staging copy never gets it.

## 10. Check the whole path

1. Open the live site, pass the age check, and sign a sentence.
2. Wait a few minutes, then open the dashboard. Page views and sentence counts should appear.
3. Open the privacy page. The section "Usage and error reports" should show your collector address.
4. In **Actions**, run **Monitoring alert** by hand. It should print `within the limits`.

If step 4 says `TELEMETRY_URL is not set`, the variable is missing or misspelled. If it says `MONITOR_TOKEN secret is not set`, add the secret. If it says `HTTP 401`, the secret and the Worker token differ.

## Rotating the token

Make a new token, run `npx wrangler secret put DASHBOARD_TOKEN` in `monitoring/`, then update the `MONITOR_TOKEN` secret in GitHub. Both must match.

## Turning it off

Delete the `TELEMETRY_URL` variable and run the production deploy again. The next site has no reports client and the privacy page says there are no analytics. You can also delete the Worker in the Cloudflare dashboard.

## What the collector stores

Only what the site sends (see the privacy page, "Usage and error reports"). Each report row has a time, a kind, a name, a number or a short message, and a random id for the page load. The collector does not store IP addresses. Cloudflare still receives each request, including the IP address, under its own policies.

Rows are deleted 30 days after they arrive, by the scheduled job at 03:17 UTC each day. The rate-limit counters (one number per minute, no addresses) are removed by the same job, after 30 days.

## Limits to check

- Cloudflare Workers free plan: daily request limit and CPU time per request. Check the current numbers on Cloudflare's pricing and limits pages.
- D1 free plan: daily row reads and writes, and storage size. Check the current numbers in the D1 documentation.
- The Worker has a global limit of 600 report batches per minute (`RATE_PER_MINUTE` in `wrangler.toml`). When it is hit, the collector answers `429` and the site drops those reports silently. A batch that is malformed, or one that is refused for size or origin, uses none of the minute's budget and is never stored.
- The Worker has a global daily cap of 20000 stored event rows per UTC day (`DAILY_ROW_CAP` in `wrangler.toml`). When it is reached, the collector answers `429` until the next UTC day. The cap keeps the day's D1 writes low. The count is checked before each write, so two requests that arrive at the same moment can go a little past the cap.
- The dashboard and the alert read at most 10000 timing rows per request (the newest ones). When more exist, the dashboard says so. A 30-day window reads every row of that window, which uses more of the D1 daily read allowance. The hourly alert reads one day.
- A page sends at most 20 events per request, and each request body is capped at 16 KB.
- The origin check is a browser check, not a login. Anyone who sends a request with the site's origin header can add rows (up to the caps above). The dashboard shows them as reports, not as facts.

These limits have not been measured against a live account.

## Checking the dashboard in a browser

`node tests/monitoring/dashboard_browser.js` runs the real Worker code and a SQLite database, fills the database with hostile text (scripts, image handlers, markup in messages), and opens the dashboard in headless Chrome. It checks that the text shows as plain text, that no element is created from it, that the page's Content-Security-Policy reports no violations, and that the token stays out of the URL, storage and page. It runs in the CI test workflow.

## If something goes wrong

- The site never breaks because of the collector. If the Worker is down, blocked or slow, the page keeps working and the reports are dropped.
- If the dashboard shows `503`, the `DASHBOARD_TOKEN` secret is not set on the Worker (step 6).
- If the dashboard shows no data after a deploy, check that the production build has `TELEMETRY_URL`: open the site's `privacy.html` and look for "Usage and error reports".
