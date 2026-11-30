# Analytics decision

**Status: the owner chose a self-hosted collector. It is off by default.** The site sends nothing to anyone unless the repository variable `TELEMETRY_URL` is set. Until then, the production build has no reports code and `privacy.html` says the site has no analytics.

## Current state (checked 2026-11-29)

- Without `TELEMETRY_URL`, the site has no analytics, tracking or advertising code. `privacy.html` says the same ("The site has no analytics or tracking code and no advertising code").
- Checked on the live `index.html`, `privacy.html` and `terms.html` before this change: no analytics or tracking script was found. The searched names included `gtag`, `google-analytics`, `googletagmanager`, `plausible`, `matomo`, `hotjar`, `sentry`, `clarity`, `fathom`, `umami`, `doubleclick`, `facebook`, `segment`, `mixpanel`, `posthog`, `sendBeacon` and `document.cookie`.
- The only scripts loaded are the three.js files from jsDelivr (`cdn.jsdelivr.net`).
- The site stores three items in the browser's `localStorage` (`signify.speed`, `signify-style` and `signify.access`, the result of the age check). None of them is analytics.
- Apart from the browser's own speech recognition (described in `privacy.html`), the page's requests go to GitHub Pages, Google Fonts and jsDelivr. None of them is an analytics host.

## What the owner can see without any change to the site

Anyone with push access can open Insights, then Traffic, for the repository. It shows views, unique visitors, referring sites and full clones for the past 14 days (GitHub docs: "Viewing traffic to a repository"). It needs no code on the site and does not change what visitors' browsers do.

## Options

1. **No analytics.** Leave `TELEMETRY_URL` empty. The privacy page says there are none. Use the GitHub Traffic page for rough numbers.
2. **Own collector (chosen).** A Cloudflare Worker and D1 database in `monitoring/`, set up by the owner as described in `docs/monitoring-service.md`. It is used only when `TELEMETRY_URL` is set. No third-party analytics service is involved.
3. **A third-party analytics or error service.** Not chosen. It would need its own privacy section, terms and an account, and the brief for this change asked for no third-party analytics or error product.

## What is collected when `TELEMETRY_URL` is set

Reports are sent to the collector's address (a `*.workers.dev` address on Cloudflare, or the owner's own domain if they set one). They are sent only after the visitor passes the age check, and never when Do Not Track or Global Privacy Control is on. The staging copy never sends reports.

| Kind | What is sent | What is never sent |
| --- | --- | --- |
| Page views | The event name and the page name `app` | The page address, query and any other data |
| Counts | Sentences signed, with the number of words and signs in each; microphone starts; style and speed changes (for example `toon` or `real`, a speed value) | The words, sentences, speech transcripts |
| Timings | Time to ready, sign file download time, time to the first sign, sentence to sign | Anything the visitor typed or said |
| Errors | The error kind, the script's file name, line and column, and a short message with web addresses and quoted text removed | Error text that contains the visitor's words |
| Logs | Short codes, for example that speech recognition reported a network error | Free text |

Every report also carries a random id for the page load. It is kept in the page's memory only, is not saved in the browser, and is not linked to any other visit.

The collector does not store IP addresses. Cloudflare receives each request, including the IP address, under its own policies. Reports are kept for 30 days and deleted by a scheduled job. Only the owner can read them, through a dashboard protected by a secret token that is not in the repository.

The alerting workflow (`.github/workflows/monitoring-alert.yml`) reads the collector's summary once an hour and fails when there are too many errors or a slow p99 timing. It is described in `docs/monitoring.md`.

## Decision record

| Date | Decision | By |
| --- | --- | --- |
| 2026-11-29 | Own collector (Cloudflare Worker and D1), off unless `TELEMETRY_URL` is set. No third-party analytics. | Owner (chose to build their own, per the task brief) |
