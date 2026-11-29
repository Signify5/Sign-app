# Analytics decision

**Status: awaiting the owner's confirmation.** Nothing in this document changes the site. Until the owner decides, the site has no analytics.

## Current state (checked 2026-11-29)

- The site has no analytics, tracking or advertising code. `privacy.html` says the same ("The site has no analytics or tracking code and no advertising code").
- Checked on the live `index.html`, `privacy.html` and `terms.html`: no analytics or tracking script was found. The searched names included `gtag`, `google-analytics`, `googletagmanager`, `plausible`, `matomo`, `hotjar`, `sentry`, `clarity`, `fathom`, `umami`, `doubleclick`, `facebook`, `segment`, `mixpanel`, `posthog`, `sendBeacon` and `document.cookie`.
- The only scripts loaded are the three.js files from jsDelivr (`cdn.jsdelivr.net`).
- The site stores two settings in the browser's `localStorage` (`signify.speed` and `signify-style`). Neither is analytics.
- Apart from the browser's own speech recognition (described in `privacy.html`), the page's requests go to GitHub Pages, Google Fonts and jsDelivr. None of them is an analytics host.

## What the owner can see today without any change to the site

Anyone with push access can open Insights, then Traffic, for the repository. It shows views, unique visitors, referring sites and full clones for the past 14 days (GitHub docs: "Viewing traffic to a repository"). It needs no code on the site and does not change what visitors' browsers do.

## Options

1. **Keep no analytics (matches the current privacy page).** No change needed. Use the GitHub Traffic page for rough numbers.
2. **Add an analytics script.** This would change the site's behaviour and must be done together with: a new section in `privacy.html` and `terms.html` (both currently say there is none), an update to the "Last updated" date (`POLICY_UPDATED` in `gloss_to_asl/library.py`), and a check of what the tool stores and where (its own documentation). Any tool chosen must be free, and must not require an account or a paid plan, unless the owner decides otherwise.

The owner decides between these. Until then, option 1 applies.

## Decision record

| Date | Decision | By |
| --- | --- | --- |
| (pending) | (pending) | (owner) |
