# Running cost

Current estimate: **$0 a month** at the traffic this project has. Everything runs on free GitHub features for a public repository. This is an estimate from GitHub's published limits, not a bill. Check the billing page in the GitHub settings of the owning organization if anything changes.

## What the project uses

| Part | Service | Cost basis |
| --- | --- | --- |
| Website | GitHub Pages | Free. Limits below. |
| Build and deploy | GitHub Actions (`deploy-pages.yml`) | Standard GitHub-hosted runners in public repositories are free (GitHub billing docs). |
| Health check | GitHub Actions (`site-health.yml`) | Same as above. |
| Secret scan | GitHub Actions (`secret-scan.yml`) | Same as above. |
| Dependency updates | Dependabot (`dependabot.yml`) | Free for standard runners (GitHub billing docs). |
| Domain | None. The site uses `signify5.github.io`. | $0 |

The repository is public (checked on the GitHub API on 2026-11-29: `private: false`, `visibility: public`), which is what makes the Actions runners free.

## Published limits

Retrieved from GitHub's docs on 2026-11-29.

GitHub Pages (docs: "GitHub Pages limits"):

- Published site: no larger than 1 GB.
- Soft bandwidth limit: 100 GB per month.
- Deployments time out after 10 minutes.
- Soft limit of 10 builds per hour. This does not apply to sites published by a custom GitHub Actions workflow, which this project uses.
- Rate limits may apply; they return HTTP 429.
- GitHub Pages is not intended for commercial websites. This project is non-commercial (see `terms.html`).

GitHub Actions (docs: "GitHub Actions billing"):

- Standard GitHub-hosted runners: free in public repositories.
- Storage (artifacts and caches) has its own allowances, which this project's size does not reach.

## Measured: one visit

Measured on 2026-11-29 with headless Chrome 158.0.8127.37 on Windows, with the browser cache disabled, loading https://signify5.github.io/Sign-app/ and waiting for the page to finish loading.

| Resource | Bytes on the wire |
| --- | --- |
| `index.html` | 222,543 |
| `signs.bin` | 4,210,294 |
| `body.bin` | 618,078 |
| `three.min.js` (jsDelivr) | 125,535 |
| `RoomEnvironment.js` (jsDelivr) | 1,273 |
| Google Fonts CSS | 1,288 |
| 2 font files (woff2) | 62,193 |
| **Total, 10 requests** | **5,241,204** |

Notes:

- These are the bytes Chrome reported as received (compressed where the server compresses).
- The table is from the live site on that date, which still had the old single sign file (`signs.bin`). The split layout loads `signs-core.bin` (165,360 bytes in a local build) and a smaller `signs.bin` (4,044,656 bytes), about the same total. This was not measured again after the split.
- Repeat visits with a warm cache should download far less. This was not measured.
- One measurement on one machine. Real visits differ by browser, font subsets and network.

## Estimates from the measurement

- A cold visit costs about 5.2 MB of bandwidth. At 100 GB a month, that is about 19,000 cold visits a month before the soft limit applies (100,000,000,000 / 5,241,204).
- The whole deployed site (`web/`, from a local build of the current commit) is about 5.6 MB. That is about 0.6% of the 1 GB limit.
- The health check (`site-health.yml`) runs every 30 minutes. Each run downloads about 5.5 MB (`index.html`, `privacy.html`, `terms.html`, `signs-core.bin`, `signs.bin`, `body.bin`, uncompressed; about 5.51 MB in a local build of the split layout, 5.50 MB for the old single-file layout). That is 48 runs a day, about 1,440 runs a month, so about 7.9 GB a month, roughly 8% of the 100 GB soft limit. If bandwidth becomes a concern, change the cron line to hourly, which halves it.

## What would cost money

Nothing in this project needs money today. These would, if added:

- A custom domain (the domain itself is paid, depending on the registrar).
- Paid monitoring, error tracking or analytics services.
- Larger runners, private repository minutes beyond the free allowance, or storage beyond the included amounts.

If the site ever goes over the Pages soft limits, GitHub may stop serving it or email the owner with options (GitHub docs: "GitHub Pages limits"). Re-check this file then.
