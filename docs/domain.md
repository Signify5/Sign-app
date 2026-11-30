# Custom domain and SSL

## Decision

On 29 November 2026 the owner decided not to use a custom domain. The site stays on GitHub Pages at https://signify5.github.io/Sign-app/ and is served over HTTPS.

| Date | Decision | By |
| --- | --- | --- |
| 2026-11-29 | No custom domain. The site stays on github.io over HTTPS. | Owner |

## What this means

- No domain is bought, and no DNS records are set.
- No `CNAME` file is added to the deployed site, so GitHub Pages keeps the default address.
- The site's own URLs (the Open Graph tags, the sitemap, the staging robots file and `SITE_URL` in `gloss_to_asl/library.py`) all use `https://signify5.github.io/Sign-app/`.

If a custom domain is wanted later, these places must change together: `SITE_URL` in `gloss_to_asl/library.py`, the URLs in `gloss_to_asl/assets/hand/site_tpl.html`, the sitemap and 404 page written by the build, `_root_site/robots.txt`, the site check in `.github/scripts/site_check.py`, and this file.
