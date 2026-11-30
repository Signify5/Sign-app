# Host root files for Signify5.github.io

These files belong in the root of the user site repository `Signify5/signify5.github.io`, which GitHub Pages serves at `https://signify5.github.io/`. Crawlers only read `robots.txt` at the host root, so it cannot live in the project site `Signify5/Sign-app`.

Files:

- `robots.txt`: lets crawlers read the app, blocks `/Sign-app/staging/`, and names the production sitemap.
- `index.html`: a minimal page that links to the app.
- `.nojekyll`: turns off Jekyll processing, so files are served as written.

Published on 2026-11-29 as https://github.com/Signify5/signify5.github.io. To change the live files, copy them to that repository root and push to `main`. Then check `https://signify5.github.io/robots.txt`.

Trade-off: the staging pages also carry `<meta name="robots" content="noindex">`, but a crawler that obeys `robots.txt` does not fetch `/Sign-app/staging/`, so it never reads that tag. A staging URL that other sites link to could still appear in search results without a page snippet. To make the `noindex` tag the thing that keeps staging out of search, remove the `Disallow` line. Neither setting hides the staging pages: they are public.
