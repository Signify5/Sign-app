# Staging

The `staging` branch is published as a test copy of the site at https://signify5.github.io/Sign-app/staging/. Production stays at https://signify5.github.io/Sign-app/ and is built from `main`.

Status: the workflows are in the repository, but the `staging` branch does not exist yet, and nothing here has run on GitHub. See "Setting it up" below.

## How a push to staging is published

1. `.github/workflows/staging.yml` runs when a commit is pushed to `staging`. Its `test` job calls `.github/workflows/tests.yml`, the same tests production runs.
2. If the tests pass, its `publish` job runs `gh workflow run deploy-pages.yml --ref main -f staging_sha=<commit>`. It uses only the `GITHUB_TOKEN` with `actions: write`. Pushes made with `GITHUB_TOKEN` do not start other workflows, but a workflow dispatch does.
3. `.github/workflows/deploy-pages.yml` runs on `main`:
   - `test` runs the tests.
   - `build-staging` checks out the staging commit and builds the staging copy. It has read-only permissions, so code from the staging branch never runs in the job that holds the Pages and OIDC permissions.
   - `deploy` builds production from `main`, adds the staging copy under `web/staging/` if `build-staging` produced one, and deploys the whole site.

The `staging.yml` workflow never deploys to GitHub Pages itself. The `github-pages` environment is normally set to accept deploys only from `main`, so the deploy has to run on `main`.

A push to `main` also publishes the current head of `staging`, if it has a passing build. Its tests ran when it was pushed to `staging`, not in that run.

## Rules that protect production

- A missing `staging` branch, a failed staging build or a missing staging artifact leaves the production deploy in place. The deploy then goes out without `/staging/`. Pages replaces the whole site on every deploy, so this removes an older staging copy. That is expected.
- Deploys share the `pages` concurrency group with `cancel-in-progress: false`. A queued deploy waits; it is never cancelled part way, which could leave production on an older build.
- If the staging publish fails (for example, the dispatch is rejected), no deploy runs and the last published staging copy stays as it was.
- A manual run of **Deploy GitHub Pages** can name any commit as `staging_sha`. Only a commit that is on the `staging` branch is published under `/staging/`. Any other commit fails the staging build, so the deploy goes out without `/staging/`. Anyone who can push to `staging` can still publish a staging copy, so restrict who can push to it (branch protection is a repository setting this change did not check).

## What the staging copy does differently

The staging build is `python -m gloss_to_asl.library --from-pack --staging --web <dir>`. The changes are made by `staging_html()` in `gloss_to_asl/library.py`, and `tests/test_staging_build.py` checks them.

- Every staging page has `<meta name="robots" content="noindex, nofollow">`.
- Every staging page has a visible orange "STAGING" label above the app, and a "STAGING - " prefix in the title.
- Its URLs point at `/Sign-app/staging/`: the Open Graph tags, the schema.org block and the `og.png` image.
- It writes no `sitemap.xml` and no `404.html`. Pages serves the production `404.html` for unknown paths. The production sitemap lists only production URLs.
- It never calls a translator service. `GLOSS_API` is ignored and the page has `GLOSS_API=""`.
- It has no reports client: the collector address is never set for the staging build, so the staging page has no error or usage reporting (see `docs/analytics.md`). It still loads the same fonts and jsDelivr script as production.
- It has the same age check as production, with its own storage key (`signify-staging.access`), so the two copies do not share the answer.
- Each staging page has its own Content-Security-Policy, which differs from production only by the staging style block and the renamed storage keys.

Undoing those changes gives back the production page exactly, including the policy. `tests/test_staging_build.py` checks this.

## Shared browser storage

Production and staging are on the same origin (`https://signify5.github.io`), so they share `localStorage`. The staging copy uses its own keys, so it does not overwrite the settings of a visitor to production:

| Setting | Production key | Staging key |
| --- | --- | --- |
| Signing speed | `signify.speed` | `signify-staging.speed` |
| Cartoon or realistic style | `signify-style` | `signify-staging-style` |
| Age-check result | `signify.access` | `signify-staging.access` |

These are the only keys the site writes (see `privacy.html`), so the two copies do not overwrite each other's settings. A staging visitor's age check does not carry over to production, and the other way round.

## Staging is public

GitHub Pages sites are public. `noindex` and `robots.txt` keep search engines away, but they do not hide the staging pages. Do not put secrets or unpublished material in them.

`robots.txt` for the host root is in `_root_site/` (see `_root_site/README.md`). Crawlers only read it at the host root, so it must be published from the user site repository `Signify5/signify5.github.io`. It disallows `/Sign-app/staging/`. A crawler that obeys it does not fetch the staging pages, so it does not read their `noindex` tag. The trade-off is explained in `_root_site/README.md`.

## Promote staging to production

1. Check the staging copy at https://signify5.github.io/Sign-app/staging/ and the staging run in the Actions tab. It must be green.
2. Make `main` equal to `staging`. From a clone:

   ```bash
   git fetch origin
   git checkout main
   git merge --ff-only origin/staging
   git push origin main
   ```

   If `main` is protected, open a pull request from `staging` into `main` instead and merge it.
3. If the fast-forward merge fails, `main` has commits that `staging` does not have. Merge `main` into `staging`, wait for the staging run to go green, then promote again.
4. The push to `main` starts the production deploy. Its staging copy is the same commit, so the two copies match.
5. Keep the branches level: after promoting, merge `main` into `staging` before the next change.

To take back a bad change on staging, revert it on `staging` with a new commit and push. For production, follow `docs/rollback.md`.

## Setting it up

These steps are for the repository owner. None of them is done by the files in this change.

1. Create the branch from `main`: `git push origin main:staging`.
2. Settings, then Environments, then `github-pages`: the deployment branch rule must allow `main` and must not allow `staging`. Check this before the first staging push. It has not been checked.
3. Settings, then Actions, then General, then Workflow permissions: confirm the `publish` job can get `actions: write` for its `GITHUB_TOKEN`. This has not been checked. Check it on the first staging run.
4. Branch protection, if used: the test job is now called from `tests.yml`. If a required check is named "test", check that the name still matches after the first run on `main`.
5. The first push to `staging` will fail at the publish step until `deploy-pages.yml` on `main` has the `staging_sha` input. Merge the workflow changes to `main` first.

## What was not verified

No GitHub Actions run has been made for these workflows, and no branch has been pushed. The Python build and the browser checks were run locally. Each claim above that depends on GitHub, including the environment rule, the dispatch permission and the artifact handling, must be confirmed by a real run.
