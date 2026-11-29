# Rollback

The site is deployed by `.github/workflows/deploy-pages.yml`. Every push to `main` runs the tests, then builds `web/` from that commit and deploys it to GitHub Pages. So a rollback means putting the last good code back on `main`. Do not force-push `main`. A revert is a new commit, so the history stays intact.

## 1. Confirm the problem and find the bad commit

```bash
python .github/scripts/site_check.py
git fetch origin
git log --oneline origin/main -10
```

`site_check.py` exits with 1 when a check fails, and prints which one. Pick the commit that introduced the problem (its SHA is the first column of `git log --oneline`).

## 2. Revert on main (recommended)

```bash
git checkout main
git pull --ff-only origin main
git revert --no-edit <bad-sha>
git push origin main
```

- Several bad commits in a row: revert the whole range in one command, `git revert --no-edit <oldest-bad-sha>^..<newest-bad-sha>`. Git applies the reverts in the right order itself.
- A merge commit needs the parent number: `git revert --no-edit -m 1 <merge-sha>`.
- If `git revert` stops with a conflict, fix the files, run `git add <files>` and then `git revert --continue`. To give up, run `git revert --abort`.

The push starts the "Deploy GitHub Pages" workflow. Watch it in the Actions tab, or with `gh run watch`. When it is green, check the live site:

```bash
python .github/scripts/site_check.py
```

The data file `gloss_to_asl/assets/signs.json.gz` is in git, so reverting a commit that changed it also restores the sign data. The `signs-core.bin`, `signs.bin` and `body.bin` files are rebuilt from it during the deploy.

## 3. Redeploy an earlier good run (faster, does not fix main)

Find a recent successful deploy run:

```bash
gh run list --workflow "Deploy GitHub Pages" --branch main --status success --limit 5
```

Re-run it with its run ID:

```bash
gh run rerun <run-id>
```

A re-run builds the commit that run used, so it puts that commit's site back. It does not change `main`. The next push to `main` deploys whatever `main` contains, so finish with option 2.

## 4. Stop new deploys while you investigate

In the GitHub web UI, open Actions, choose "Deploy GitHub Pages", and disable the workflow. Re-enable it the same way. Which repository role may do this has not been checked. We have not tested what happens to the live site while the workflow is disabled.

## Verification

- `python .github/scripts/site_check.py` exits with 0 when every check passes (five on the old single-file layout, six on the split layout with `signs-core.bin`).
- Open https://signify5.github.io/Sign-app/ in a private window and check the page loads.

## What was tested here

The git steps of option 2 (revert of a bad commit, push, and the result of the revert) were run against a throwaway local clone with a local bare remote. They were not run against GitHub. Options 3 and 4 use GitHub features and have not been run.
