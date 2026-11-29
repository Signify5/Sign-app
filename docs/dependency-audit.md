# Dependency audit

Last run: 2026-11-29.

## What was checked

- Every package in `requirements.txt`, at its minimum version (the floor), and at the latest version on PyPI, against the OSV database (`https://api.osv.dev/v1/query`, ecosystem PyPI).
- The floors that had advisories were raised past the fixed versions in the advisories.
- The raised versions were checked on PyPI: they exist, are not yanked, and declare support for Python 3.11 and 3.14. A `pip download --only-binary=:all: --python-version` check for 3.11 and 3.14 also succeeded. Nothing was installed into any virtual environment.

## Findings and actions

| Package | Old floor | Advisories at the old floor | New floor | Advisories at the new floor |
| --- | --- | --- | --- | --- |
| requests | 2.31 | 6 (GHSA-9hjg-9r4m-mvj7 / CVE-2024-47081, GHSA-9wx4-h78v-vm56 / CVE-2024-35195, GHSA-gc5v-m9x4-r6x2 / CVE-2026-25645, and the matching PYSEC IDs) | 2.33.0 | none |
| pytest | 8.0 | 2 (GHSA-6w46-j5rx-g56g / CVE-2025-71176, and the matching PYSEC ID) | 9.0.3 | none |

Fixed versions from OSV: requests needs 2.32.4 or later for CVE-2024-47081, 2.32.0 or later for CVE-2024-35195, and 2.33.0 or later for CVE-2026-25645. pytest needs 9.0.3 or later for CVE-2025-71176.

The floors are now `requests>=2.33.0` and `pytest>=9.0.3`. Other floors had no advisories in OSV, at the floor or at the latest version: PySide6, sounddevice, numpy, soundfile, silero-vad, vosk, spacy, mediapipe, opencv-python, scipy, pip-system-certs.

Latest versions seen on PyPI (for information only, not pinned): requests 2.34.2 (no advisories), pytest 9.2.0 (no advisories).

Python support of the raised versions (from PyPI):

- requests 2.33.0: `requires_python >=3.10`, classifiers for 3.11 and 3.14.
- pytest 9.0.3: `requires_python >=3.10`, classifiers for 3.11 and 3.14.

## Not covered

- Transitive dependencies (packages that our packages depend on) were not checked. The check covers only the direct entries in `requirements.txt`.
- `en_core_web_sm` is installed from a GitHub release URL, not from PyPI, and was not checked.
- The CI workflow installs `numpy` and `scipy` with no version pins. Those are not in `requirements.txt`.
- `pip-audit` was not run. It is not installed, and installing tools was out of scope. The OSV API was queried directly.
- Advisories are only as current as OSV's database on the day of the run.

## Automation

`.github/dependabot.yml` opens weekly update pull requests for the `pip` ecosystem (`requirements.txt`) and for the `github-actions` ecosystem (the pinned actions in `.github/workflows/`). It does not run a vulnerability audit by itself; Dependabot's security alerts are a separate GitHub feature that the owner can check in the repository settings.

## How to repeat the check

For each package, query OSV with the version you want to check:

```bash
curl -s -X POST https://api.osv.dev/v1/query \
  -H "Content-Type: application/json" \
  -d '{"package":{"name":"requests","ecosystem":"PyPI"},"version":"2.33.0"}'
```

An empty `{}` response means OSV has no advisories for that version.
