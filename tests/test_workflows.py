"""Checks on the GitHub Actions workflows that publish the site (production and staging).

These guard the rules in docs/staging.md: only main deploys to the github-pages environment, the staging path
only starts that deploy, and a failed staging build never stops production. Needs PyYAML. It is skipped when
PyYAML is not installed (CI installs only numpy and scipy).
"""
from __future__ import annotations

import unittest
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - depends on the environment
    yaml = None

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO / ".github" / "workflows"


def _load(name: str) -> dict:
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    return data


def _triggers(doc: dict) -> dict:
    # PyYAML reads the bare key "on" as the boolean True.
    return doc.get("on", doc.get(True))


@unittest.skipIf(yaml is None, "PyYAML is not installed")
class WorkflowRuleTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.deploy = _load("deploy-pages.yml")
        cls.staging = _load("staging.yml")
        cls.tests = _load("tests.yml")

    def test_production_deploys_only_from_main(self):
        self.assertEqual(_triggers(self.deploy)["push"]["branches"], ["main"])
        self.assertEqual(self.deploy["jobs"]["deploy"]["environment"]["name"], "github-pages")

    def test_deploy_waits_for_the_tests_and_is_not_cancelled_by_staging(self):
        deploy = self.deploy["jobs"]["deploy"]
        self.assertIn("test", deploy["needs"])
        self.assertFalse(deploy["concurrency"]["cancel-in-progress"])
        self.assertEqual(deploy["concurrency"]["group"], "pages")
        self.assertIn("!cancelled()", deploy["if"])
        self.assertIn("needs.test.result == 'success'", deploy["if"])

    def test_staging_build_is_a_separate_job_with_read_only_permissions(self):
        build = self.deploy["jobs"]["build-staging"]
        self.assertEqual(build["permissions"], {"contents": "read"})
        self.assertIn("build-staging", self.deploy["jobs"]["deploy"]["needs"])

    def test_deploy_job_does_not_run_staging_code(self):
        # The deploy job holds pages and id-token write; it only downloads the staging artifact.
        steps = self.deploy["jobs"]["deploy"]["steps"]
        text = repr(steps)
        self.assertIn("download-artifact", text)
        self.assertNotIn("staging-src", text)
        self.assertNotIn("gloss_to_asl.library --from-pack --staging", text)

    def test_staging_build_failure_is_not_fatal(self):
        # A missing staging branch fails at checkout; that step must not fail the job.
        checkout = [s for s in self.deploy["jobs"]["build-staging"]["steps"] if s.get("id") == "checkout"]
        self.assertEqual(len(checkout), 1)
        self.assertTrue(checkout[0].get("continue-on-error"))
        # A missing or partial staging artifact must not fail the deploy, and a partial copy is removed.
        download = [s for s in self.deploy["jobs"]["deploy"]["steps"] if s.get("id") == "staging"]
        self.assertEqual(len(download), 1)
        self.assertTrue(download[0].get("continue-on-error"))
        cleanup = [s for s in self.deploy["jobs"]["deploy"]["steps"] if "rm -rf web/staging" in s.get("run", "")]
        self.assertEqual(len(cleanup), 1)

    def test_staging_workflow_runs_only_on_the_staging_branch(self):
        self.assertEqual(_triggers(self.staging)["push"]["branches"], ["staging"])
        self.assertIn("test", self.staging["jobs"])
        self.assertEqual(self.staging["jobs"]["test"]["uses"], "./.github/workflows/tests.yml")

    def test_staging_workflow_never_deploys_to_pages_itself(self):
        for name, job in self.staging["jobs"].items():
            self.assertNotIn("environment", job, name)
            for step in job.get("steps", []):
                self.assertNotIn("deploy-pages", str(step.get("uses", "")), name)
                self.assertNotIn("upload-pages-artifact", str(step.get("uses", "")), name)

    def test_staging_publish_has_only_the_permission_it_needs(self):
        publish = self.staging["jobs"]["publish"]
        self.assertEqual(publish["permissions"], {"actions": "write", "contents": "read"})
        self.assertIn("test", publish["needs"])
        self.assertIn("refs/heads/staging", publish["if"])
        dispatch = [s for s in publish["steps"] if "gh workflow run" in s.get("run", "")]
        self.assertEqual(len(dispatch), 1)
        self.assertIn("--ref main", dispatch[0]["run"])
        self.assertIn("staging_sha=", dispatch[0]["run"])

    def test_tests_are_reusable_and_shared(self):
        self.assertIn("workflow_call", _triggers(self.tests))
        self.assertEqual(self.deploy["jobs"]["test"]["uses"], "./.github/workflows/tests.yml")

    def test_staging_sha_input_is_a_string_input_with_an_empty_default(self):
        inputs = _triggers(self.deploy)["workflow_dispatch"]["inputs"]
        self.assertEqual(inputs["staging_sha"]["type"], "string")
        self.assertEqual(inputs["staging_sha"]["default"], "")


class TelemetryWorkflowTextTests(unittest.TestCase):
    """Text checks for the monitoring wiring. They run without PyYAML, so CI always runs them."""

    def _text(self, name: str) -> str:
        return (WORKFLOWS / name).read_text(encoding="utf-8")

    def test_production_build_gets_the_collector_address_and_staging_does_not(self):
        text = self._text("deploy-pages.yml")
        self.assertEqual(text.count("TELEMETRY_URL: ${{ vars.TELEMETRY_URL }}"), 1)
        staging_part = text[:text.index("\n  deploy:\n")]
        self.assertNotIn("TELEMETRY", staging_part)
        self.assertNotIn("vars.TELEMETRY_URL", staging_part)
        step = text[text.index("- name: Build web pages"):text.index("- name: Add .nojekyll")]
        self.assertIn("TELEMETRY_URL: ${{ vars.TELEMETRY_URL }}", step)
        self.assertIn("gloss_to_asl.library --from-pack --web web", step)

    def test_tests_workflow_runs_the_monitoring_tests(self):
        text = self._text("tests.yml")
        self.assertIn("node --test tests/monitoring.collector.test.mjs tests/monitoring.client.test.mjs", text)
        self.assertIn("node --test tests/gloss.test.js", text)
        self.assertIn("node tests/e2e/run.js", text)
        self.assertIn("node tests/monitoring/dashboard_browser.js", text)

    def test_alert_workflow_is_scheduled_and_does_not_need_the_token_to_pass_when_unset(self):
        text = self._text("monitoring-alert.yml")
        self.assertIn("schedule:", text)
        self.assertIn("workflow_dispatch:", text)
        self.assertIn("node monitoring/alert.mjs", text)
        self.assertIn("TELEMETRY_URL: ${{ vars.TELEMETRY_URL }}", text)
        self.assertIn("MONITOR_TOKEN: ${{ secrets.MONITOR_TOKEN }}", text)
        self.assertIn("permissions:\n  contents: read", text)
        self.assertNotIn("continue-on-error", text, "a failed alert must fail the run")
        self.assertNotIn("pull_request", text)
        self.assertNotIn("pages:", text)

    def test_every_action_in_the_alert_workflow_is_pinned_to_a_commit(self):
        for line in self._text("monitoring-alert.yml").splitlines():
            if line.strip().startswith("- uses:"):
                self.assertRegex(line, r"@[0-9a-f]{40}\b", line)


# Text checks for the hardening rules (docs/pentest.md, L4). They run without PyYAML, so CI always runs them.
class WorkflowHardeningTextTests(unittest.TestCase):

    def _text(self, name: str) -> str:
        return (WORKFLOWS / name).read_text(encoding="utf-8")

    def _all_workflows(self):
        return sorted(WORKFLOWS.glob("*.yml"))

    def _uses_lines(self, path):
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip().startswith(("- uses:", "uses:"))]

    def test_every_third_party_action_is_pinned_to_a_full_commit_sha_with_a_tag_comment(self):
        for path in self._all_workflows():
            for line in self._uses_lines(path):
                if "./" in line:  # a workflow in this repo
                    continue
                self.assertRegex(line, r"@[0-9a-f]{40} # v\d", f"{path.name}: {line}")

    def test_every_checkout_keeps_no_credentials(self):
        # The checkout's own block runs until the next step (a line at the same or a lower indent that starts a step)
        # or the next line with less indent. Comments and blank lines inside the block are kept.
        for path in self._all_workflows():
            lines = path.read_text(encoding="utf-8").splitlines()
            for i, line in enumerate(lines):
                if "actions/checkout@" not in line:
                    continue
                indent = len(line) - len(line.lstrip())
                block = [line]
                for nxt in lines[i + 1:]:
                    stripped = nxt.strip()
                    if not stripped:
                        block.append(nxt)
                        continue
                    nxt_indent = len(nxt) - len(nxt.lstrip())
                    if nxt_indent < indent or (stripped.startswith("- ") and nxt_indent <= indent):
                        break
                    block.append(nxt)
                self.assertIn("persist-credentials: false", "\n".join(block), f"{path.name}:{i + 1}")

    def test_no_workflow_grants_write_permissions_at_the_top_level(self):
        for path in self._all_workflows():
            text = path.read_text(encoding="utf-8")
            top = text.split("\njobs:", 1)[0]
            self.assertNotRegex(top, r"\n  (pages|id-token|actions|contents|packages): write", path.name)

    def test_only_the_deploy_job_can_write_to_pages_or_mint_oidc_tokens(self):
        text = self._text("deploy-pages.yml")
        self.assertEqual(text.count("id-token: write"), 1)
        self.assertEqual(text.count("pages: write"), 1)
        deploy_block = text[text.index("\n  deploy:\n"):]
        self.assertIn("id-token: write", deploy_block)
        self.assertNotIn("id-token: write", text[:text.index("\n  deploy:\n")])

    def test_alert_job_runs_only_on_main(self):
        text = self._text("monitoring-alert.yml")
        self.assertIn("if: github.ref == 'refs/heads/main'", text)

    def test_a_named_staging_commit_must_be_on_the_staging_branch(self):
        text = self._text("deploy-pages.yml")
        self.assertIn("git merge-base --is-ancestor \"$STAGING_SHA\" origin/staging", text)
        self.assertIn("fetch-depth: 0", text)

    def test_deploy_refuses_staging_artifacts_with_links_or_special_files(self):
        text = self._text("deploy-pages.yml")
        self.assertIn("find web/staging -mindepth 1 ! -type f ! -type d", text)
        self.assertIn('find "$out" -mindepth 1 ! -type f ! -type d', text)


if __name__ == "__main__":
    unittest.main()
