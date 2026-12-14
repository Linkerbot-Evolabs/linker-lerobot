"""Public CI uses pinned actions, hosted CPU workers and reviewable test artifacts."""

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    # BaseLoader preserves GitHub's YAML 1.2 `on` key instead of interpreting it as bool.
    return yaml.load((ROOT / name).read_text(), Loader=yaml.BaseLoader)


def test_four_release_jobs_have_public_hosted_entrypoints():
    workflow = load(".github/workflows/linker.yml")
    assert set(workflow["jobs"]) == {"lint", "build-web", "test-ros2", "test-upstream-cpu"}
    assert "pull_request" in workflow["on"]
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["jobs"]["test-ros2"]["uses"] == "./.github/workflows/native-tests.yml"
    assert workflow["jobs"]["test-upstream-cpu"]["uses"] == "./.github/workflows/upstream-tests.yml"


def test_all_external_actions_pinned_and_no_workstation_or_archive_dependencies():
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        text = path.read_text()
        workflow = yaml.load(text, Loader=yaml.BaseLoader)
        assert "pull_request_target" not in workflow["on"]
        for job in workflow["jobs"].values():
            if "runs-on" in job:
                assert job["runs-on"] == "ubuntu-24.04", path
            for step in job.get("steps", []):
                if "uses" in step and not step["uses"].startswith("./"):
                    assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", step["uses"]), (path, step["uses"])
        assert "--hand-archive" not in text and "LINKER_HAND_ARCHIVE" not in text
        private_host = ".".join(("gitlab", "linkerbot-evo", "work"))
        assert private_host not in text
    maintenance = load(".github/workflows/stale.yml")
    assert set(maintenance["on"]) == {"workflow_dispatch"}
    assert maintenance["jobs"]["stale"]["permissions"]["contents"] == "read"


def test_ros_hardware_and_capacity_suite_is_cpu_offline_and_persists_junit():
    workflow = load(".github/workflows/native-tests.yml")
    capture = workflow["jobs"]["capture"]
    assert capture["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert capture["env"]["LEROBOT_TEST_DEVICE"] == "cpu"
    assert capture["env"]["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST"
    scripts = "\n".join(step.get("run", "") for step in capture["steps"])
    assert "check_public_install.py --profile capture" in scripts
    assert "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1" in scripts
    assert "tests/linker" in scripts and "--junitxml=outputs/ci/linker.xml" in scripts
    assert "runtime_resources.py compute -- python3 scripts/ci_run.py" not in scripts
    assert "python3 scripts/ci_run.py -- bash -el" in scripts
    assert "runtime_resources.py compute -- python -m pytest" in scripts
    assert "--profile full" in scripts
    artifacts = [
        step for step in capture["steps"] if step.get("uses", "").startswith("actions/upload-artifact@")
    ]
    assert len(artifacts) == 1 and artifacts[0]["if"] == "always()"
    assert "outputs/ci/" in artifacts[0]["with"]["path"]


def test_upstream_cpu_checks_install_and_runs_end_to_end():
    job = load(".github/workflows/upstream-tests.yml")["jobs"]["cpu"]
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    assert commands.index("ci_upstream.sh install cpu") < commands.index("ci_upstream.sh test cpu")
    script = (ROOT / "scripts/ci_upstream.sh").read_text()
    assert "python -m pip check" in script
    assert "make test-end-to-end" in script and "outputs/ci/upstream-end-to-end.log" in script


def test_core_and_full_install_in_separate_jobs_with_separate_results():
    capture = load(".github/workflows/native-tests.yml")["jobs"]["capture"]
    assert set(capture["strategy"]["matrix"]["profile"]) == {"core", "full"}
    assert capture["env"]["LINKER_PROFILE"] == "${{ matrix.profile }}"
    runs = [step.get("run", "") for step in capture["steps"]]
    assert any('setup_conda.sh --profile "$LINKER_PROFILE"' in script for script in runs)
    assert any("check_public_install.py --profile core" in script for script in runs)
    upload = next(step for step in capture["steps"] if "actions/upload-artifact" in step.get("uses", ""))
    assert "matrix.profile" in upload["with"]["name"]


def test_browser_ci_assigns_compute_lease_to_ui_not_playwright_parent():
    workflow = load(".github/workflows/native-tests.yml")
    browser = next(
        step["run"]
        for step in workflow["jobs"]["capture"]["steps"]
        if step.get("name") == "Browser mock workflows"
    )
    assert "runtime_resources.py compute -- npm --prefix web run build" in browser
    commands = {line.strip() for line in browser.splitlines()}
    assert "npx playwright test" in commands
    assert "npx playwright test --config playwright.review.config.ts" in commands
    assert "npx playwright test --config playwright.core.config.ts" in commands
    assert "compute -- npx playwright test" not in browser
    assert "npm run test:e2e" not in browser and "npm run test:review" not in browser
    launch = (ROOT / "scripts/run_mock_workbench.sh").read_text()
    assert 'if [[ -n "${LINKER_CI_RUNTIME:-}" ]]' in launch
    assert 'exec "$PYTHON" "$ROOT/src/linker_lerobot/runtime_resources.py" compute --' in launch
    assert '"$PYTHON" -m linker_lerobot.scripts.ui --mock "$@"' in launch


def test_live_and_standalone_review_are_complementary_and_keep_both_artifacts():
    shared = (ROOT / "web/review-test-files.ts").read_text()
    selected = re.findall(r"'([^']+\.spec\.ts)'", shared)
    assert {"review.spec.ts", "raw-review.spec.ts", "record-layout.spec.ts"} <= set(selected)
    assert all((ROOT / "web/e2e" / name).is_file() for name in selected)
    live = (ROOT / "web/playwright.config.ts").read_text()
    review = (ROOT / "web/playwright.review.config.ts").read_text()
    assert "testIgnore: ['core-profile.spec.ts', ...reviewTestFiles]" in live
    assert "testMatch: reviewTestFiles" in review
    assert "outputDir: './test-results/live'" in live
    assert "outputDir: './test-results/review'" in review
    assert "webServer:" not in review
    assert "workers: 1" in review
    launch = (ROOT / "tests/scripts/review_backend.sh").read_text()
    assert 'exec "$REVIEW_PYTHON" "$REVIEW_ROOT/src/linker_lerobot/runtime_resources.py" compute --' in launch
    assert '"$REVIEW_PYTHON" -u "$REVIEW_ROOT/tests/scripts/review_backend.py"' in launch
    route_only = (ROOT / "web/e2e/review.spec.ts").read_text()
    assert "await leaseBackend.start()" in route_only
    assert "await leaseBackend?.close()" in route_only


def test_default_browser_entry_keeps_live_and_review_coverage():
    scripts = json.loads((ROOT / "web/package.json").read_text())["scripts"]
    assert (
        scripts["test:e2e"]
        == "npm run build && playwright test && playwright test --config playwright.review.config.ts"
    )
