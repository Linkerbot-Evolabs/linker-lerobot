# Contributing to Linker LeRobot

This project extends Hugging Face LeRobot. Upstream attribution and licenses remain in the source tree; the original contribution guide is retained in [provenance/upstream/CONTRIBUTING.md](provenance/upstream/CONTRIBUTING.md).

Use this project's issue tracker and pull requests for Linker hardware, collection, training, and deployment changes. Discuss broad interface changes in an issue first. Create a topic branch from the target branch for each change.

A pull request should explain the user-visible behavior, include relevant test results, and update affected examples or documentation. For hardware support, name the device, driver, and configuration used, and distinguish mock coverage from tests on the physical device.

## Code style

Follow the LeRobot conventions configured in [pyproject.toml](pyproject.toml) and [.pre-commit-config.yaml](.pre-commit-config.yaml):

- Use four spaces, a 110-character line limit, and Ruff for Python linting, formatting, and import order.
- Add type annotations and Google-style docstrings to public interfaces; explain units and hardware assumptions.
- Format Markdown with Prettier and keep commands runnable from the repository root unless stated otherwise.
- Preserve upstream copyright and license headers. Keep formatting changes scoped to the files you modify.

Install `pre-commit` and enable the hooks in your development environment:

```bash
pre-commit install
pre-commit run --files path/to/changed_file.py
```

The Linker quality hook checks the maintained Python scope regardless of the file list. Use `python scripts/check_quality.py` to run that same check directly.

## Environment and checks

Install this source checkout in an independent Conda environment using the [environment guide](docs/tutorials/01-setup-and-deploy.md). Do not install the upstream `lerobot` distribution alongside `linker-lerobot`: both provide the `lerobot` import namespace.

```bash
source scripts/activate_linker.sh
python scripts/check_quality.py
python scripts/check_standalone.py
python scripts/check_docs.py
python scripts/ci_run.py -- python src/linker_lerobot/runtime_resources.py compute -- \
  python -m pytest --confcutdir=tests/linker tests/linker -q
```

Run the focused tests affected by your change. Tests must use mocks and isolated ROS domains, never a connected robot. `scripts/ci_run.py` serializes local CI and allocates temporary directories, ports and a ROS domain. Wrap each install, build or pytest step in `runtime_resources.py compute` to exclude physical control. Do not change or delete the shared lock files.

CPU workflows cover lint, frontend builds, ROS / Linker software tests, and upstream tests. Run `scripts/run_pi05.py check` in the model environment to check GPU readiness.

For browser tests, build the frontend under the compute lock, then run the live and standalone review suites serially:

```bash
python scripts/ci_run.py -- bash -el <<'CI'
set -eo pipefail
source scripts/activate_linker.sh
python src/linker_lerobot/runtime_resources.py compute -- npm --prefix web ci
python src/linker_lerobot/runtime_resources.py compute -- npm --prefix web run build
export LINKER_PYTHON="$(command -v python)"
cd web
python ../src/linker_lerobot/runtime_resources.py compute -- npx playwright install chromium
npx playwright test
npx playwright test --config playwright.review.config.ts
CI
```

The mock web service and review helper acquire their own compute leases so that processing jobs can reenter them. Do not wrap the Playwright parent in an additional compute lease. Keep model and upstream optional-dependency tests in their dedicated environments.

## Interfaces and compatibility

Use the [developer guide](docs/development/README.md) for backend registration, calibration and static feature contracts, the recording lifecycle, and training hooks. Keep existing CLI names, configuration type IDs and dataset fields compatible. New backends register their exact configuration class; examples must run without physical hardware. Document units, timeouts, failures and resource ownership for public interfaces.

Keep Linker business imports out of `src/lerobot/`: training uses the required distribution-provided hook and inference accepts a telemetry sink. Changes to entry-point metadata require reinstalling the current source checkout. Keep the [upstream change inventory](docs/development/upstream.md) current when changing the fork; `check_quality.py` verifies its source hashes offline.

## Dependencies and robot assets

Reference third-party source, URDFs, and meshes through a Git submodule when a redistributable upstream repository is available. Pin a commit and record its source and license in the component inventory. Keep local kinematic fixtures and adapted models with their source and modification notes.

When updating a dependency, review upstream changes, update the gitlink and matching lock files, and run the affected integration checks. Initialize optional submodules individually. The full-profile installer handles `third_party/primitive`.

## Documentation and source

Keep [README.md](README.md) and [README.zh-CN.md](README.zh-CN.md) aligned as the user entry points, and update the relevant guide in `docs/` when behavior changes. Document commands against the current implementation. Avoid personal paths, site calibration, internal acceptance reports and dated deployment records in public tutorials.

Keep SDK binaries, weights, real datasets, and credentials out of contributions. Preserve source notices and identify third-party code. See the [release guide](docs/development/releasing.md) for package checks and provenance requirements.

Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md). Follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

Use Markdown for documentation. `python scripts/check_docs.py` checks local links, declared API references, and configuration examples. Run the documented offline examples with:

```bash
python scripts/ci_run.py -- python src/linker_lerobot/runtime_resources.py compute -- \
  python scripts/check_docs.py --smoke
```
