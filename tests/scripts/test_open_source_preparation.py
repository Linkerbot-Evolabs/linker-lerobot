"""Release auditing uses temporary Git repositories and no network or hardware."""

import importlib.util
import io
import json
import os
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/prepare_open_source.py"
spec = importlib.util.spec_from_file_location("open_source_preparation", SCRIPT)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "repo"
        self.root.mkdir()
        self.git("init", "-q")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        self.write("LICENSE", "Synthetic fixture license notice\n")
        self.write("src/example.py", "value = 1\n")
        self.inventory = {
            "schema": "linker_component_inventory_v1",
            "components": [
                {
                    "id": "synthetic",
                    "paths": ["src/example.py"],
                    "source": "test fixture",
                    "revision": "fixture",
                    "license": "synthetic",
                    "evidence": ["LICENSE"],
                    "authorization_status": "upstream_license_recorded",
                    "distributions": ["sdist", "wheel"],
                }
            ],
        }
        self.write("provenance/components.json", json.dumps(self.inventory))
        self.git("add", ".")
        self.git("commit", "-qm", "fixture")
        self.output = Path(self.temporary.name) / "review"

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.root), *args], text=True, stderr=subprocess.PIPE
        )

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
        return path

    def track(self):
        self.git("add", ".")

    def test_default_audit_does_not_write_and_excludes_untracked(self):
        self.write("untracked.txt", "not selected")
        before = self.git("status", "--porcelain")
        with redirect_stdout(io.StringIO()) as stream:
            code = release.main(["--root", str(self.root)])
        report = json.loads(stream.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(report["untracked_count"], 1)
        self.assertNotIn("untracked.txt", [item["path"] for item in report["manifest"]])
        self.assertEqual(before, self.git("status", "--porcelain"))
        self.assertFalse(self.output.exists())

    def test_fixed_selection_keeps_author_notices_and_provenance(self):
        self.write("docs/archive/internal.md", "internal fixture")
        self.write("docs/archive/LICENSE", "retained attribution")
        self.write("configs/stations/station-20261027/station.json", "{}")
        self.write("docs/provenance/source.md", "upstream source attribution")
        self.write("provenance/source.md", "current source attribution")
        self.track()
        report = release.audit(self.root)
        selected = {item["path"] for item in report["manifest"]}
        self.assertIn("docs/archive/LICENSE", selected)
        self.assertIn("docs/provenance/source.md", selected)
        self.assertIn("provenance/source.md", selected)
        self.assertNotIn("docs/archive/internal.md", selected)
        self.assertNotIn("configs/stations/station-20261027/station.json", selected)
        self.assertFalse(report["public_ready"])

    def test_history_rejects_deleted_device_identity_without_printing_it(self):
        import sys

        scanner = Path(__file__).resolve().parents[2] / "scripts/check_public_history.py"
        serial = "C0.00." + "987654"
        self.write("camera.json", json.dumps({"serial": serial}))
        self.track()
        self.git("commit", "-qm", "old site")
        self.git("rm", "camera.json")
        self.git("commit", "-qm", "remove binding")
        self.assertTrue(release.audit(self.root)["public_ready"])
        result = subprocess.run(
            [sys.executable, str(scanner), "--root", str(self.root)], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 1)
        self.assertNotIn(serial, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout)["findings"], {"device_identity": 1})
        self.git("tag", "-a", "v1.0.0", "-m", "unit " + serial)
        tagged = subprocess.run(result.args, capture_output=True, text=True)
        self.assertEqual(tagged.returncode, 1)
        self.assertEqual(json.loads(tagged.stdout)["findings"], {"device_identity": 2})

    def test_withheld_driver_inside_archive_is_not_a_reviewable_media_finding(self):
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as archive:
            archive.writestr("snapshot/rokae_sdk_vendor/package.xml", "<package/>")
            archive.writestr("snapshot/docs/archive/internal.md", "old notes")
            archive.writestr("snapshot/configs/stations/20261027/station.json", "{}")
        self.write("support.zip", payload.getvalue())
        self.track()
        report = release.audit(self.root)
        self.assertEqual(sum(item["category"] == "withheld_content" for item in report["findings"]), 3)
        self.assertFalse(report["public_ready"])

    def test_legacy_rl_workflow_is_deferred_from_first_release(self):
        self.write("reproduction/README.md", "legacy tutorial")
        self.write("tools/legacy_rl/td3bc_pipeline.py", "value = 1\n")
        self.write("tests/rl/test_td3bc_data_pipeline.py", "import td3bc_pipeline\n")
        self.write("tests/rl/test_vine_project.py", "value = 1\n")
        self.track()
        report = release.audit(self.root)
        selected = {item["path"] for item in report["manifest"]}
        deferred = {
            item["path"] for item in report["excluded"] if item["reason"] == "deferred_from_first_release"
        }
        self.assertEqual(
            deferred,
            {
                "reproduction/README.md",
                "tools/legacy_rl/td3bc_pipeline.py",
                "tests/rl/test_td3bc_data_pipeline.py",
            },
        )
        self.assertIn("tests/rl/test_vine_project.py", selected)

    def test_pending_authorization_blocks_verify_and_is_preserved_in_review(self):
        self.write("NOTICE.third-party-pending", "Redistribution is blocked until authorization")
        self.track()
        with redirect_stdout(io.StringIO()):
            code = release.main(["--root", str(self.root), "--verify-public"])
        self.assertEqual(code, 1)
        report = release.audit(self.root)
        release.snapshot(self.root, self.output, report)
        self.assertTrue((self.output / "source/NOTICE.third-party-pending").is_file())
        self.assertFalse(json.loads((self.output / "audit.json").read_text())["public_ready"])

    def test_deleting_notice_does_not_clear_pending_provenance(self):
        self.write(
            "provenance/first-party.md",
            "This is an internal-use gate: review/relicense before release.",
        )
        self.track()
        self.assertIn(
            "authorization_pending", {item["category"] for item in release.audit(self.root)["findings"]}
        )

    def test_credentials_in_archive_are_redacted_and_snapshot_withheld(self):
        secret = "glpat-" + "x" * 24
        zipped = io.BytesIO()
        with zipfile.ZipFile(zipped, "w") as archive:
            archive.writestr("inner/config.py", f'token = "{secret}"')
            archive.writestr("inner/LICENSE", "fixture attribution")
        self.write("vendor/source.zip", zipped.getvalue())
        self.track()
        with redirect_stdout(io.StringIO()) as stream:
            code = release.main(["--root", str(self.root), "--verify-public"])
        self.assertEqual(code, 1)
        self.assertNotIn(secret, stream.getvalue())
        report = release.audit(self.root)
        self.assertEqual(len(report["third_party_inventory"]["archive_license_files"]), 1)
        with self.assertRaisesRegex(ValueError, "withheld"):
            release.snapshot(self.root, self.output, report)
        self.assertFalse(self.output.exists())

    def test_private_locations_and_legacy_names_only_emit_fingerprints(self):
        private = "/home/" + "alice/private-project"
        self.write(
            "config.json",
            json.dumps(
                {
                    "root": private,
                    "host": ".".join(("192", "168", "1", "1")),
                    "environment": "linker-" + "integration-20261026",
                }
            ),
        )
        self.track()
        report = release.audit(self.root)
        rendered = json.dumps(report)
        self.assertNotIn(private, rendered)
        self.assertNotIn(".".join(("192", "168", "1", "1")), rendered)
        self.assertEqual(
            {item["category"] for item in report["findings"]}, {"private_path_or_host", "legacy_name"}
        )

    def test_gitlink_pin_and_public_url_are_recorded_without_copying_contents(self):
        self.write(
            ".gitmodules",
            '[submodule "primitive"]\npath = third_party/primitive\nurl = https://github.com/linker-bot/primitive.git\n',
        )
        self.track()
        oid = self.git("rev-parse", "HEAD").strip()
        self.git("update-index", "--add", "--cacheinfo", "160000", oid, "third_party/primitive")
        report = release.audit(self.root)
        release.snapshot(self.root, self.output, report)
        lock = json.loads((self.output / "submodules.lock.json").read_text())
        self.assertEqual(lock[0]["commit"], oid)
        self.assertTrue(lock[0]["public_host"])
        self.assertFalse((self.output / "source/third_party/primitive").exists())

    def test_snapshot_requires_new_external_directory_and_tracks_exact_bytes(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "must not exist"):
            release.snapshot(self.root, self.output, release.audit(self.root))
        with self.assertRaisesRegex(ValueError, "outside"):
            release.snapshot(self.root, self.root / "snapshot", release.audit(self.root))
        self.output.rmdir()
        report = release.audit(self.root)
        release.snapshot(self.root, self.output, report)
        for item in report["manifest"]:
            self.assertEqual(
                release.sha256((self.output / "source" / item["path"]).read_bytes()), item["sha256"]
            )

    def test_external_symlink_and_archive_traversal_are_blocked(self):
        os.symlink("/etc/passwd", self.root / "outside")
        payload = io.BytesIO()
        with tarfile.open(fileobj=payload, mode="w:gz") as archive:
            item = tarfile.TarInfo("../escape.py")
            item.size = 4
            archive.addfile(item, io.BytesIO(b"pass"))
        self.write("source.tar.gz", payload.getvalue())
        self.track()
        categories = {item["category"] for item in release.audit(self.root)["findings"]}
        self.assertTrue({"unsafe_symlink", "unsafe_archive_member"} <= categories)

    def test_models_and_archive_size_limits_fail_public_verification(self):
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as archive:
            archive.writestr("huge.py", "x" * 100)
        self.write("model.safetensors", b"fixture")
        self.write("large.zip", payload.getvalue())
        self.track()
        with patch.object(release, "MAX_ARCHIVE_MEMBER_BYTES", 10):
            report = release.audit(self.root)
        categories = {item["category"] for item in report["findings"]}
        self.assertTrue({"model_data_or_binary_candidate", "archive_scan_incomplete"} <= categories)

    def add_alias_manifest(self, aliases):
        self.write(
            "configs/path_aliases.json",
            json.dumps(
                {
                    "schema": "linker_config_path_aliases_v1",
                    "aliases": aliases,
                    "source_links": {},
                }
            ),
        )

    def test_snapshot_preserves_only_allowlisted_internal_aliases(self):
        self.write("configs/hardware/example.json", "{}")
        alias = self.root / "old.json"
        alias.symlink_to("configs/hardware/example.json")
        self.add_alias_manifest({"old.json": "configs/hardware/example.json"})
        self.track()
        report = release.audit(self.root)
        self.assertFalse(report["findings"])
        release.snapshot(self.root, self.output, report)
        copied = self.output / "source/old.json"
        self.assertTrue(copied.is_symlink())
        self.assertEqual(copied.read_text(), "{}")
        self.assertEqual(copied.resolve(), self.output / "source/configs/hardware/example.json")

    def test_unlisted_internal_link_is_rejected(self):
        (self.root / "unlisted").symlink_to("LICENSE")
        self.track()
        report = release.audit(self.root)
        self.assertIn("unsafe_symlink", {item["category"] for item in report["findings"]})

    def test_alias_cannot_target_untracked_or_excluded_content(self):
        self.write("configs/hardware/example.json", "{}")
        (self.root / "old.json").symlink_to("configs/hardware/example.json")
        self.add_alias_manifest({"old.json": "configs/hardware/example.json"})
        self.git("add", "old.json", "configs/path_aliases.json")
        report = release.audit(self.root)
        self.assertIn(
            "target_missing_from_public_selection", {item.get("reason") for item in report["findings"]}
        )
        with self.assertRaisesRegex(ValueError, "withheld"):
            release.snapshot(self.root, self.output, report)

    @staticmethod
    def decision(item, **changes):
        return {
            **{key: item[key] for key in ("path", "file_sha256", "category", "finding_fingerprint")},
            "reviewer": "fixture-maintainer",
            "reason": "Synthetic documented example only; no authorization assertion",
            **changes,
        }

    def test_explicit_technical_review_binds_one_finding(self):
        address = ".".join(("192", "168", "1", "1"))
        self.write("example.json", json.dumps({"example_address": address}))
        self.track()
        report = release.audit(self.root)
        decisions = {"schema": release.REVIEW_SCHEMA, "reviews": [self.decision(report["findings"][0])]}
        release.apply_technical_reviews(report, decisions)
        self.assertTrue(report["public_ready"])
        self.assertEqual(report["findings"][0]["review_status"], "accepted")
        self.assertFalse(report["third_party_inventory"]["legal_approval_verified"])

    def test_repeated_identical_match_is_one_review_item(self):
        address = ".".join(("192", "168", "1", "1"))
        self.write("example.txt", "address=" + (address + " ") * 2)
        self.track()
        report = release.audit(self.root)
        self.assertEqual(len(report["findings"]), 1)
        release.apply_technical_reviews(
            report,
            {
                "schema": release.REVIEW_SCHEMA,
                "reviews": [self.decision(report["findings"][0])],
            },
        )
        self.assertTrue(report["public_ready"])

    def test_file_change_invalidates_technical_review(self):
        address = ".".join(("192", "168", "1", "1"))
        self.write("example.json", json.dumps({"example_address": address}))
        self.track()
        old = release.audit(self.root)
        decisions = {"schema": release.REVIEW_SCHEMA, "reviews": [self.decision(old["findings"][0])]}
        self.write("example.json", json.dumps({"example_address": address, "changed": True}))
        current = release.audit(self.root)
        release.apply_technical_reviews(current, decisions)
        self.assertFalse(current["public_ready"])
        self.assertEqual(current["technical_review_errors"][0]["reason"], "finding_or_content_changed")

    def test_wrong_category_and_authorization_waivers_are_rejected(self):
        address = ".".join(("192", "168", "1", "1"))
        self.write("example.json", json.dumps({"example_address": address}))
        self.write("NOTICE.third-party-pending", "Unresolved license")
        self.track()
        report = release.audit(self.root)
        pending = next(item for item in report["findings"] if item["category"] == "authorization_pending")
        address = next(item for item in report["findings"] if item["category"] == "private_path_or_host")
        release.apply_technical_reviews(
            report,
            {
                "schema": release.REVIEW_SCHEMA,
                "reviews": [self.decision(pending), self.decision(address, category="legacy_name")],
            },
        )
        self.assertFalse(report["public_ready"])
        self.assertEqual(
            {item["reason"] for item in report["technical_review_errors"]},
            {"category_cannot_be_waived", "finding_or_content_changed"},
        )
        self.assertNotIn("review_status", pending)

    def test_technical_review_cannot_waive_credential_candidates(self):
        self.write("credential.txt", "glpat-" + "x" * 24)
        self.track()
        report = release.audit(self.root)
        release.apply_technical_reviews(
            report,
            {
                "schema": release.REVIEW_SCHEMA,
                "reviews": [self.decision(report["findings"][0])],
            },
        )
        self.assertFalse(report["public_ready"])
        with self.assertRaisesRegex(ValueError, "withheld"):
            release.snapshot(self.root, self.output, report)

    def test_working_tree_bytes_are_bound_even_before_commit(self):
        previous = release.audit(self.root)
        self.write("src/example.py", "value = 2\n")
        current = release.audit(self.root)
        self.assertEqual(previous["source_commit"], current["source_commit"])
        self.assertNotEqual(previous["source_tree_sha256"], current["source_tree_sha256"])

    def test_missing_inventory_never_passes_public_verification(self):
        (self.root / "provenance/components.json").unlink()
        self.git("rm", "--cached", "provenance/components.json")
        report = release.audit(self.root)
        self.assertTrue(report["technical_ready"])
        self.assertFalse(report["public_ready"])

    def test_component_pending_status_blocks_without_notice(self):
        self.inventory["components"][0]["authorization_status"] = "pending"
        self.write("provenance/components.json", json.dumps(self.inventory))
        report = release.audit(self.root)
        self.assertTrue(report["technical_ready"])
        self.assertFalse(report["public_ready"])
        self.assertIn("authorization_pending", {item["category"] for item in report["findings"]})

    def test_authorized_component_needs_recorded_evidence(self):
        self.inventory["components"][0]["authorization_status"] = "owner_authorized"
        self.write("provenance/components.json", json.dumps(self.inventory))
        report = release.audit(self.root)
        self.assertFalse(report["public_ready"])
        self.assertIn("component_inventory_invalid", {item["category"] for item in report["findings"]})

    def test_artifact_hashes_change_when_bytes_change(self):
        import sys
        import types

        directory = self.root / "dist"
        directory.mkdir()
        wheel = directory / "fixture.whl"
        wheel.write_bytes(b"first wheel")
        (directory / "fixture.tar.gz").write_bytes(b"source")
        checker = types.SimpleNamespace(check_artifact=lambda *_: [])
        with patch.dict(sys.modules, {"check_distribution": checker}):
            first = release.audit(self.root)
            release.bind_distributions(first, directory, self.root)
            wheel.write_bytes(b"second wheel")
            second = release.audit(self.root)
            release.bind_distributions(second, directory, self.root)
        self.assertNotEqual(first["distributions"], second["distributions"])
        self.assertEqual(first["source_tree_sha256"], second["source_tree_sha256"])

    def test_incomplete_artifacts_fail_even_when_source_checks_pass(self):
        report = release.audit(self.root)
        release.bind_distributions(report, self.root / "missing", self.root)
        self.assertFalse(report["public_ready"])
        self.assertTrue(report["distribution_errors"])

    def test_new_source_scope_requires_component_inventory_coverage(self):
        self.write("src/unknown/component.py", "value = 1\n")
        self.track()
        report = release.audit(self.root)
        self.assertFalse(report["public_ready"])
        self.assertIn("component_inventory_incomplete", {item["category"] for item in report["findings"]})

    def test_untracked_build_input_blocks_artifact_verification(self):
        import sys
        import types

        self.write("src/untracked.py", "value = 1\n")
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "fixture.whl").write_bytes(b"fixture wheel")
            (directory / "fixture.tar.gz").write_bytes(b"fixture source")
            report = release.audit(self.root)
            with patch.dict(
                sys.modules, {"check_distribution": types.SimpleNamespace(check_artifact=lambda *_: [])}
            ):
                release.bind_distributions(report, directory, self.root)
        self.assertFalse(report["public_ready"])
        self.assertTrue(any("Untracked" in error for error in report["distribution_errors"]))

    def test_recorded_authorization_is_a_reference_not_an_assertion_of_authority(self):
        component = self.inventory["components"][0]
        component["authorization_status"] = "owner_authorized"
        component["authorization_evidence"] = "Synthetic external review reference; not a real authorization"
        self.write("provenance/components.json", json.dumps(self.inventory))
        self.assertFalse(release.audit(self.root)["public_ready"])
        component["authorization_reviewed_by"] = "synthetic-test-reviewer"
        self.write("provenance/components.json", json.dumps(self.inventory))
        report = release.audit(self.root)
        self.assertTrue(report["public_ready"])
        self.assertFalse(report["component_inventory"]["legal_approval_verified"])


if __name__ == "__main__":
    unittest.main()
