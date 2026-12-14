"""Configuration aliases resolve once and never permit a second mutable copy."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("config_paths", ROOT / "src/linker_lerobot/config_paths.py")
paths = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paths)


class ConfigMigrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.old = self.root / "configs/old.json"
        self.new = self.root / "configs/tasks/box/deploy.json"
        self.new.parent.mkdir(parents=True)
        self.new.write_text('{"policy_config": "session.json"}')
        self.old.symlink_to("tasks/box/deploy.json")
        (self.root / paths.ALIAS_MANIFEST).write_text(
            json.dumps(
                {
                    "schema": paths.ALIAS_SCHEMA,
                    "aliases": {"configs/old.json": "configs/tasks/box/deploy.json"},
                    "source_links": {},
                    "retired_field_stations": {
                        "config/stations/dated-20261014": "docs/archive/field-stations/dated-20261014"
                    },
                }
            )
        )

    def test_alias_resolves_to_canonical_parent(self):
        actual = paths.resolve_config_path(self.old)
        self.assertEqual(actual, self.new)
        self.assertEqual(
            actual.parent / json.loads(actual.read_text())["policy_config"], self.new.parent / "session.json"
        )

    def test_sdist_can_omit_alias_files_without_losing_old_path_support(self):
        self.old.unlink()
        self.assertEqual(paths.resolve_config_path(self.old), self.new)

    def test_second_real_copy_is_a_conflict_even_when_bytes_match(self):
        self.old.unlink()
        self.old.write_text(self.new.read_text())
        with self.assertRaisesRegex(ValueError, "second real file"):
            paths.resolve_config_path(self.new)

    def test_absolute_or_modified_link_is_rejected(self):
        self.old.unlink()
        self.old.symlink_to(self.new)
        with self.assertRaisesRegex(ValueError, "alias has changed"):
            paths.resolve_config_path(self.old)

    def test_retired_field_station_is_not_a_public_alias(self):
        with self.assertRaisesRegex(ValueError, "archived"):
            paths.resolve_config_path(self.root / "config/stations/dated-20261014/station.json")

    def test_repository_aliases_have_one_canonical_copy(self):
        manifest = paths.validate_path_aliases(ROOT)
        self.assertEqual(len(manifest["aliases"]), 25)
        for old, new in manifest["aliases"].items():
            alias, canonical = ROOT / old, ROOT / new
            self.assertTrue(alias.is_symlink())
            self.assertEqual(os.readlink(alias), os.path.relpath(canonical, alias.parent))
            self.assertEqual(paths.resolve_config_path(alias), canonical)

    def test_task_profiles_are_portable_and_reference_canonical_siblings(self):
        for task in ("box", "durian"):
            directory = ROOT / "configs/tasks" / task
            deploy = json.loads((directory / "deploy.json").read_text())
            self.assertEqual(deploy["policy_config"], "session.json")
            self.assertEqual(deploy["service_config"], "model.json")
            self.assertEqual(deploy["model_env"], "linker-lerobot-policy")
            model = json.loads((directory / "model.json").read_text())
            session = json.loads((directory / "session.json").read_text())
            self.assertEqual(model["checkpoint_path"], session["policy"]["checkpoint"])
            self.assertIsNone(model["tokenizer_path"])
            self.assertIsNone(session["policy"]["tokenizer"])
            for path in directory.glob("*.json"):
                self.assertNotIn("linker-acceptance", path.read_text())
                self.assertNotIn("5080", path.read_text())


if __name__ == "__main__":
    unittest.main()
