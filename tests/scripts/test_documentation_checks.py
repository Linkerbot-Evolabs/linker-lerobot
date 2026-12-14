"""Documentation checks never import a referenced hardware module or execute arbitrary commands."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/check_docs.py"
spec = importlib.util.spec_from_file_location("check_docs", SCRIPT)
docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(docs)


class DocumentationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def test_missing_anchor_is_caught_even_when_file_exists(self):
        self.write("README.md", "[guide](docs/guide.md#missing)\n")
        self.write("docs/guide.md", "# 设备配置\n## repeated\n## repeated\n<a id='stable'></a>\n")
        self.assertTrue(any("missing Markdown anchor" in p for p in docs.check(self.root)))
        self.write(
            "README.md",
            "[guide](docs/guide.md#设备配置) [again](docs/guide.md#repeated-1) [id](docs/guide.md#stable)",
        )
        self.assertEqual(docs.check(self.root), [])

    def test_fenced_examples_do_not_define_real_headings_or_links(self):
        self.write("README.md", "```markdown\n# example\n[not live](missing.md)\n```\n[bad](#example)\n")
        errors = docs.check(self.root)
        self.assertEqual(len(errors), 1)
        self.assertIn("missing Markdown anchor", errors[0])

    def test_translated_readme_and_robot_source_guides_are_checked(self):
        for name in (
            "README.zh-CN.md",
            "third_party/README.md",
            "src/linker_lerobot/assets/README.md",
            "src/linker_lerobot/assets/ar507_SOURCE.md",
        ):
            with self.subTest(document=name):
                self.write(name, "[source](missing-source.md)\n")
                errors = docs.check(self.root)
                self.assertEqual(len(errors), 1)
                self.assertIn(f"{name}: missing or external local link", errors[0])
                self.write(name, "# Source\n")

    def test_optional_submodule_documentation_is_not_traversed(self):
        self.write("third_party/README.md", "# Dependencies\n")
        self.write("third_party/rokae_description_source/README.md", "[upstream](missing.md)\n")
        self.write("third_party/primitive/README.md", "[upstream](missing.md)\n")
        self.assertEqual(docs.check(self.root), [])

    def test_api_reference_is_static_and_detects_renamed_methods(self):
        self.write(
            "src/example/device.py",
            "raise RuntimeError('must not import')\nclass Robot:\n    def connect(self): pass\n",
        )
        self.write("README.md", "<!-- api-ref: example.device:Robot.connect -->")
        self.assertEqual(docs.check(self.root), [])
        self.write("README.md", "<!-- api-ref: example.device:Robot.removed -->")
        self.assertTrue(any("unresolved API" in p for p in docs.check(self.root)))

    def test_broken_json_example_and_escape_are_rejected(self):
        self.write("configs/example.json", '{"broken":')
        self.write(
            "README.md",
            "<!-- config-example: configs/example.json -->\n<!-- config-example: ../outside.json -->",
        )
        self.assertEqual(len(docs.check(self.root)), 2)

    def test_yaml_example_is_checked(self):
        self.write("configs/example.yaml", "device: [unterminated")
        self.write("README.md", "<!-- config-example: configs/example.yaml -->")
        self.assertTrue(docs.check(self.root))

    def test_unknown_smoke_does_not_execute(self):
        self.write("README.md", "<!-- smoke: arbitrary-shell-command -->")
        with patch.object(docs.subprocess, "run") as run:
            self.assertTrue(docs.check(self.root, smoke=True))
            run.assert_not_called()

    def test_allowed_example_runs_only_when_requested(self):
        self.write("README.md", "<!-- smoke: mock-hardware-contract -->")
        with patch.object(docs.subprocess, "run") as run:
            self.assertEqual(docs.check(self.root), [])
            run.assert_not_called()
            run.return_value.returncode = 0
            self.assertEqual(docs.check(self.root, smoke=True), [])
            self.assertEqual(run.call_args.args[0][1:], ["docs/examples/hardware_contract.py"])

    def test_selector_runs_only_the_requested_declared_example(self):
        self.write(
            "README.md", "<!-- smoke: mock-hardware-contract -->\n<!-- smoke: registered-mock-backend -->"
        )
        with patch.object(docs.subprocess, "run") as run:
            run.return_value.returncode = 0
            self.assertEqual(
                docs.check(self.root, smoke=True, selected_examples=["mock-hardware-contract"]), []
            )
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0][1:], ["docs/examples/hardware_contract.py"])

    def test_selector_cannot_silently_skip_an_undocumented_example(self):
        self.write("README.md", "# Guide\n")
        self.assertTrue(docs.check(self.root, smoke=True, selected_examples=["mock-hardware-contract"]))


if __name__ == "__main__":
    unittest.main()


def test_api_signature_detects_default_and_parameter_kind_drift(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/example.py").write_text(
        "class Backend:\n    def connect(self, ctx=None, *, calibrate: bool = True): pass\n"
    )
    assert docs.check_signature(tmp_path, "example:Backend.connect", "(self, ctx=None, *, calibrate=True)")
    assert not docs.check_signature(
        tmp_path, "example:Backend.connect", "(self, ctx=None, *, calibrate=False)"
    )
    assert not docs.check_signature(tmp_path, "example:Backend.connect", "(self, ctx=None, calibrate=True)")
    (tmp_path / "README.md").write_text(
        "<!-- api-signature: example:Backend.connect | (self, ctx=None, *, calibrate=False) -->\n"
    )
    assert any("signature/default mismatch" in error for error in docs.check(tmp_path))
