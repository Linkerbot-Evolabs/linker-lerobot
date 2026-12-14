"""Distribution notices must be checked at their real paths, with original content."""

import importlib.util
import io
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/check_distribution.py"
spec = importlib.util.spec_from_file_location("check_distribution", SCRIPT)
distribution = importlib.util.module_from_spec(spec)
spec.loader.exec_module(distribution)


class DistributionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.files = {
            "LICENSE": b"Synthetic root license\n",
            "NOTICE": b"Fixture notice\n",
            "provenance/components.json": b'{"fixture": true}\n',
            "provenance/first-party.md": b"Fixture provenance\n",
            "provenance/evo-rl/LICENSE": b"Synthetic Evo-RL license\n",
            "provenance/spatial-forcing/LICENSE": b"Synthetic spatial license\n",
            "provenance/evo-rl/README.md": b"# Fixture Evo-RL provenance\n",
            "provenance/hxdoit-lerobot/README.md": b"# Fixture hxdoit provenance\n",
            "web/public/THIRD_PARTY_NOTICES.txt": b"Fixture frontend attribution\n",
            "docs/development/nested.md": b"# Nested guide\n",
            "docs/recap-gpu-validation.json": b'{"fixture": true}\n',
            "examples/linker/custom_backend.py": b"print('offline example')\n",
        }
        for name in distribution.SDIST_ROOT_DOCUMENTS:
            self.files[name] = f"# Synthetic {name}\n".encode()
        for tree in distribution.RESOURCE_TREES:
            self.files[f"src/linker_lerobot/{tree}/LICENSE"] = b"Synthetic component license\n"
        for relative in distribution.REQUIRED_FILES:
            self.files[f"src/linker_lerobot/{relative}"] = b"Synthetic resource\n"
        self.files["src/linker_lerobot/assets/ar507_SOURCE.md"] = b"Synthetic asset provenance\n"
        self.files["src/linker_lerobot/web/static/THIRD_PARTY_NOTICES.txt"] = self.files[
            "web/public/THIRD_PARTY_NOTICES.txt"
        ]
        self.files["src/linker_lerobot/web/static/assets/main.js"] = b"console.log('fixture');\n"
        for name, data in self.files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def wheel_members(self):
        members = {"fixture-1.dist-info/METADATA": b"Name: fixture\nVersion: 1\n"}
        for name, data in self.files.items():
            if name.startswith("src/linker_lerobot/"):
                members[name.removeprefix("src/")] = data
        for name in ("LICENSE", "NOTICE"):
            members[f"fixture-1.dist-info/licenses/{name}"] = self.files[name]
        for name, target in distribution.WHEEL_PROVENANCE.items():
            members["fixture-1.data/data/" + target] = self.files[name]
        return members

    def wheel(self, members):
        path = self.root / "fixture-1-py3-none-any.whl"
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        return distribution.check_artifact(path, self.root)

    def sdist(self, members):
        path = self.root / "fixture-1.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for name, data in members.items():
                item = tarfile.TarInfo(name)
                item.size = len(data)
                archive.addfile(item, io.BytesIO(data))
        return distribution.check_artifact(path, self.root)

    def test_wheel_and_sdist_preserve_exact_notices(self):
        self.assertEqual(self.wheel(self.wheel_members()), [])
        self.assertEqual(self.sdist({"fixture-1/" + name: data for name, data in self.files.items()}), [])

    def test_unexpected_and_unreviewed_members_block_release(self):
        wheel = self.wheel_members()
        wheel["linker_lerobot/unexpected.py"] = b"pass"
        self.assertTrue(any("unexpected" in error for error in self.wheel(wheel)))
        source = {"fixture-1/" + key: data for key, data in self.files.items()}
        source["fixture-1/third_party/rokae_hardware/src/driver.cpp"] = b"// fixture"
        self.assertTrue(any("withheld" in error for error in self.sdist(source)))
        wheel = self.wheel_members()
        wheel["fixture-1.dist-info/RECORD"] = b"\x7fELF" + bytes(120)
        self.assertTrue(any("native_binary" in error for error in self.wheel(wheel)))

    def test_component_license_cannot_replace_missing_root_license(self):
        wheel = self.wheel_members()
        del wheel["fixture-1.dist-info/licenses/LICENSE"]
        self.assertTrue(any("dist-info/licenses/LICENSE" in error for error in self.wheel(wheel)))
        source = {"fixture-1/" + name: data for name, data in self.files.items() if name != "LICENSE"}
        self.assertTrue(any("fixture-1/LICENSE" in error for error in self.sdist(source)))

    def test_root_license_must_match_source_content(self):
        members = self.wheel_members()
        members["fixture-1.dist-info/licenses/LICENSE"] = b"Unrelated license\n"
        self.assertTrue(any("content differs" in error for error in self.wheel(members)))

    def test_evo_provenance_is_required_in_both_distributions(self):
        for name in ("provenance/evo-rl/LICENSE", "provenance/evo-rl/README.md"):
            with self.subTest(source=name):
                wheel = self.wheel_members()
                del wheel["fixture-1.data/data/" + distribution.WHEEL_PROVENANCE[name]]
                self.assertTrue(any(name in error for error in self.wheel(wheel)))
                source = {"fixture-1/" + key: data for key, data in self.files.items() if key != name}
                self.assertTrue(any(name in error for error in self.sdist(source)))

    def test_evo_license_must_match_source_content(self):
        name = "provenance/evo-rl/LICENSE"
        wheel = self.wheel_members()
        wheel["fixture-1.data/data/" + distribution.WHEEL_PROVENANCE[name]] = b"Unrelated license\n"
        source = {"fixture-1/" + key: data for key, data in self.files.items()}
        source["fixture-1/" + name] = b"Unrelated license\n"
        for errors in (self.wheel(wheel), self.sdist(source)):
            self.assertTrue(any("content differs" in error and name in error for error in errors))

    def test_gpu_validation_report_is_required_in_source_distribution(self):
        name = "docs/recap-gpu-validation.json"
        source = {"fixture-1/" + key: data for key, data in self.files.items() if key != name}
        self.assertTrue(any(name in error for error in self.sdist(source)))

    def test_frontend_and_asset_provenance_are_required(self):
        for name in (
            "linker_lerobot/web/static/THIRD_PARTY_NOTICES.txt",
            "linker_lerobot/assets/ar507_SOURCE.md",
        ):
            with self.subTest(name=name):
                members = self.wheel_members()
                del members[name]
                self.assertTrue(any(name in error for error in self.wheel(members)))

    def test_nested_documentation_is_required(self):
        members = {"fixture-1/" + name: data for name, data in self.files.items()}
        del members["fixture-1/docs/development/nested.md"]
        self.assertTrue(any("docs/development/nested.md" in error for error in self.sdist(members)))

    def test_documented_backend_example_is_required_in_source_distribution(self):
        members = {"fixture-1/" + name: data for name, data in self.files.items()}
        del members["fixture-1/examples/linker/custom_backend.py"]
        self.assertTrue(any("examples/linker/custom_backend.py" in error for error in self.sdist(members)))

    def test_traversing_archive_member_is_rejected(self):
        members = self.wheel_members()
        members["../LICENSE"] = b"outside"
        self.assertTrue(any("invalid archive" in error for error in self.wheel(members)))


if __name__ == "__main__":
    unittest.main()
