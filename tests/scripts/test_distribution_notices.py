"""Source distributions must preserve the governance pages linked by their README."""

import unittest

from tests.scripts import test_distribution_resources as resources


class SourceGovernanceTests(unittest.TestCase):
    def setUp(self):
        self.fixture = resources.DistributionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def source_members(self):
        return {"fixture-1/" + name: data for name, data in self.fixture.files.items()}

    def test_each_root_governance_page_is_required(self):
        for name in resources.distribution.SDIST_ROOT_DOCUMENTS:
            with self.subTest(document=name):
                members = self.source_members()
                del members["fixture-1/" + name]
                errors = self.fixture.sdist(members)
                self.assertTrue(any(f"missing or empty fixture-1/{name}" in error for error in errors))

    def test_governance_page_cannot_be_replaced_with_different_text(self):
        members = self.source_members()
        members["fixture-1/CONTRIBUTING.md"] = b"Outdated contribution instructions\n"
        errors = self.fixture.sdist(members)
        self.assertTrue(
            any("content differs from source: fixture-1/CONTRIBUTING.md" in error for error in errors)
        )

    def test_nested_document_cannot_satisfy_missing_root_document(self):
        members = self.source_members()
        members["fixture-1/docs/SECURITY.md"] = members.pop("fixture-1/SECURITY.md")
        errors = self.fixture.sdist(members)
        self.assertTrue(any("missing or empty fixture-1/SECURITY.md" in error for error in errors))

    def test_documented_constraint_must_be_shipped_with_the_guide(self):
        name = "docs/development/nested.md"
        text = b"[release](../../constraints/hand-gesture-release.json)\n"
        self.fixture.files[name] = text
        (self.fixture.root / name).write_bytes(text)
        constraint = self.fixture.root / "constraints/hand-gesture-release.json"
        constraint.parent.mkdir()
        constraint.write_text('{"version": "fixture"}')
        errors = self.fixture.sdist(self.source_members())
        self.assertTrue(
            any("source documentation" in error and "hand-gesture-release.json" in error for error in errors)
        )


if __name__ == "__main__":
    unittest.main()
