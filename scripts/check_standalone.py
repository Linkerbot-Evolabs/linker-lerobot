#!/usr/bin/env python3
"""Check supported entrypoints and local documentation without importing the project.

Source provenance, historical documents and rejection tests may name old protocols.
Only actual Python imports and executable/configuration paths are forbidden.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ARCHIVE_PARTS = {"archive", "provenance", "__pycache__", "node_modules", "static"}
SCRIPT_SUFFIXES = {
    ".sh",
    ".py",
    ".ts",
    ".yml",
    ".yaml",
    ".toml",
    ".cpp",
    ".hpp",
    ".h",
    ".xml",
    ".json",
    ".cmake",
}
# Store only SHA-256 fingerprints of the internal identifiers. The public tree
# must not need to spell the internal project or package names to reject them.
LEGACY_MODULE_SHA256 = frozenset(
    {
        "0ab2868ca54b4a9df21368383ca35d92153370cfd873e388e352bbc874913fa5",
        "b00598e0e41204923374abf0b611fd930801783023741fe878513feb7889f9b6",
        "10a0315d3ac3fbdbd09392a8a4e349a0dd5724ba0c45a7010891b6455f5cd2b9",
    }
)
BLOCKED_TOKEN_SHA256 = LEGACY_MODULE_SHA256 | frozenset(
    {
        "76990ae5849a7e260bb103e1b3f1383a00e1b61b89874bbb6706e42205446665",
        "382f0ed53d535ebcc87761553b41e7e5a51765d655969e8493715a533e040f84",
        "ea273c77f811ea0e63678e83cdd4ccf956287d68f85ace9b67e5e95818b0a411",
        "3d926ab633cbd631161017ffc998b18e12e5f4e582ac2c2d76005da2f8748fe5",
        "c6731328604b7fec9c787602b5d25028a2015993054636ace9f8260828287c43",
    }
)
TOKEN_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


# Match runnable paths/commands, not explanatory prose or source notices.
BAD_COMMANDS = (
    (re.compile(r"(?:^|[\s'\"/])\.venv/(?:bin|Scripts)/"), "project-local virtualenv executable"),
    (re.compile(r"\buv\s+(?:venv|sync|run)\b"), "implicit project virtualenv command"),
    (re.compile(r"\bdocker\s+(?:exec|run|build|compose|pull|push)\b"), "container runtime command"),
    (re.compile(r"\b(?:docker/[\w.-]+-action|docker/Dockerfile[\w.-]*)\b"), "removed container workflow"),
    (re.compile(r"\$PWD/python\b"), "nonexistent checkout Python executable"),
)
MARKDOWN_LINK = re.compile(r"\]\((<?[^\s)]+>?)(?:\s+[^)]*)?\)")


def supported_files(root: Path):
    for name in (
        "src/linker_lerobot",
        "scripts",
        ".github",
        "web/e2e",
        "tests/scripts",
        "config",
        "configs",
        "third_party/linker_pico_servo",
        "third_party/primitive/hand_gesture_primitives/hand_gesture_primitives",
    ):
        directory = root / name
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*")):
            if (
                path.is_file()
                and (path.suffix in SCRIPT_SUFFIXES or path.name == "CMakeLists.txt")
                and not ARCHIVE_PARTS.intersection(path.relative_to(root).parts)
            ):
                yield path
    if (root / "web").exists():
        yield from sorted((root / "web").glob("*.ts"))
    for name in ("Makefile", "pyproject.toml"):
        if (root / name).is_file():
            yield root / name


def bad_imports(path: Path, text: str):
    if path.suffix != ".py":
        return
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        yield exc.lineno or 1, f"invalid Python: {exc.msg}"
        return
    for node in ast.walk(tree):
        modules = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules = [node.module]
        elif isinstance(node, ast.Call) and node.args:
            function = node.func
            name = function.id if isinstance(function, ast.Name) else getattr(function, "attr", "")
            if (
                name in {"import_module", "__import__"}
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                modules = [node.args[0].value]
        for module in modules:
            if _sha256(module.split(".", 1)[0]) in LEGACY_MODULE_SHA256:
                yield getattr(node, "lineno", 1), f"legacy runtime import: {module}"


def markdown_files(root: Path):
    for name in ("README.md", "README.zh-CN.md", "CONTRIBUTING.md"):
        if (root / name).is_file():
            yield root / name
    for name in ("docs",):
        if (root / name).is_dir():
            yield from sorted((root / name).rglob("*.md"))


def check(root: Path) -> list[str]:
    problems = []
    for path in supported_files(root):
        text = path.read_text(encoding="utf-8")
        relative = path.relative_to(root)
        # This checker documents and tests the rejected patterns itself.
        if relative == Path("scripts/check_standalone.py"):
            continue
        for line, message in bad_imports(path, text):
            problems.append(f"{relative}:{line}: {message}")
        for number, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            for pattern, message in BAD_COMMANDS:
                if pattern.search(line):
                    problems.append(f"{relative}:{number}: {message}")
            if any(_sha256(token) in BLOCKED_TOKEN_SHA256 for token in TOKEN_PATTERN.findall(line)):
                problems.append(f"{relative}:{number}: internal-framework dependency or path")
            if relative.parts[:2] == (".github", "workflows") and re.match(r"\s*container:", line):
                problems.append(f"{relative}:{number}: CI must use a native runner")
            if "gh-action-pypi-publish@" in line or re.search(r"\bgh release create\b", line):
                problems.append(f"{relative}:{number}: automatic public package publication")

    for path in markdown_files(root):
        relative = path.relative_to(root)
        archived = "archive" in relative.parts
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not archived:
                for pattern, message in BAD_COMMANDS:
                    if pattern.search(line):
                        problems.append(f"{relative}:{number}: {message}")
            for match in MARKDOWN_LINK.finditer(line):
                target = match.group(1).strip("<>")
                if target.startswith(("#", "mailto:", "http:", "https:", "data:")):
                    continue
                parsed = urlsplit(target)
                if parsed.scheme or not parsed.path:
                    continue
                target_path = path.parent / unquote(parsed.path)
                if not target_path.exists():
                    problems.append(f"{relative}:{number}: missing link target: {target}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    problems = check(args.root.resolve())
    if problems:
        print("Standalone checks failed:")
        print("\n".join(problems))
        return 1
    print("Standalone entrypoint, runtime import and local documentation checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
