#!/usr/bin/env python3
"""Validate local Markdown links, API/config references and explicit offline examples.

Markers: ``<!-- api-ref: module:Class.method -->``,
``<!-- config-example: configs/example.json -->``, ``<!-- smoke: example-name -->``.
API signatures use ``<!-- api-signature: module:Class.method | (self, option=True) -->``.
API resolution parses source without importing ROS, SDKs or model libraries.
"""

from __future__ import annotations

import argparse
import ast
import copy
import html
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

INLINE_LINK = re.compile(r"\]\((<?[^\s)]+>?)(?:\s+[^)]*)?\)")
REFERENCE = re.compile(r"^\s*\[[^]]+\]:\s*(<?[^\s]+>?)", re.MULTILINE)
MARKER = re.compile(r"<!--\s*(api-ref|config-example|smoke):\s*(\S+)\s*-->")
SIGNATURE = re.compile(r"<!--\s*api-signature:\s*(\S+)\s*\|\s*(\([^\n]*\))\s*-->")
SMOKE_COMMANDS = {
    "mock-hardware-contract": ["docs/examples/hardware_contract.py"],
    "publication-audit-help": ["scripts/prepare_open_source.py", "--help"],
    "registered-mock-backend": ["examples/linker/custom_backend.py"],
}


def prose(text: str) -> str:
    """Blank fenced blocks so example syntax is not mistaken for live links/headings."""
    lines = []
    fence = None
    for line in text.splitlines():
        match = re.match(r"^\s*(`{3,}|~{3,})", line)
        if match:
            token = match.group(1)
            if fence is None:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = None
            lines.append("")
        else:
            lines.append("" if fence else line)
    return "\n".join(lines)


def anchors(text: str) -> set[str]:
    text = prose(text)
    result = set(re.findall(r"<(?:a|[a-z][\w-]*)\b[^>]*\bid=[\"']([^\"']+)[\"']", text, re.I))
    duplicates: dict[str, int] = {}
    for line in text.splitlines():
        match = re.match(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if not match:
            continue
        heading = re.sub(r"<[^>]+>", "", html.unescape(match.group(1)))
        heading = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", heading)
        slug = "".join(c for c in heading.lower() if c.isalnum() or c in "_ -").replace(" ", "-")
        count = duplicates.get(slug, 0)
        duplicates[slug] = count + 1
        result.add(f"{slug}-{count}" if count else slug)
    return result


def resolve_api(root: Path, reference: str) -> ast.AST | None:
    if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", reference):
        return None
    module, symbol = reference.split(":", 1)
    path = root / "src" / module.replace(".", "/")
    source = path.with_suffix(".py")
    if not source.is_file():
        source = path / "__init__.py"
    if not source.is_file():
        return None
    try:
        node = ast.parse(source.read_text())
        for name in symbol.split("."):
            found = None
            for item in node.body:
                if (
                    isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                    and item.name == name
                ):
                    found = item
                    break
                if isinstance(item, (ast.Assign, ast.AnnAssign)):
                    targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                    if any(isinstance(target, ast.Name) and target.id == name for target in targets):
                        found = item
                        break
            if found is None:
                return None
            node = found
        return node
    except (OSError, SyntaxError, AttributeError):
        return None


def check_api(root: Path, reference: str) -> bool:
    return resolve_api(root, reference) is not None


def check_signature(root: Path, reference: str, signature: str) -> bool:
    """Compare parameter kinds/defaults without evaluating annotations or defaults."""
    actual = resolve_api(root, reference)
    if not isinstance(actual, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    try:
        module = ast.parse(f"def documented{signature}:\n    pass\n")
    except SyntaxError:
        return False
    if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
        return False

    def normalized(arguments):
        arguments = copy.deepcopy(arguments)
        for node in ast.walk(arguments):
            if isinstance(node, ast.arg):
                node.annotation = None
                node.type_comment = None
        return ast.dump(arguments, include_attributes=False)

    return normalized(actual.args) == normalized(module.body[0].args)


def check(root: Path, *, smoke: bool = False, selected_examples: list[str] | None = None) -> list[str]:
    root = root.resolve()
    paths = sorted(root.glob("README*.md"))
    paths.extend(
        root / name for name in ("CONTRIBUTING.md", "third_party/README.md") if (root / name).exists()
    )
    paths.extend(sorted((root / "src/linker_lerobot/assets").glob("*.md")))
    paths.extend(sorted((root / "docs").rglob("*.md")))
    problems = []
    examples = set()
    for path in paths:
        text = path.read_text()
        clean = prose(text)
        label = path.relative_to(root)
        links = [match.group(1) for match in INLINE_LINK.finditer(clean)]
        links.extend(match.group(1) for match in REFERENCE.finditer(clean))
        for link in links:
            parsed = urlsplit(link.strip("<>"))
            if parsed.scheme or parsed.netloc:
                continue
            target = (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
            if not target.is_relative_to(root) or not target.exists():
                problems.append(f"{label}: missing or external local link: {link}")
            elif (
                parsed.fragment
                and target.suffix == ".md"
                and unquote(parsed.fragment) not in anchors(target.read_text())
            ):
                problems.append(f"{label}: missing Markdown anchor: {link}")
        for reference, signature in SIGNATURE.findall(clean):
            if not check_signature(root, reference, signature):
                problems.append(f"{label}: API signature/default mismatch: {reference} {signature}")
        for kind, reference in MARKER.findall(clean):
            if kind == "api-ref" and not check_api(root, reference):
                problems.append(f"{label}: unresolved API reference: {reference}")
            elif kind == "config-example":
                target = (root / reference).resolve()
                if not target.is_relative_to(root) or not target.is_file():
                    problems.append(f"{label}: missing config example: {reference}")
                    continue
                try:
                    if target.suffix == ".json":
                        value = json.loads(target.read_text())
                    elif target.suffix in {".yaml", ".yml"}:
                        import yaml

                        value = yaml.safe_load(target.read_text())
                    else:
                        raise ValueError("Config examples must be JSON or YAML")
                    if not isinstance(value, dict):
                        raise ValueError("Config example must be a mapping")
                except (ImportError, OSError, ValueError) as error:
                    problems.append(f"{label}: invalid config example {reference}: {type(error).__name__}")
                except Exception as error:
                    # PyYAML errors are not ValueError; avoid importing it for JSON-only docs.
                    if error.__class__.__module__.startswith("yaml"):
                        problems.append(f"{label}: invalid YAML config example: {reference}")
                    else:
                        raise
            elif kind == "smoke":
                if reference not in SMOKE_COMMANDS:
                    problems.append(f"{label}: unknown offline example: {reference}")
                else:
                    examples.add(reference)
    if selected_examples:
        for example in selected_examples:
            if example not in examples:
                problems.append(f"Selected offline example is not declared in documentation: {example}")
        examples &= set(selected_examples)
    if smoke and not problems:
        for example in sorted(examples):
            try:
                result = subprocess.run(
                    [sys.executable, *SMOKE_COMMANDS[example]],
                    cwd=root,
                    capture_output=True,
                    timeout=30,
                    check=False,
                )
                if result.returncode:
                    problems.append(f"Offline example failed: {example} (exit {result.returncode})")
            except (OSError, subprocess.TimeoutExpired) as error:
                problems.append(f"Offline example failed: {example} ({type(error).__name__})")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--smoke", action="store_true", help="Run only explicitly allowlisted offline examples"
    )
    parser.add_argument(
        "--example",
        action="append",
        choices=sorted(SMOKE_COMMANDS),
        help="Select a documented offline example; requires --smoke",
    )
    args = parser.parse_args()
    if args.example and not args.smoke:
        parser.error("--example requires --smoke")
    problems = check(args.root, smoke=args.smoke, selected_examples=args.example)
    if problems:
        print("\n".join(problems))
        return 1
    print("Local documentation, API references and configuration examples passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
