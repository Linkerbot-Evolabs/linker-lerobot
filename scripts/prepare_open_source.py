#!/usr/bin/env python3
"""Audit tracked release content; optionally create a local, review-only snapshot.

This tool does not change Git state, grant licenses, publish, or inspect secrets
outside the selected source tree. Findings never contain matching source text.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

import tomllib

SCHEMA = "linker_open_source_preparation_v2"
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_MEMBER_BYTES = 16 * 1024 * 1024
MAX_ARCHIVE_BYTES = 128 * 1024 * 1024
MAX_ARCHIVE_DEPTH = 2
REVIEW_SCHEMA = "linker_open_source_technical_review_v1"
REVIEWABLE_CATEGORIES = frozenset(
    {
        "private_path_or_host",
        "legacy_name",
        "sdk_payload_candidate",
        "model_data_or_binary_candidate",
        "dependency_source_review_required",
    }
)
EXCLUDED_PREFIXES = ("docs/archive/", "docs/linker_lerobot/archive/")
WITHHELD = frozenset(
    {
        "rokae_hardware",
        "rokae_sdk_vendor",
        "test_recovery_finish.cpp",
        "GPT-as-Policy",
        "Dockerfile.internal",
        "framework.env.snippet",
        "internal-o6-acceptance.md",
        ".gitlab-ci.yml",
    }
)
# Legacy SO-100 TD3+BC/VINE material is excluded from public-release audits when
# present. The private/legacy branch retains it; this public snapshot has removed it.
DEFERRED_PATHS = (
    "reproduction/",
    "tools/legacy_rl/",
    "tests/rl/test_td3bc_data_pipeline.py",
    "tests/rl/test_formal_eval_policy.py",
    "tests/rl/test_vine_online_pipeline.py",
    "tests/scripts/test_portable_reproduction_paths.py",
)
DATE = re.compile(r"20\d{6}")
ARTIFACT_SUFFIXES = {
    ".safetensors",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".engine",
    ".mcap",
    ".h5",
    ".hdf5",
    ".parquet",
    ".bag",
    ".db3",
    ".npy",
    ".npz",
    ".mp4",
    ".whl",
    ".a",
    ".so",
    ".dll",
    ".exe",
}
RULES = (
    ("device_identity", re.compile(r"\b(?:C0|60)\.00\.\d{3,}\b|/dev/v4l/by-id/usb-" r"DECXIN")),
    ("personal_identity", re.compile(r"(?<!\d)\d{11}@[a-zA-Z0-9.-]+\.[a-zA-Z]+")),
    ("credential_candidate", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    (
        "credential_candidate",
        re.compile(
            r"\b(?:glpat-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,})\b"
        ),
    ),
    (
        "credential_candidate",
        re.compile(
            r"""(?i)\b(?:api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*["']([A-Za-z0-9+/=_-]{12,})["']"""
        ),
    ),
    (
        "private_path_or_host",
        re.compile(r"/home/(?!user(?:/|\b)|USER(?:/|\b)|example(?:/|\b))[A-Za-z0-9_.-]+/[^\s\"'<>]*"),
    ),
    ("private_path_or_host", re.compile(r"\bgitlab\.[A-Za-z0-9.-]*linkerbot[A-Za-z0-9.-]*\b")),
    (
        "private_path_or_host",
        re.compile(
            r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b"
        ),
    ),
    (
        "legacy_name",
        re.compile(
            r"\b(?:linker-(?:model-)?integration-20\d{6}|acceptance_[A-Za-z0-9_-]*20\d{6}|pi05-release-20\d{6}|integrate/pi05-vine-20\d{6})\b"
        ),
    ),
)


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def protected(path: str) -> bool:
    name = PurePosixPath(path).name.lower()
    return (
        path.startswith(("provenance/", "docs/provenance/"))
        or name.startswith(("license", "licence", "notice", "copying"))
        or name in {"sources.md", "upstream-files.json"}
    )


def excluded_reason(path: str) -> str | None:
    # Match the retired internal package without publishing its name.
    if any(
        sha256(part.encode()) == "0ab2868ca54b4a9df21368383ca35d92153370cfd873e388e352bbc874913fa5"
        for part in PurePosixPath(path).parts
    ):
        return "retired_package"
    if WITHHELD.intersection(PurePosixPath(path).parts) or path.startswith("docs/ghr/"):
        return "withheld_source"
    if "framework-arm-recovery" in PurePosixPath(path).name:
        return "recovery_archive"
    if path.lower().endswith((".yaml", ".yml")) and "calibration" in PurePosixPath(path).parts:
        return "site_calibration"
    if protected(path):
        return None
    if path.startswith(EXCLUDED_PREFIXES):
        return "internal_archive"
    if path.startswith(DEFERRED_PATHS):
        return "deferred_from_first_release"
    parts = PurePosixPath(path).parts
    if (
        len(parts) > 2
        and parts[0] in {"config", "configs"}
        and parts[1] == "stations"
        and DATE.search(parts[2])
    ):
        return "dated_field_station"
    if path.startswith("docs/linker_lerobot/") and DATE.search(PurePosixPath(path).name):
        return "dated_field_document"
    return None


def finding(findings: list, category: str, path: str, **details) -> None:
    findings.append({"category": category, "path": path, **details})


def safe_relative(name: str) -> bool:
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts and "\\" not in name


def scan_bytes(path: str, data: bytes, findings: list, archive_licenses: list, *, depth: int = 0) -> None:
    parts = PurePosixPath(path).parts
    member = path.rsplit("!/", 1)[-1]
    # A source archive may put the whole tree below one or more wrapper folders.
    names = PurePosixPath(member).parts
    if excluded_reason(member) or (
        depth and any(excluded_reason("/".join(names[i:])) for i in range(1, len(names)))
    ):
        finding(findings, "withheld_content", path)
    if re.search(r"\.so\.\d+(?:\.\d+)*$", member) or data.startswith((b"\x7fELF", b"!<arch>\n")):
        finding(findings, "native_binary", path)
    if not protected(path) and (
        (
            any("sdk" in part.lower() for part in parts[:-1])
            and PurePosixPath(path).suffix.lower() in {".h", ".hpp", ".a", ".lib", ".so", ".dll"}
        )
        or ("sdk" in parts[-1].lower() and path.lower().endswith((".zip", ".tar.gz", ".tgz")))
    ):
        finding(findings, "sdk_payload_candidate", path)
    if PurePosixPath(path).suffix.lower() in ARTIFACT_SUFFIXES:
        finding(findings, "model_data_or_binary_candidate", path)
    text = data.decode("utf-8", errors="replace")
    if path.startswith(("provenance/", "docs/provenance/")) and re.search(
        r"internal-use gate|review/relicense|public-release gate", text
    ):
        finding(findings, "authorization_pending", path)
    for category, rule in RULES:
        if category in {"credential_candidate", "device_identity", "personal_identity"} and rule.search(path):
            finding(findings, category, path, redacted=True, location="filename")
    for category, rule in RULES:
        for match in rule.finditer(text):
            # Dependency pins contain dotted version numbers such as 10.x.y.z,
            # which are not host addresses. Keep URL/private-host rules active.
            if (
                category == "private_path_or_host"
                and path.lower().endswith(".lock")
                and re.fullmatch(r"\d+(?:\.\d+){3}", match.group())
            ):
                continue
            # Store location and a fingerprint only. Never echo credentials or lines.
            finding(
                findings,
                category,
                path,
                line=text.count("\n", 0, match.start()) + 1,
                redacted=True,
                match_sha256=sha256(match.group().encode()),
            )
    is_zip = zipfile.is_zipfile(io.BytesIO(data))
    archive_name = path.lower().endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".zip", ".whl"))
    is_tar = not is_zip and archive_name
    if not is_zip and not is_tar:
        return
    if depth >= MAX_ARCHIVE_DEPTH:
        finding(findings, "archive_scan_incomplete", path, reason="nesting_limit")
        return
    total = 0
    try:
        if is_zip:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for member in archive.infolist():
                    if member.is_dir():
                        continue
                    total += member.file_size
                    member_path = f"{path}!/{member.filename}"
                    if not safe_relative(member.filename) or stat.S_ISLNK(member.external_attr >> 16):
                        finding(findings, "unsafe_archive_member", path)
                        continue
                    if member.file_size > MAX_ARCHIVE_MEMBER_BYTES or total > MAX_ARCHIVE_BYTES:
                        finding(findings, "archive_scan_incomplete", member_path, reason="size_limit")
                        continue
                    if member.flag_bits & 1:
                        finding(findings, "archive_scan_incomplete", member_path, reason="encrypted")
                        continue
                    payload = archive.read(member)
                    if protected(member.filename):
                        archive_licenses.append({"path": member_path, "sha256": sha256(payload)})
                    scan_bytes(member_path, payload, findings, archive_licenses, depth=depth + 1)
        else:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
                for member in archive:
                    if member.isdir():
                        continue
                    member_path = f"{path}!/{member.name}"
                    if not safe_relative(member.name) or not member.isfile():
                        finding(findings, "unsafe_archive_member", path)
                        continue
                    total += member.size
                    if member.size > MAX_ARCHIVE_MEMBER_BYTES or total > MAX_ARCHIVE_BYTES:
                        finding(findings, "archive_scan_incomplete", member_path, reason="size_limit")
                        continue
                    stream = archive.extractfile(member)
                    payload = stream.read(MAX_ARCHIVE_MEMBER_BYTES + 1)
                    if protected(member.name):
                        archive_licenses.append({"path": member_path, "sha256": sha256(payload)})
                    scan_bytes(member_path, payload, findings, archive_licenses, depth=depth + 1)
    except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile, RuntimeError):
        finding(findings, "archive_scan_incomplete", path, reason="invalid_archive")


def submodule_urls(root: Path) -> dict[str, str]:
    if not (root / ".gitmodules").is_file():
        return {}
    result = {}
    try:
        lines = git(
            root, "config", "--file", ".gitmodules", "--get-regexp", r"submodule\..*\.path"
        ).splitlines()
        for line in lines:
            key, path = line.split(" ", 1)
            result[path] = git(root, "config", "--file", ".gitmodules", "--get", key[:-4] + "url").strip()
    except subprocess.CalledProcessError:
        return {}
    return result


def audit(root: Path) -> dict:
    root = root.resolve()
    findings, manifest, excluded, licenses, archives, submodules = [], [], [], [], [], []
    urls = submodule_urls(root)
    records = [record for record in git(root, "ls-files", "--stage", "-z").split("\0") if record]
    index_paths = {record.split("\t", 1)[1] for record in records}
    allowed_links = {}
    alias_manifest = "configs/path_aliases.json"
    if (root / alias_manifest).exists():
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from linker_lerobot.config_paths import load_path_aliases, validate_path_aliases

        try:
            aliases = load_path_aliases(root)
            validate_path_aliases(root)
            allowed_links = {**aliases.get("aliases", {}), **aliases.get("source_links", {})}
            if alias_manifest not in index_paths:
                finding(findings, "alias_policy_untracked", alias_manifest)
        except (OSError, ValueError):
            finding(findings, "invalid_alias_policy", alias_manifest)
    for record in records:
        if not record:
            continue
        header, path = record.split("\t", 1)
        mode, oid, stage = header.split()
        if stage != "0" or not safe_relative(path):
            finding(findings, "invalid_index_entry", path)
            continue
        reason = excluded_reason(path)
        if reason:
            excluded.append({"path": path, "reason": reason})
            finding(findings, "withheld_content", path, reason=reason)
            continue
        source = root / path
        if mode == "160000":
            url = urls.get(path, "")
            public_url = bool(
                re.fullmatch(
                    r"https://(?:github\.com|gitlab\.com|codeberg\.org)/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?",
                    url,
                )
            )
            submodules.append(
                {
                    "path": path,
                    "commit": oid,
                    "url": url if public_url else "[redacted: review .gitmodules]",
                    "public_host": public_url,
                    "remote_visibility_verified": False,
                }
            )
            manifest.append({"path": path, "mode": mode, "gitlink_commit": oid})
            if not public_url:
                finding(findings, "nonpublic_submodule_url", path)
            continue
        if not source.exists() and not source.is_symlink():
            finding(findings, "missing_tracked_file", path)
            continue
        if mode == "120000" or source.is_symlink():
            expected = allowed_links.get(path)
            if not source.is_symlink():
                finding(findings, "unsafe_symlink", path, reason="index_link_replaced_by_real_file")
                continue
            target = os.readlink(source)
            resolved = source.resolve()
            if (
                expected is None
                or os.path.isabs(target)
                or not resolved.is_relative_to(root)
                or resolved != (root / expected).resolve()
                or target != os.path.relpath(root / expected, source.parent)
                or not resolved.exists()
            ):
                finding(findings, "unsafe_symlink", path, reason="not_an_approved_internal_alias")
                continue
            payload = target.encode()
            manifest.append(
                {
                    "path": path,
                    "mode": "120000",
                    "bytes": len(payload),
                    "sha256": sha256(payload),
                    "canonical_target": expected,
                }
            )
            continue
        if not source.is_file() or not source.resolve().is_relative_to(root):
            finding(findings, "unsafe_source_path", path)
            continue
        if source.stat().st_size > MAX_FILE_BYTES:
            finding(findings, "file_scan_incomplete", path, reason="size_limit")
            continue
        payload = source.read_bytes()
        manifest.append({"path": path, "mode": mode, "bytes": len(payload), "sha256": sha256(payload)})
        if protected(path):
            licenses.append({"path": path, "sha256": sha256(payload)})
        scan_bytes(path, payload, findings, archives)
    selected_paths = {item["path"] for item in manifest}
    for item in manifest:
        if item["mode"] == "120000":
            target = item["canonical_target"]
            if target not in selected_paths and not any(
                name.startswith(target + "/") for name in selected_paths
            ):
                finding(
                    findings, "unsafe_symlink", item["path"], reason="target_missing_from_public_selection"
                )
    # A local review snapshot must preserve pending-review blockers; deleting one
    # notice is not proof of permission. The generic glob keeps the gate usable
    # without naming any internal component.
    for pending in sorted(root.glob("NOTICE.*pending*")):
        finding(findings, "authorization_pending", pending.name)
    dependencies = []
    pyproject = root / "pyproject.toml"
    if any(item["path"] == "pyproject.toml" for item in manifest):
        try:
            project = tomllib.loads(pyproject.read_text())["project"]
            groups = {"default": project.get("dependencies", []), **project.get("optional-dependencies", {})}
            for group, requirements in groups.items():
                for requirement in requirements:
                    package = re.match(r"[A-Za-z0-9_.-]+", requirement)
                    dependencies.append(
                        {
                            "group": group,
                            "package": package.group() if package else "[review declaration]",
                            "source_file": "pyproject.toml",
                            "license_verified": False,
                        }
                    )
                    if "://" in requirement or "git@" in requirement:
                        finding(
                            findings,
                            "dependency_source_review_required",
                            "pyproject.toml",
                            match_sha256=sha256(requirement.encode()),
                        )
        except (ValueError, KeyError, TypeError):
            finding(findings, "dependency_scan_incomplete", "pyproject.toml")
    untracked = [
        name for name in git(root, "ls-files", "--others", "--exclude-standard", "-z").split("\0") if name
    ]
    component_inventory = check_component_inventory(root, findings, index_paths)
    if component_inventory["present"] and "provenance/components.json" not in index_paths:
        finding(findings, "component_inventory_untracked", "provenance/components.json")
    content_hashes = {item["path"]: item.get("sha256") for item in manifest}
    for item in findings:
        item["file_sha256"] = content_hashes.get(item["path"].split("!/", 1)[0])
        item["finding_fingerprint"] = sha256(json.dumps(item, sort_keys=True, separators=(",", ":")).encode())
    # Repeated identical matches on one line are one content-bound review item.
    findings = list({item["finding_fingerprint"]: item for item in findings}.values())
    source_tree_sha256 = sha256(
        json.dumps(
            sorted(manifest, key=lambda item: item["path"]), sort_keys=True, separators=(",", ":")
        ).encode()
    )
    return {
        "schema": SCHEMA,
        "source_tree_sha256": source_tree_sha256,
        "component_inventory": component_inventory,
        "source_commit": git(root, "rev-parse", "HEAD").strip(),
        "selection": "Git index paths, current working-tree bytes; untracked content excluded",
        "review_only": True,
        "technical_ready": not any(item["category"] != "authorization_pending" for item in findings),
        "public_ready": not findings and component_inventory["present"],
        "publication_notes": [
            "A component inventory with recorded authorization evidence is required for public verification.",
            "Evidence records are supplied by reviewers; this tool cannot establish their legal authority.",
        ],
        "manifest": sorted(manifest, key=lambda item: item["path"]),
        "excluded": excluded,
        "untracked_count": len(untracked),
        "untracked_paths": untracked,
        "findings": findings,
        "third_party_inventory": {
            "license_and_provenance_files": licenses,
            "archive_license_files": archives,
            "submodules": submodules,
            "declared_python_dependencies": dependencies,
            "legal_approval_verified": False,
        },
        "limits": {
            "file_bytes": MAX_FILE_BYTES,
            "archive_member_bytes": MAX_ARCHIVE_MEMBER_BYTES,
            "archive_bytes": MAX_ARCHIVE_BYTES,
            "archive_depth": MAX_ARCHIVE_DEPTH,
        },
    }


def check_component_inventory(root: Path, findings: list, tracked: set[str]) -> dict:
    """Validate recorded evidence without asserting the legal authority of its author."""
    path = root / "provenance/components.json"
    if not path.exists():
        return {"present": False, "legal_approval_verified": False}
    try:
        inventory = json.loads(path.read_text())
        if inventory.get("schema") != "linker_component_inventory_v1":
            raise ValueError("Invalid component inventory schema")
        components = inventory["components"]
        if not isinstance(components, list) or not components:
            raise ValueError("Empty component inventory")
        ids = set()
        for component in components:
            required = {
                "id",
                "paths",
                "source",
                "revision",
                "license",
                "evidence",
                "authorization_status",
                "distributions",
            }
            if not isinstance(component, dict) or not required <= component.keys():
                raise ValueError("Invalid component entry")
            if not isinstance(component["id"], str) or not component["id"] or component["id"] in ids:
                raise ValueError("Duplicate or missing component id")
            ids.add(component["id"])
            for field in ("paths", "evidence", "distributions"):
                if (
                    not isinstance(component[field], list)
                    or not component[field]
                    or not all(isinstance(value, str) and value.strip() for value in component[field])
                ):
                    raise ValueError("Empty component field")
            for field in ("source", "revision", "license"):
                if not isinstance(component[field], str) or not component[field].strip():
                    raise ValueError("Empty component description")
            for scope in component["paths"]:
                if not safe_relative(scope) or not any(
                    path == scope or path.startswith(scope.rstrip("/") + "/") for path in tracked
                ):
                    raise ValueError("Component scope has no tracked source")
            for evidence in component["evidence"]:
                if (
                    not isinstance(evidence, str)
                    or not safe_relative(evidence)
                    or evidence not in tracked
                    or not (root / evidence).resolve().is_relative_to(root)
                    or not (root / evidence).is_file()
                    or not (root / evidence).stat().st_size
                ):
                    raise ValueError("Missing component evidence")
            status = component["authorization_status"]
            if status not in {"pending", "review_required", "upstream_license_recorded", "owner_authorized"}:
                raise ValueError("Invalid authorization status")
            if status in {"pending", "review_required"}:
                finding(
                    findings, "authorization_pending", "provenance/components.json", component=component["id"]
                )
            if status == "owner_authorized":
                approval = component.get("authorization_evidence")
                reviewer = component.get("authorization_reviewed_by")
                # Only a reference belongs in the public inventory. Private ownership
                # evidence may stay outside the repository; its authority is human-reviewed.
                if not all(isinstance(value, str) and value.strip() for value in (approval, reviewer)):
                    raise ValueError("Owner authorization requires an evidence reference and reviewer")
        scopes = [scope.rstrip("/") for component in components for scope in component["paths"]]
        uncovered = [
            path
            for path in sorted(tracked)
            if path.startswith(("src/", "scripts/", "third_party/", "web/src/", "web/public/"))
            and not any(path == scope or path.startswith(scope + "/") for scope in scopes)
        ]
        if uncovered:
            finding(findings, "component_inventory_incomplete", "provenance/components.json", paths=uncovered)
        return {"present": True, "components": components, "legal_approval_verified": False}
    except (OSError, ValueError, KeyError, TypeError):
        finding(findings, "component_inventory_invalid", "provenance/components.json")
        return {"present": True, "valid": False, "legal_approval_verified": False}


def bind_distributions(report: dict, directory: Path, root: Path) -> None:
    """Bind the report to checked artifact bytes; hashes are technical evidence only."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from check_distribution import check_artifact

    paths = sorted([*directory.glob("*.whl"), *directory.glob("*.tar.gz")])
    problems = []
    if len(paths) != 2 or sum(path.suffix == ".whl" for path in paths) != 1:
        problems.append("Exactly one wheel and one sdist are required")
    if directory.is_dir() and any(path not in paths or path.is_symlink() for path in directory.iterdir()):
        problems.append("Unexpected distribution directory contents")
    artifacts = []
    for path in paths:
        before = path.read_bytes()
        problems.extend(check_artifact(path, root))
        if path.read_bytes() != before:
            problems.append(f"{path.name}: changed during validation")
        artifacts.append({"name": path.name, "bytes": len(before), "sha256": sha256(before)})
    if report["untracked_count"]:
        # Build backends can include untracked source files; a Git-index audit cannot
        # attest to those inputs. Ignored build outputs do not appear in this list.
        problems.append("Untracked checkout content must be reviewed before distribution verification")
    if git(root, "status", "--porcelain", "--untracked-files=no").strip():
        problems.append("Build from a clean checkout of the release commit")
    report["distributions"] = artifacts
    report["distribution_errors"] = problems
    if problems:
        report["technical_ready"] = False
        report["public_ready"] = False


def apply_technical_reviews(report: dict, decisions: dict) -> None:
    """Apply explicit content-bound technical review; never waive authorization."""
    if (
        not isinstance(decisions, dict)
        or decisions.get("schema") != REVIEW_SCHEMA
        or not isinstance(decisions.get("reviews"), list)
    ):
        raise ValueError("Invalid technical review schema")
    findings = report["findings"]
    by_fingerprint = {item["finding_fingerprint"]: item for item in findings}
    errors = []
    for index, review in enumerate(decisions["reviews"]):
        required = {"path", "file_sha256", "category", "finding_fingerprint", "reviewer", "reason"}
        if not isinstance(review, dict) or set(review) != required:
            errors.append({"index": index, "reason": "review_fields_invalid"})
            continue
        if not all(isinstance(review[key], str) and review[key].strip() for key in required):
            errors.append({"index": index, "reason": "review_fields_invalid"})
            continue
        if review["category"] not in REVIEWABLE_CATEGORIES:
            errors.append({"index": index, "reason": "category_cannot_be_waived"})
            continue
        item = by_fingerprint.get(review["finding_fingerprint"])
        if item is None or any(item.get(key) != review[key] for key in ("path", "file_sha256", "category")):
            errors.append({"index": index, "reason": "finding_or_content_changed"})
            continue
        if item.get("review_status") == "accepted":
            errors.append({"index": index, "reason": "duplicate_review"})
            continue
        item["review_status"] = "accepted"
        item["technical_review"] = {"reviewer": review["reviewer"], "reason": review["reason"]}
    report["technical_review_errors"] = errors
    report["technical_ready"] = not errors and all(
        item["category"] == "authorization_pending" or item.get("review_status") == "accepted"
        for item in findings
    )
    report["public_ready"] = (
        report["technical_ready"]
        and report["component_inventory"]["present"]
        and not any(item["category"] == "authorization_pending" for item in findings)
    )


def redact(value):
    """Remove candidate credentials even when a tracked filename contains one."""
    if isinstance(value, dict):
        return {key: redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        for category, rule in RULES:
            if category in {"credential_candidate", "device_identity", "personal_identity"}:
                value = rule.sub("[redacted]", value)
    return value


def snapshot(root: Path, output: Path, report: dict) -> None:
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("Output directory must not exist")
    if output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Snapshot output must be outside the source repository")
    unsafe = {
        "credential_candidate",
        "unsafe_symlink",
        "unsafe_source_path",
        "unsafe_archive_member",
        "invalid_index_entry",
        "missing_tracked_file",
        "file_scan_incomplete",
        "archive_scan_incomplete",
        "model_data_or_binary_candidate",
        "sdk_payload_candidate",
        "invalid_alias_policy",
        "alias_policy_untracked",
    }
    if report.get("technical_review_errors") or any(
        item["category"] in unsafe and item.get("review_status") != "accepted" for item in report["findings"]
    ):
        raise ValueError(
            "Snapshot withheld: unresolved credential, binary, missing-file or unsafe-content candidates"
        )
    output.mkdir(parents=True, exist_ok=False)
    tree = output / "source"
    tree.mkdir()
    for item in report["manifest"]:
        if item["mode"] == "160000":
            continue
        source, target = root / item["path"], tree / item["path"]
        payload = os.readlink(source).encode() if item["mode"] == "120000" else source.read_bytes()
        if sha256(payload) != item["sha256"]:
            raise ValueError("Source changed after audit; partial snapshot must not be released")
        target.parent.mkdir(parents=True, exist_ok=True)
        if item["mode"] == "120000":
            target.symlink_to(payload.decode())
        else:
            target.write_bytes(payload)
            target.chmod(0o755 if item["mode"] == "100755" else 0o644)
    (output / "audit.json").write_text(json.dumps(redact(report), ensure_ascii=False, indent=2) + "\n")
    (output / "submodules.lock.json").write_text(
        json.dumps(report["third_party_inventory"]["submodules"], indent=2) + "\n"
    )
    (output / "README.txt").write_text(
        "LOCAL REVIEW SNAPSHOT. No publication or licensing approval has occurred.\n"
        "source/ omits Git history and submodule contents. Restore each pinned gitlink before building.\n"
        "Read audit.json, resolve every finding, obtain written authorization, and rerun --verify-public.\n"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="Create a local review snapshot in a new directory")
    parser.add_argument("--verify-public", action="store_true", help="Fail if any release finding remains")
    parser.add_argument(
        "--dist-dir", type=Path, help="Validate wheel/sdist and bind their hashes to this report"
    )
    parser.add_argument(
        "--technical-reviews",
        type=Path,
        help="Explicit candidate/content-bound technical decisions; never licensing approval",
    )
    args = parser.parse_args(argv)
    try:
        report = audit(args.root)
        if args.technical_reviews:
            apply_technical_reviews(report, json.loads(args.technical_reviews.read_text()))
        if args.dist_dir:
            bind_distributions(report, args.dist_dir, args.root.resolve())
        print(json.dumps(redact(report), ensure_ascii=False, indent=2))
        if args.verify_public and not report["public_ready"]:
            return 1
        if args.output:
            snapshot(args.root.resolve(), args.output, report)
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        # Avoid echoing subprocess stderr or arbitrary source text.
        print(
            json.dumps(
                {
                    "schema": SCHEMA,
                    "error": type(error).__name__,
                    "message": str(error)
                    if isinstance(error, ValueError)
                    else "Repository audit could not complete",
                }
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
