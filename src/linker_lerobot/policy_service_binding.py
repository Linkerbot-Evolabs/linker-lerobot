"""Bind a web-session policy config to the model service that is already serving.

``start_policy_model.py`` exports the checkpoint it actually serves into a hashed
cache directory and refuses client requests that name a different
``pretrained_name_or_path`` (``fixed_policy_setup``).  The CLI rewrites the client
config from the ready report before connecting; the browser must do the same so
operators never have to copy derived paths by hand.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from linker_lerobot.diagnostics import ROOT

logger = logging.getLogger(__name__)

# Fields owned by the persistent model process; a browser client may not change them.
SERVICE_OWNED_FIELDS = ("checkpoint", "tokenizer", "device", "dtype")


def _ready_reports(address: str) -> list[dict]:
    reports = []
    for path in sorted((ROOT / "outputs/pi05-service").glob("*/server.json"), reverse=True):
        try:
            report = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if report.get("state") != "ready" or report.get("address") != address:
            continue
        if not report.get("fixed_policy_setup"):
            continue
        reports.append({**report, "report_path": str(path)})
    return reports


def ready_service_policy(address: str | None = None) -> dict | None:
    """Return the policy config the ready service serves, or ``None``.

    Web sessions can omit ``policy`` entirely: the browser only needs to say
    "use the model service on this address" and the hosted contract is adopted.
    """
    address = address or "127.0.0.1:8081"
    for report in _ready_reports(address):
        session_config = report.get("settings", {}).get("session_config")
        if not isinstance(session_config, str) or not session_config:
            continue
        try:
            policy = json.loads(Path(session_config).read_text())["policy"]
        except (OSError, ValueError, KeyError):
            continue
        if isinstance(policy, dict) and policy.get("backend") == "rpc":
            return policy
    return None


def _same_model(policy: dict, trained: dict, served: str) -> bool:
    """Decide whether the submitted config describes the model the service serves.

    Two independent signals: the training dataset must match, or the served cache's
    ``model.safetensors`` must resolve to the submitted checkpoint's weights. When
    neither holds the submission is left untouched so unrelated sessions (other
    checkpoints, tests, diagnostics) are never rewritten against a stranger service.
    """
    submitted_data = policy.get("dataset_info")
    trained_data = trained.get("dataset_info")
    if submitted_data and trained_data:
        try:
            if Path(submitted_data).expanduser().resolve() == Path(trained_data).expanduser().resolve():
                return True
        except OSError:
            pass
    submitted = policy.get("checkpoint")
    if isinstance(submitted, str) and submitted:
        served_weights = Path(served, "model.safetensors")
        submitted_weights = Path(submitted, "model.safetensors")
        try:
            if served_weights.is_symlink() and submitted_weights.exists():
                return served_weights.resolve() == submitted_weights.resolve()
        except OSError:
            return False
    return False


def bind_ready_service(policy: dict) -> tuple[dict, dict | None]:
    """Return the policy config rewritten to match the ready service, plus its report.

    Only RPC backends bound to the same model are rewritten; anything else is
    returned unchanged and left for the service itself to accept or reject.
    """
    if not isinstance(policy, dict) or policy.get("backend") != "rpc":
        return policy, None
    address = policy.get("server_address") or "127.0.0.1:8081"
    reports = _ready_reports(address)
    if not reports:
        return policy, None
    report = reports[0]
    session_config = report.get("settings", {}).get("session_config")
    if not isinstance(session_config, str) or not session_config:
        return policy, None
    source = Path(session_config)
    try:
        trained = json.loads(source.read_text())["policy"]
    except (OSError, ValueError, KeyError):
        return policy, None
    served = trained.get("checkpoint")
    if not isinstance(served, str) or not Path(served, "config.json").is_file():
        return policy, None
    if not _same_model(policy, trained, served):
        return policy, None
    bound = dict(policy)
    for key in SERVICE_OWNED_FIELDS:
        if trained.get(key) is not None:
            bound[key] = trained[key]
    if bound.get("checkpoint") != policy.get("checkpoint"):
        logger.info(
            "policy checkpoint bound to the ready service: %s -> %s",
            policy.get("checkpoint"),
            bound["checkpoint"],
        )
    return bound, report
