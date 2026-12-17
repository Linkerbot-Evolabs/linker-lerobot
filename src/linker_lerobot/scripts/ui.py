"""``linker-lerobot-ui``: serve the web workbench (FastAPI + built Vue SPA)."""

from __future__ import annotations

import argparse
import ipaddress
import logging
import os
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import NoReturn

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
WILDCARD_HOSTS = frozenset({"0.0.0.0", "::"})


def _normalize_allowed_host(value: str) -> str:
    """Normalize an IP literal to the Host-header spelling TrustedHost expects."""
    value = value.strip()
    if not value:
        return value
    candidate = value[1:-1] if value.startswith("[") and value.endswith("]") else value
    try:
        address = ipaddress.ip_address(candidate)
    except ValueError:
        return value
    if isinstance(address, ipaddress.IPv6Address):
        return f"[{address}]"
    return str(address)


def remote_allowed_hosts(
    host: str, allowed: list[str] | None = None, configured: str | None = None
) -> list[str]:
    """Return the Host headers accepted for a remote bind.

    A concrete bind address is accepted automatically. Wildcard binds have no
    usable Host header, so callers must name every public host explicitly.
    IPv6 literals are bracketed to match Starlette's TrustedHost comparison.
    """
    hosts = [_normalize_allowed_host(value) for value in (allowed or []) if value.strip()]
    hosts.extend(_normalize_allowed_host(value) for value in (configured or "").split(",") if value.strip())
    if host not in WILDCARD_HOSTS:
        hosts.append(_normalize_allowed_host(host))
    return list(dict.fromkeys(hosts))


def _exit_now(code: int) -> NoReturn:
    """Flush log streams, then leave without joining the lingering threads."""
    logging.shutdown()
    for stream in (sys.stdout, sys.stderr):
        with suppress(OSError, ValueError):  # a closed or broken pipe must not block exit
            stream.flush()
    os._exit(code)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind address (default loopback; the API can move robots — do not expose publicly)",
    )
    ap.add_argument(
        "--allow-remote",
        action="store_true",
        help="allow a non-loopback --host; the API has no authentication, so put an authenticating proxy in front",
    )
    ap.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        metavar="HOST",
        help="Host header accepted with --allow-remote; repeatable. Required with a wildcard --host.",
    )
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--data-root", default=None, help="default ~/linker-lerobot/data or $LINKER_DATA_ROOT")
    ap.add_argument(
        "--mock", action="store_true", help="enable mock devices + synthetic camera (LINKER_MOCK=1)"
    )
    ap.add_argument("--reload", action="store_true")
    ap.add_argument("--log-level", default="info")
    ap.add_argument(
        "--ros-transport",
        choices=("system", "udp"),
        default="system",
        help="system: keep DDS settings; udp: Fast DDS UDPv4 with 4 MiB buffers for raw images",
    )
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if not args.host:
        ap.error("--host must not be empty")
    allowed_hosts = remote_allowed_hosts(
        args.host, args.allowed_host, os.environ.get("LINKER_WEB_ALLOWED_HOSTS")
    )
    if args.host not in LOOPBACK_HOSTS:
        if not args.allow_remote:
            ap.error(
                "Refusing non-loopback --host without --allow-remote: this API has no authentication and can command robots."
            )
        if not allowed_hosts:
            ap.error(
                "A wildcard --host needs at least one --allowed-host (or LINKER_WEB_ALLOWED_HOSTS) "
                "so remote requests can pass the TrustedHost check."
            )
        os.environ["LINKER_WEB_ALLOWED_HOSTS"] = ",".join(allowed_hosts)
        logging.warning(
            "Binding to %s with allowed Host(s) %s: this API has no authentication and can command robots. "
            "Put an authenticating proxy in front of it.",
            args.host,
            ", ".join(allowed_hosts),
        )
    elif args.allowed_host or os.environ.get("LINKER_WEB_ALLOWED_HOSTS", "").strip():
        # A loopback bind behind a reverse proxy still needs the forwarded Host.
        if allowed_hosts:
            os.environ["LINKER_WEB_ALLOWED_HOSTS"] = ",".join(allowed_hosts)
    if args.mock:
        os.environ["LINKER_MOCK"] = "1"
    if args.data_root:
        os.environ["LINKER_DATA_ROOT"] = str(Path(args.data_root).expanduser())
    if os.environ.get("LINKER_SIM_STATION") == "1":
        pose_root = (
            os.environ.get("LINKER_STATION_DIR")
            or os.environ.get("STATION_DIR")
            or os.environ["LINKER_DATA_ROOT"]
        )
        os.environ.setdefault("HAND_GESTURE_POSE_DIR", str(Path(pose_root).expanduser() / "poses"))
    from linker_lerobot.ros2.transport import configure_ros_transport

    try:
        configure_ros_transport(args.ros_transport)
    except ValueError as exc:
        ap.error(str(exc))
    from linker_lerobot.web import watchdog

    # The app arms the loop watchdog at startup (it needs the running loop, and a
    # --reload worker gets its own); these switches only have to survive the fork.
    os.environ.setdefault(watchdog.WATCHDOG_ENV, "1")
    os.environ.setdefault(watchdog.DUMP_DIR_ENV, str(watchdog.hang_dump_dir()))
    import uvicorn

    exit_code = 0
    launched_at = time.monotonic()
    try:
        uvicorn.run(
            "linker_lerobot.web.app:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=args.reload,
            log_level=args.log_level,
        )
    except SystemExit as exc:  # uvicorn's own exit path, e.g. a busy port
        exit_code = exc.code if isinstance(exc.code, int) else 1
        raise
    except BaseException:
        exit_code = 1
        raise
    finally:
        # Leaving the interpreter normally means joining every non-daemon thread:
        # the ROS/DDS and native camera threads never return, so the process used
        # to linger after a clean shutdown holding the port and its memory.  The
        # app's shutdown hook has already stopped the session by this point.
        #
        # Only when this call really served: a caller that stubbed uvicorn (tests
        # assert on the transport it configured, having hosted the app earlier in
        # the same process) must keep its return path.
        if watchdog.serving_since(launched_at):
            _exit_now(exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
