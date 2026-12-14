#!/usr/bin/env python3
"""Review/apply/rollback per-user ROS realtime permissions; never start hardware."""

import argparse
import datetime
import difflib
import getpass
import os
import pwd
import re
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", default=os.environ.get("SUDO_USER") or getpass.getuser())
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--apply", action="store_true")
    action.add_argument("--rollback", type=Path, help="restore the backup produced by --apply")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z_][a-z0-9_-]*", args.user):
        parser.error("Invalid user name")
    try:
        account = pwd.getpwnam(args.user)
    except KeyError:
        parser.error(f"User does not exist on this workstation: {args.user}")
    if account.pw_uid == 0:
        parser.error("Run controllers as the workstation user, not root")
    path = Path(f"/etc/security/limits.d/90-linker-{args.user}-realtime.conf")
    content = f"# Managed by Linker setup_realtime.py; only this workstation user.\n{args.user} - rtprio 99\n{args.user} - memlock unlimited\n"
    old = path.read_text() if path.exists() else ""
    if args.rollback:
        if os.geteuid() != 0:
            parser.error("Rollback requires sudo at the workstation")
        if args.rollback.parent != path.parent or not args.rollback.name.startswith(path.name + ".backup-"):
            parser.error("Use a backup returned by this installer")
        text = args.rollback.read_text()
        if text == "# LINKER_PREVIOUSLY_ABSENT\n":
            path.unlink(missing_ok=True)
        else:
            path.write_text(text)
            path.chmod(0o644)
        print(f"Restored {path}. New login required. No hardware was started.")
        return
    print(
        "".join(
            difflib.unified_diff(
                old.splitlines(True), content.splitlines(True), fromfile=str(path), tofile=str(path)
            )
        )
    )
    if not args.apply:
        print(
            f"Review only. Apply locally: sudo python3 {Path(__file__).resolve()} --user {args.user} --apply"
        )
        return
    if os.geteuid() != 0:
        parser.error("Administrator authentication is required; run the printed sudo command locally")
    if old != content:
        backup = path.with_name(path.name + ".backup-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        if path.exists():
            shutil.copy2(path, backup)
        else:
            backup.write_text("# LINKER_PREVIOUSLY_ABSENT\n")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(content)
        temporary.chmod(0o644)
        temporary.replace(path)
        print(f"Backup: {backup}")
    print(
        "Configured. Log out/in (or use a fresh PAM login) before starting the driver. "
        "Existing terminals/processes keep their old limits. Verify with python -m linker_lerobot.realtime. "
        "No driver, power or robot motion was started."
    )


if __name__ == "__main__":
    main()
