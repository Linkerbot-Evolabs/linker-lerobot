#!/usr/bin/env python3
"""Retired combined entry: use one explicit script per hardware component."""

if __name__ == "__main__":
    raise SystemExit(
        "组合驱动入口已停用，请在独立终端分别执行：\n"
        "python3 scripts/start_policy_cameras.py\n"
        "python3 scripts/start_policy_hand.py --allow-motion\n"
        "python3 scripts/start_policy_arm.py --allow-motion"
    )
