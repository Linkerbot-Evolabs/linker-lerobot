#!/usr/bin/env python3
"""Restore the saved right arm and hand pose using existing drivers."""

import station_activation

if __name__ == "__main__":
    station_activation.activate()

    from pi05_deploy import cli

    raise SystemExit(cli("pose"))
