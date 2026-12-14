#!/usr/bin/env python3
"""Run only the policy client using an already ready model and existing hardware."""

import station_activation

if __name__ == "__main__":
    station_activation.activate()

    from pi05_deploy import cli

    raise SystemExit(cli("inference"))
