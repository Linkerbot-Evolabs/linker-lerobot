#!/usr/bin/env python3
"""Start only the cameras, streaming driver logs to this terminal."""

import station_activation

if __name__ == "__main__":
    station_activation.activate()

    from pi05_deploy import cli

    raise SystemExit(cli("cameras"))
