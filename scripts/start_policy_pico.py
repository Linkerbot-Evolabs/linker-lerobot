#!/usr/bin/env python3
"""Start only the Pico bridge; leave all robot drivers untouched."""

import station_activation

if __name__ == "__main__":
    station_activation.activate()

    from pi05_deploy import cli

    raise SystemExit(cli("pico"))
