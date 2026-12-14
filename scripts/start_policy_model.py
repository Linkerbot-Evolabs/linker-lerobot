#!/usr/bin/env python3
"""Load and warm up the model, then keep it ready for independent clients."""

import station_activation

if __name__ == "__main__":
    station_activation.activate()

    from pi05_deploy import cli

    raise SystemExit(cli("model"))
