# Copyright 2026 Linker Bot contributors.
# SPDX-License-Identifier: Apache-2.0
"""Fictitious site identifiers; these paths never refer to test-host hardware."""


def site_profile():
    return {
        "cameras": [
            {"role": role, "serial": serial, "device": f"/dev/v4l/by-id/test_{serial}-video-index0"}
            for role, serial in (
                ("head", "C0.00.TESTHEAD"),
                ("left", "60.00.TESTLEFT"),
                ("right", "60.00.TESTRIGHT"),
            )
        ]
    }
