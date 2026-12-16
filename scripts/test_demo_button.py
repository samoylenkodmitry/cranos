#!/usr/bin/env python3
"""Exercise the explicit desktop-demo entry point (/demo/open) and Escape on a disposable 1920x1080 desktop."""
import argparse
import os
from pathlib import Path
import struct
import time

from cranos_ctl import CranosClient
from test_rust_app import Desktop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    client = CranosClient(args.host, args.port, token=os.environ["CRANOS_TOKEN"])
    desktop = Desktop(client, None)
    assert desktop.get("/health")["auth_required"]
    assert not desktop.get("/vm/window")["active"]
    desktop.post("/desktop", dict(action="workspace", id=2))
    before = desktop.screen("before")
    assert struct.unpack_from("<ii", before, 18) == (1920, 1080)

    def sample(bmp):
        # Sample one pixel every 127 pixels outside the status bar and dock.
        return memoryview(bmp)[54 + 1920 * 3 * 128:-1920 * 3 * 90:381].tobytes()

    def changed(bmp):
        return sum(a != b for a, b in zip(sample(before), sample(bmp)))

    desktop.post("/demo/open", {})
    try:
        time.sleep(1)
        during = desktop.screen("during")
        print("Changed samples", changed(during), "of", len(sample(before)))
        assert changed(during) > len(sample(before)) // 3, "demo failed to repaint the desktop"
        assert sum(value > 80 for value in sample(during)) > 100, "dark frame"
    finally:
        desktop.post("/input", dict(type="key", code="Escape"))
    after = desktop.screen("after")
    assert changed(after) < len(sample(before)) // 20, "Escape did not restore the desktop"
    print("PASS Demo repainted the screen and Escape restored the desktop")


if __name__ == "__main__":
    main()
