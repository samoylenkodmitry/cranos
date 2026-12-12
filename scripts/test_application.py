#!/usr/bin/env python3
"""Exercise the public launcher and two native apps across separate boots."""
import argparse
import json
from pathlib import Path
import time

from cranos_ctl import CranosClient
from test_rust_app import Desktop

NAME = "Notes"
SOURCE = "@field 2\nApply: input\nRevert: state"
TEXT = "First entry λ"
UNICODE = "Белград — café\nSecond entry 📓"


def paused(d):
    apps = [a for a in d.app("list") if a["name"] != NAME]
    assert len(apps) == 1
    clock, = apps
    assert clock["saved"] and clock["ms"] and clock["count"] == 2 and not clock["running"]
    return dict(clock, surface=0)


def write(client, capture):
    d = Desktop(client, capture)
    previous = paused(d)
    assert len(d.app("list")) == 1, "use a dedicated desktop with just a saved timer"
    assert not d.get("/health")["model"]
    item = d.app("build", NAME, source=SOURCE)
    assert item["text"] == "" and item["surface"] and not item["saved"]
    assert d.app("save", NAME)["saved"]
    apply, revert = d.buttons("field", 2)
    d.click((apply[0], apply[1] - 135))
    d.post("/input", dict(type="text", text=TEXT))
    time.sleep(0.3)
    d.screen("typed")
    assert d.app("query", NAME)["draft"]
    assert "pending edit" in d.app("press", NAME, fail=True, button="Apply", input="overwrite")
    assert d.app("close", NAME)["draft"]
    assert d.app("open", NAME)["draft"]
    apply, revert = d.buttons("draft", 2)
    d.click(apply)
    a = d.app("query", NAME)
    assert a["text"] == TEXT and not a["draft"], a
    assert "incompatible" in d.app("build", NAME, fail=True, source="@field 3\nApply: input")
    assert "missing_symbol" in d.app("build", NAME, fail=True, source="@field 2\nBad: missing_symbol()")
    assert d.app("query", NAME) == a
    revised = d.app("append", NAME, source='Clear: ""')
    assert revised["text"] == TEXT and revised["undo_build_id"] == a["build_id"]
    new = d.app("press", NAME, button="Apply", input=UNICODE)
    assert new["text"] == UNICODE and new["saved"]
    assert paused(d) == previous
    d.screen("committed")
    (capture / "apps.json").write_text(json.dumps([previous, dict(new, surface=0)], indent=2))
    print("PASS typed field, incompatible and failed edits, Unicode checkpoint")


def reopen(client, capture):
    d = Desktop(client, capture)
    clock, expected = json.loads((capture / "apps.json").read_text())
    assert not d.get("/health")["model"]
    assert d.get("/vm/status")["vm_arena_used_bytes"] == 0
    assert paused(d) == clock
    assert d.app("query", NAME) == expected
    assert d.post("/desktop", dict(action="launcher"))["launcher"]
    d.screen("launcher")
    # The two saved rows precede the built-in applications.
    for row in (96, 135):
        d.click((85, row))
        if d.app("query", NAME)["surface"]:
            break
        d.app("close", clock["name"])
        assert d.post("/desktop", dict(action="launcher"))["launcher"]
    assert d.app("query", NAME)["surface"]
    d.buttons("reopened", 3)
    back = d.app("undo", NAME)
    assert back["text"] == UNICODE and back["build_id"] == expected["undo_build_id"]
    restored = d.app("undo", NAME)
    assert dict(restored, surface=0) == expected
    assert d.app("open", clock["name"])["ms"] == clock["ms"]
    log = client.get("/logs")[0].decode(errors="replace")
    assert "[rust_app] verified build=" not in log
    assert not d.get("/health")["model"] and d.get("/vm/status")["vm_arena_used_bytes"] == 0
    print("PASS both apps after reboot without compiler or model, Unicode and undo intact")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host")
    p.add_argument("phase", choices=["write", "reopen"])
    p.add_argument("--capture", required=True, type=Path)
    a = p.parse_args()
    if a.phase == "write":
        a.capture.mkdir()
    (write if a.phase == "write" else reopen)(CranosClient(a.host), a.capture)
