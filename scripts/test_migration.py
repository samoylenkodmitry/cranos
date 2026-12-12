#!/usr/bin/env python3
"""Exercise an app upgrade on a disposable desktop after test_application.py."""
import argparse
import json
from pathlib import Path

from cranos_ctl import CranosClient
from test_application import NAME, UNICODE, paused
from test_rust_app import Desktop

SOURCE = """@field 3
@migrate 2: state.split('\\n').next().unwrap_or(state)
Apply: input
Revert: state"""
EDITED = "new format λ"


def check(client, capture, phase):
    d = Desktop(client, capture)
    clock, old = json.loads((capture / "apps.json").read_text())
    assert paused(d) == clock
    assert not d.get("/health")["model"]
    path = capture / "migration.json"

    def current():
        return dict(d.app("query", NAME), surface=0)

    original = current()
    assert old["schema"] == 2 and old["text"] == UNICODE
    if phase == "full":
        assert original == old
        error = d.app("build", NAME, fail=True, source=SOURCE)
        assert "out of free clusters" in error, error
        assert current() == old
        print("PASS full FAT32 volume retained original code and data")
    elif phase == "recover":
        assert original == old
        assert d.app("open", NAME)["text"] == UNICODE
        assert current() == old
        print("PASS reboot from full ESP recovered previous revision without compiler")
    elif phase == "upgrade":
        assert original == old
        bad = '@field 3\n@migrate 2: "\\0"\nApply: input'
        error = d.app("build", NAME, fail=True, source=bad)
        assert "unsupported control" in error, error
        assert current() == old
        new = d.app("build", NAME, source=SOURCE)
        assert new["schema"] == 3 and new["text"] == UNICODE.splitlines()[0]
        assert new["undo_build_id"] == old["build_id"] and new["saved"]
        d.app("press", NAME, button="Apply", input=EDITED)
        saved = current()
        assert saved["text"] == EDITED
        path.write_text(json.dumps(saved, indent=2))
        print("PASS rejected invalid migration, converted in user mode and saved new data")
    else:
        saved = json.loads(path.read_text())
        before = dict(old, undo_build_id=saved["build_id"])
        if phase == "full-undo":
            assert original == saved
            assert "out of free clusters" in d.app("undo", NAME, fail=True)
            assert current() == saved
        elif phase == "rollback":
            assert original == saved
            d.app("undo", NAME)
            assert current() == before
        elif phase == "redo":
            assert original == before
            d.app("undo", NAME)
            assert current() == saved
        else:
            raise ValueError(phase)
        d.screen(phase)
        log = client.get("/logs")[0].decode(errors="replace")
        assert "[rust_app] verified build=" not in log
        print(f"PASS {phase} verified matching revision and data without compilation")
    assert paused(d) == clock
    assert d.get("/vm/status")["vm_arena_used_bytes"] == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("host")
    p.add_argument("phase", choices=["full", "recover", "upgrade", "full-undo", "rollback", "redo"])
    p.add_argument("--capture", required=True, type=Path)
    a = p.parse_args()
    check(CranosClient(a.host), a.capture, a.phase)
