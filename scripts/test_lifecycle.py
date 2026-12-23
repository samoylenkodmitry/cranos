#!/usr/bin/env python3
"""Verify boot-local routing in a disposable CranOS desktop with a saved app."""
import argparse
import json
from pathlib import Path

from cranos_ctl import CranosClient
from test_rust_app import Desktop


def check(client, capture, name="Notes"):
    d = Desktop(client, capture)

    def tool(service, action, fail=False, **arguments):
        args = dict(action=action, **arguments)
        result = d.post("/tool", dict(name=service, args=args))["result"]
        assert result.startswith("error:") == fail, result
        return result if fail or service == "task" else json.loads(result)

    def catalog():
        return [item for item in tool("application", "list") if item["name"] == name]

    def invoke(item, action, fail=False, **args):
        return tool("application", action, fail, handle=item["handle"],
                    run=item["run"], surface=item["surface"], **args)

    native, = catalog()
    assert native["kind"] == "Native" and native["pinned"]
    assert name.isascii() and name.isalnum()
    # The initial catalog check prevents overwriting an existing user task.
    tool("task", "run", id=name, source="cpu_c 250 60 1 line")
    try:
        tool("task", "pin", id=name)
        native, monitor = catalog()
        assert monitor["kind"] == "Monitor" and monitor["pinned"]
        assert monitor["handle"] != native["handle"]
        if native["surface"]:
            invoke(native, "close")
        pinned = [item["handle"] for item in tool("application", "list") if item["pinned"]]
        for index, item in enumerate([native, monitor]):
            assert d.post("/desktop", {"action": "launcher"})["launcher"]
            if not index:
                d.screen("same-name")
            assert item["handle"] in pinned
            d.press(tag=f"launcher:run:{item['handle']}")
            assert not d.get("/desktop")["launcher"]
            current = catalog()
            assert current[index]["surface"], current
            if not index:
                assert not current[1]["surface"]
                assert invoke(current[0], "open") == current[0]
        one, two = catalog()
        assert two["surface"] and one["surface"] and one["surface"] != two["surface"]
        assert one["run"] != two["run"]
        assert "Revert" in one["controls"] and not two["controls"]
        d.screen("independent")
        original = d.app("query", name)
        assert "unknown control" in invoke(two, "invoke", True, control="Apply", input="misrouted")
        first = one
        one = invoke(first, "invoke", control="Revert", input="discard")
        assert one["surface"] != first["surface"] and one["run"] == first["run"]
        assert "retired" in invoke(first, "invoke", True, control="Apply", input="delayed")
        assert d.app("query", name) == dict(original, surface=one["surface"])
        assert catalog() == [one, two]
        for index, item in enumerate([one, two]):
            hidden = invoke(item, "close")
            assert hidden["run"] == item["run"] and not hidden["surface"]
            reopened = invoke(hidden, "open")
            assert reopened["run"] == item["run"] and reopened["surface"] != item["surface"]
            assert "retired" in invoke(item, "close", fail=True)
            assert "retired" in invoke(item, "invoke", True, control="Apply", input="late")
            if index == 0:
                assert d.app("query", name) == dict(original, surface=reopened["surface"])
            assert catalog()[index] == reopened
            stopped = invoke(reopened, "stop")
            assert not stopped["run"] and not stopped["surface"]
            if index == 1:
                assert "instance=stopped" in tool("task", "query", id=name)
            new = invoke(stopped, "start")
            assert new["run"] and new["run"] != item["run"] and not new["surface"]
            assert "retired" in invoke(item, "stop", fail=True)
            assert catalog()[index] == new
            if index == 0:
                assert catalog()[1] == two
        invoke(catalog()[0], "stop")
    finally:
        tool("task", "remove", id=name)
    assert "unknown application handle" in invoke(monitor, "open", fail=True)
    assert len(catalog()) == 1
    print("PASS control discovery, current input and retired input after replacement")
    print("PASS same-title routing, detached runs, retired close and stop, removed handle")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("--name", default="Notes")
    parser.add_argument("--capture", required=True, type=Path)
    args = parser.parse_args()
    args.capture.mkdir()
    check(CranosClient(args.host), args.capture, args.name)
