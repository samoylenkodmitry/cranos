#!/usr/bin/env python3
"""CranOS starts a card program once with an empty home. All later starts use its files.

The graphics driver compiles the shaders of a program at its start. A container keeps them, but a temporary start and
a new container have none. The service of this test draws with the processor (gpu_service/build_software.py), so the
test says nothing about the driver or the speed of a card.

1. CranOS makes a clean start of a used program while its card waits. A program without a user gets none. CranOS
   starts no program by itself while the graphics service is off, so a program with a card waits in both boots.
2. A change of the program ends the clean start early. CranOS keeps none of its files and starts it again. A clean start shows nothing on the screen, leaves the home alone and leaves only the files of the driver.
3. A program that starts Temporary by default also has a prepared copy with its card for one start. The next start is
   a new one.
4. Each new temporary start gets the files of the clean start and leaves nothing.
5. Each start of the container gets them too. The container keeps its own files beside them.
6. A shared container gets the files of all its programs. The set of the program that starts comes first.
7. All of it stays after a power-off, and CranOS makes no second clean start.
8. The files go with the last container of the program.

The host needs the same things as for test_kept_card_boot.py.
"""
from pathlib import Path
import re
import tempfile
import time

from linux_guest import start_entry, surfaces
from test_close_copy_boot import wait_for
from test_kept_card_boot import HOME, PAIR_HOME, boot, build_disks, options

CLEAN = r"clean:cards/gears\+venus@[0-9a-f]{16}"
OWN = r"cards/gears\+venus[^']*"
STARTS = "'Gears' starts without a window and with an empty home"
USES_COPY = "a Temporary start uses the copy 'cards/gears+venus~"


def kept(session, name):
    """The sizes of the sets that came from the service."""
    return re.findall(rf"\[shaders\] '{name}' has (\d+) KiB", session.text())


def usual(session, name, mode):
    session.desktop.post("/config", dict(container_key=f"cards/{name}+venus", persistence=mode))


def nobody_sees(session):
    window = session.desktop.get("/vm/window")
    assert not surfaces(window) and not window.get("v2_windows"), window


def is_clean(sources, *names):
    """The start got the sets of these programs in this order."""
    return len(sources) == len(names) and all(
        re.fullmatch(rf"clean:cards/{name}\+venus@[0-9a-f]{{16}}", source) for name, source in zip(names, sources))


def files(session):
    """The programs count their starts in the home."""
    listing = session.desktop.post("/storage/vfs", {"action": "readdir", "path": HOME})
    return [entry["name"] for entry in listing["entries"] if entry["name"] not in (".", "..")]


def start(session, name, temporary):
    """Start the program and end it. Return who got files and the names of the sets. The card of the cube waits after
    it."""
    d, at = session.desktop, len(session.text())
    title, how = {"gears": ("eglgears", "quit"), "cube1": ("vkcube", "close"), "pair1": ("vkcube", "quit"),
                  "pair2": ("vkcube", "quit")}[name]
    index = [entry["program"] for entry in d.get("/config")["catalog"]].index(name)
    began = time.monotonic()
    # A program without a home has no Temporary start.
    surface = start_entry(d, index, saved=not temporary)
    wait_for("picture", lambda: any(title in w["title"] and w["commit_seq"] for w in session.windows()), 120)
    print(f"  {name}: a picture after {time.monotonic() - began:.2f} s, temporary: {temporary}", flush=True)
    time.sleep(2)
    d.post("/desktop", {"action": how, "app": "guest", "surface_id": surface})
    session.gone(surface)
    lines = session.text()[at:]
    got = re.findall(r"\[shaders\] '([^']+)' gets (\d+) KiB of compiled shaders from '([^']+)'", lines)
    assert len({who for who, _, _ in got}) <= 1, got
    return (got[0][0], [source for _, _, source in got]) if got else None


def first_boot(session):
    d = session.desktop
    assert start(session, "cube1", True) is None and session.kept() == ["cube1"], session.service()
    wait_for("clean start of the cube", lambda: kept(session, r"clean:cards/cube1\+venus@[0-9a-f]{16}"), 180)
    time.sleep(30)
    assert STARTS not in session.text() and session.kept() == ["cube1"], session.text()[-3000:]
    print("PASS a used program gets a clean start while its card waits, and an unused program gets none", flush=True)

    usual(session, "gears", "temporary")
    wait_for("clean start", lambda: session.text().count(STARTS) == 1, 120)
    nobody_sees(session)
    d.post("/config/containers", dict(action="upsert", index=0, vcpus=3))
    wait_for("end of the clean start", lambda: "'Gears' ends. CranOS needs its place." in session.text(), 20)

    def complete():
        nobody_sees(session)
        return kept(session, CLEAN)

    wait_for("second clean start", lambda: session.text().count(STARTS) == 2, 120)
    assert not kept(session, CLEAN), session.text()[-3000:]
    print("PASS an early end of a clean start leaves no files", flush=True)
    wait_for("files of the clean start", complete, 120)
    assert "the clean start of 'Gears' is complete" in session.text()

    def copies():
        state = d.get("/vm/snapshots")
        names = {copy["name"].removeprefix("app:") for copy in state["snapshots"]}
        names |= {slot["app_key"] for slot in state["store"]["slots"]}
        return {name for name in names if "gears" in name}

    assert not files(session) and len(copies()) <= 1, copies()
    print(f"PASS a clean start leaves only the files of the driver, {kept(session, CLEAN)[0]} KiB", flush=True)

    wait_for("copy for a Temporary start", copies, 120)
    time.sleep(3)
    assert start(session, "gears", True) is None and session.text().count(USES_COPY) == 1, session.text()[-3000:]
    who, sources = start(session, "gears", True)
    assert who == "a temporary start" and is_clean(sources, "gears"), (who, sources)
    assert session.text().count(USES_COPY) == 1 and not files(session), files(session)
    print("PASS a prepared copy with its card serves one Temporary start", flush=True)

    usual(session, "gears", "saved")
    wait_for("end of the copy", lambda: not copies(), 90)
    for _ in range(2):
        who, sources = start(session, "gears", True)
        assert who == "a temporary start" and is_clean(sources, "gears"), (who, sources)
    assert not kept(session, OWN) and not files(session), files(session)
    print("PASS each temporary start gets the files and leaves nothing", flush=True)

    for _ in range(2):
        # The service still has the own files of this container at the second start.
        who, sources = start(session, "gears", False)
        assert re.fullmatch(OWN, who) and is_clean(sources, "gears"), (who, sources)
        wait_for("files of the container", lambda: kept(session, OWN), 30)
    assert session.starts() == "2", session.starts()
    print("PASS each start of the container gets the files, and the container keeps its own", flush=True)
    time.sleep(40)
    assert session.text().count(STARTS) == 2 and len(kept(session, CLEAN)) == 1, session.text()[-3000:]

    for name in ("pair1", "pair2"):
        usual(session, name, "temporary")
        wait_for(f"clean start of {name}", lambda: kept(session, rf"clean:cards/{name}\+venus@[0-9a-f]{{16}}"), 180)
        usual(session, name, "saved")
    before = session.service()["clients"]
    for first, second in (("pair1", "pair2"), ("pair2", "pair1")):
        who, sources = start(session, first, False)
        assert who.startswith("cards/zygote+venus+pair") and is_clean(sources, first, second), (who, sources)
        wait_for("end of the shared container", lambda: session.service()["clients"] <= before, 60)
    print("PASS a shared container gets the files of all its programs", flush=True)


def second_boot(session):
    d = session.desktop
    who, sources = start(session, "cube1", True)
    # Its card died with the power before the driver ended, so this container has no files of its own.
    assert who.startswith("cards/cube1+venus") and is_clean(sources, "cube1"), (who, sources)
    who, sources = start(session, "gears", True)
    assert who == "a temporary start" and is_clean(sources, "gears"), (who, sources)
    # The preparation of the program also counts as a start.
    starts = int(session.starts())
    who, (own, *sources) = start(session, "gears", False)
    assert re.fullmatch(OWN, who) and own == who and is_clean(sources, "gears"), (who, own, sources)
    assert int(session.starts()) == starts + 1, (starts, session.starts())
    time.sleep(40)
    assert "with an empty home" not in session.text() and session.kept() == ["cube1"], session.text()[-3000:]
    print("PASS the files stay after a power-off, and CranOS makes no second clean start", flush=True)
    d.post("/config/containers", dict(action="remove", index=0))
    d.post("/config/containers", dict(action="upsert", image="cards", program="gears", label="Gears", render="venus",
                                      home_dir=HOME))
    assert start(session, "gears", True) is None, session.text()[-3000:]
    print("PASS the files go with the last container of the program", flush=True)


def main():
    args = options(__doc__)
    with tempfile.TemporaryDirectory(prefix="cranos-clean-", dir=args.work) as directory:
        tmp = Path(directory)
        build_disks(tmp, args, {"gears": (f"+home=dir:{HOME}", "Gears"), "cube1": ("", "Cube 1"),
                                "pair1": (f"+share=pair+home=dir:{PAIR_HOME}", "Pair 1"),
                                "pair2": ("+share=pair", "Pair 2")}, (HOME, PAIR_HOME))
        boot(tmp, args, "first", first_boot)
        # The firmware has the key for the disk.
        boot(tmp, args, "second", second_boot, keep_variables=True)
    print("PASS CLEAN START")


if __name__ == "__main__":
    main()
