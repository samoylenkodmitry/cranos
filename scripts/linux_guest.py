"""Start Linux catalog entries and measure guest memory for the CranOS boot tests."""
import time


def start_entry(desktop, index, saved=False):
    """Start one catalog entry and return the surface ID of its new session.

    The launcher has no row for XCalc or for a group. The CranVR menu accepts
    any catalog row and queues the same launch as a row click. The desktop
    reads that queue only while a headset grant is active.
    """
    label = desktop.get("/config")["catalog"][index]["label"]
    known = surfaces(desktop.get("/vm/window"))
    desktop.post("/vr/desktop/grant", {})
    try:
        action = "cranos.open" if saved else "cranos.open_temp"
        reply = desktop.post("/vr/menu/request", dict(action="run", id=action, subject=f"linux:{index}"))
        assert reply["notice"] == f"Starting {label} ({'Saved' if saved else 'Temporary'})", reply
        return new_surface(desktop, known)
    finally:
        desktop.post("/vr/desktop/revoke", {})


def close_programs(desktop):
    """Take the check mark out of the question of a restart. Each program gets the request to close then,
    and none comes back. CranOS remembers this."""
    about = desktop.control(tag="restart:confirm", reachable=True) and desktop.controls(tag="restart:about")[0]
    if about["label"].startswith("Open programs come back"):
        desktop.press(tag="restart:reopen")


def surfaces(state):
    return {session["surface_id"] for session in state.get("sessions", [])}


def new_surface(desktop, known, timeout=10):
    """Wait for a selected session that is absent from the known surface IDs."""
    deadline = time.monotonic() + timeout
    while True:
        info = desktop.get("/vm/window")
        if info["active"] and info["surface_id"] not in known:
            return info["surface_id"]
        assert time.monotonic() < deadline, ("no new session", known, info)
        time.sleep(.05)


def arena_bytes(desktop):
    return desktop.get("/vm/status")["vm_arena_used_bytes"]


def live_bytes(desktop):
    """Return the memory of running guests.

    A closed application leaves a warm snapshot for its next start.
    """
    saved = desktop.get("/vm/snapshots")["snapshots"]
    return arena_bytes(desktop) - sum(s["footprint_mib"] << 20 for s in saved)


def wait_released(desktop, timeout=15):
    """Wait until every guest is gone, then drop the snapshots and expect no guest memory.

    A close waits up to two seconds for the snapshot. All other guest memory
    must return first. The rest must return with the snapshot. The next start
    of the same application is then a cold start.
    """
    deadline = time.monotonic() + timeout
    while True:
        info = desktop.get("/vm/window")
        if not info["active"] and not live_bytes(desktop):
            break
        assert time.monotonic() < deadline, (info, arena_bytes(desktop), desktop.get("/vm/snapshots"))
        time.sleep(.05)
    assert not info["frame_bytes"], info
    desktop.client.delete("/vm/snapshots")
    assert arena_bytes(desktop) == 0, desktop.get("/vm/snapshots")
