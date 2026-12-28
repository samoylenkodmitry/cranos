"""Start Linux catalog entries and measure guest memory for the CranOS boot tests."""
import json
import time


def start_entry(desktop, index, saved=False, wait=None):
    """Start one catalog entry and return the surface ID of its new session.

    `wait` waits for something else, for example for a message in place of a window.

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
        return wait() if wait else new_surface(desktop, known)
    finally:
        desktop.post("/vr/desktop/revoke", {})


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

    A closed application leaves a warm snapshot for its next start. The storage service keeps the files that it
    read in its memory. This cache stays after the end of a program, so it does not count.
    """
    memory = desktop.get("/vm/snapshots")
    if "snapshot_bytes" in memory:
        # The Linux base and a saved program can share physical frames.
        assert 0 <= memory["snapshot_bytes"] <= memory["sparse_guest_ram_bytes"] <= memory["vm_arena_used_bytes"], memory
        return memory["vm_arena_used_bytes"] - memory["snapshot_bytes"] - memory.get("storage_service_bytes", 0)
    # Earlier EFI images report only the size of each copy.
    return arena_bytes(desktop) - sum(s["footprint_mib"] << 20 for s in memory["snapshots"])


def wait_released(desktop, timeout=15):
    """Wait until every guest is gone, then drop the snapshots and expect no guest memory.

    A close waits up to two seconds for the snapshot. All other guest memory
    must return first. The rest must return with the snapshot. The next start
    of the same application is then a cold start.
    """
    deadline = time.monotonic() + timeout
    while True:
        info = desktop.get("/vm/window")
        if not info["active"] and live_bytes(desktop) == 0:
            break
        assert time.monotonic() < deadline, (info, arena_bytes(desktop), desktop.get("/vm/snapshots"))
        time.sleep(.05)
    assert not info["frame_bytes"], info
    # A later GET can already include the next Linux base. Check the reply to DELETE.
    cleared = json.loads(desktop.client.delete("/vm/snapshots"))["snapshots"]
    used = cleared["vm_arena_used_bytes"] if "vm_arena_used_bytes" in cleared else arena_bytes(desktop)
    assert used == 0, cleared
