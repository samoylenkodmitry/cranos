#!/usr/bin/env python3
"""Start 3D programs that use X11 and the graphics card.

The X server of a guest cannot take pictures from the card, because it has no DRI3. Mesa copies them into shared
memory. A Vulkan program and an OpenGL program must show moving pictures, also at their second start. The service
draws with the processor, as in test_kept_card_boot.py. That file names the needs of the host. It also needs the
Vulkan headers for test_card_type_layer.c. With this layer the OpenGL program takes the way of a real card.

The X server needs no driver for the card. The first start of the Vulkan program must read only a small part of the
image. A server that loads the drivers of Mesa and LLVM reads about 200 MiB.

Each program must also follow a new size of its window. The third program ends when it gets the right letters.
"""
from pathlib import Path
import json
import re
import subprocess
import tempfile
import time

from linux_guest import start_entry, surfaces
from test_close_copy_boot import wait_for
from test_kept_card_boot import boot, build_disks, options

LAYER = "VK_LAYER_CRANOS_card_type"
PROGRAMS = {"cube": ("Cube", "#!/bin/bash\nexec vkcube --wsi xcb\n"),
            "gears": ("Gears", f"#!/bin/bash\nVK_LAYER_PATH=/usr/lib VK_INSTANCE_LAYERS={LAYER} exec glxgears\n"),
            "typing": ("Typing", """#!/bin/bash
exec 3< <(exec /usr/bin/typing_x11)
while read -r -u 3 text; do
    if [[ $text == yZ1 ]]; then kill $!; exit 0; fi
done
""")}
MOST_READ_MIB = 100
SIZE = 1000, 600


def changed(old, new):
    return sum(a != b for a, b in zip(old[54::3], new[54::3]))


def image_read_mib(log):
    sizes = re.search(r"\[start\] \d+ requests to the image: (.*)", log)
    return sizes and sum(map(int, re.findall(r"with (\d+) KiB", sizes[1]))) / 1024


def show(session, name, turn):
    desktop, start = session.desktop, len(session.text())
    first_pictures = session.text().count("first picture after")
    began = time.monotonic()
    surface = start_entry(desktop, list(PROGRAMS).index(name))

    def shown():
        assert surface in surfaces(desktop.get("/vm/window")), f"the program ended: {session.text()[-3000:]}"
        return session.text().count("first picture after") > first_pictures

    wait_for("first picture", shown, 60)
    after = time.monotonic() - began
    # The empty picture of the X server can come first.
    pixels = wait_for("moving picture", lambda: (moved := changed(
        desktop.screen(f"{name}-{turn}"), desktop.screen(f"{name}-{turn}-later", settle=0.5))) > 2000 and moved, 30)
    print(f"  {name}: a picture after {after:.2f} s, {pixels} pixels changed in 0.5 s", flush=True)
    # A later start can come from the saved program. It reads nothing.
    if (name, turn) == ("cube", 0):
        read = wait_for("size of the reads", lambda: image_read_mib(session.text()[start:]), 10)
        print(f"  the first start read {read:.0f} MiB of the image", flush=True)
        assert read < MOST_READ_MIB
    if turn == 0:
        desktop.post("/desktop", dict(action="focus", app="guest", surface_id=surface, x=60, y=40, w=SIZE[0], h=SIZE[1]))
        wait_for("new size", lambda: (window := desktop.get("/vm/window"))["viewport"][0] == SIZE[0] and
                 [window["width"], window["height"]] == window["viewport"], 10)
        wait_for("moving picture in the new size", lambda: changed(
            desktop.screen(f"{name}-size"), desktop.screen(f"{name}-size-later", settle=0.5)) > 2000, 30)
        print(f"  {name}: the program follows the new size", flush=True)
    desktop.post("/desktop", {"action": "focus", "app": "guest", "surface_id": surface})
    desktop.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
    session.gone(surface)


def layer_files(tmp):
    library, manifest = tmp / "card_type.so", tmp / "card_type.json"
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-fvisibility=hidden",
                    str(Path(__file__).with_name("test_card_type_layer.c")), "-o", str(library)], check=True)
    manifest.write_text(json.dumps({"file_format_version": "1.2.0", "layer": {
        "name": LAYER, "type": "GLOBAL", "library_path": "/usr/lib/card_type.so", "api_version": "1.4.0",
        "implementation_version": "1", "description": "A software card names itself a virtual card."}}))
    return {"/usr/lib/card_type.so": library, "/usr/lib/card_type.json": manifest}


def type_letters(session):
    desktop = session.desktop
    surface = start_entry(desktop, list(PROGRAMS).index("typing"))
    wait_for("window", lambda: surface in surfaces(desktop.get("/vm/window")), 60)
    desktop.post("/desktop", {"action": "focus", "app": "guest", "surface_id": surface})
    time.sleep(2)
    desktop.post("/input", {"type": "text", "text": "yZ1"})
    session.gone(surface)
    print("  the typed letters arrive", flush=True)


def programs(session):
    for turn in range(2):
        for name in ("cube", "gears"):
            show(session, name, turn)
    type_letters(session)


def main():
    args = options(__doc__)
    with tempfile.TemporaryDirectory(prefix="cranos-x11-card-", dir=args.work) as directory:
        tmp = Path(directory)
        typing = tmp / "typing_x11"
        subprocess.run(["cc", "-O2", str(Path(__file__).with_name("guest_windows") / "typing_x11.c"), "-o", str(typing),
                        "-lX11"], check=True)
        files = {"/usr/bin/glxgears": Path("/usr/bin/glxgears"), "/usr/bin/typing_x11": typing, **layer_files(tmp)}
        for name, (_, script) in PROGRAMS.items():
            files[f"/apps/{name}.sh"], files[f"/apps/{name}.x11"] = tmp / f"{name}.start", tmp / "x11"
            files[f"/apps/{name}.sh"].write_text(script)
        (tmp / "x11").write_text("1\n")
        build_disks(tmp, args, {name: ("", label) for name, (label, _) in PROGRAMS.items()}, (), files)
        boot(tmp, args, "x11", programs)
    print("PASS X11 CARD")


if __name__ == "__main__":
    main()
