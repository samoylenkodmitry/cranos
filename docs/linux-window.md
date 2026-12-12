# A live Linux window

The **Guest** button in the CranOS dock opens a launcher. **Start Linux** starts a disposable Linux VM and compiles the [sketch pad](../scripts/linux_sketch.rs) inside it. The sketch pad owns the pixels. Cranpose handles the window on the host.

The mouse paints tiles. The bottom row selects the color. Keys 1 through 8 select the same colors. The arrow keys move the cursor. Space paints the selected tile. Escape exits the sketch pad. Closing the Guest window cancels the whole job. Both actions discard the drawing. Minimizing the window keeps the VM alive.

The machine needs the same AMD SVM configuration as the [live compiler](generated-tasks.md#live-compiler-test). A language model is optional. The single workspace slot accepts either a compiler job or an interactive job. Each accepted job invalidates the previous transient ELF selection.

## Launch from chat or HTTP

A local model can call `vm_exec` with action `window`. The following request to `POST /tool` opens the sketch pad.

```json
{"name":"vm_exec","args":{"action":"window"}}
```

The receipt includes a `build_id` and a `surface_id`. The caller supplies the build ID for `status` or `cancel`. An explicit `cmd` replaces the example. Window jobs start with an empty input selection unless the request supplies `inputs`. The command runs in the existing builder environment. A custom program must implement the display protocol below. A regular command with no frames exits without a persistent view. The `start` action still runs background commands without a window.

`GET /vm/window` reports the current instance and surface ID. The desktop API requires that surface ID for operations on an active guest. An expired ID returns HTTP 409. A request to `POST /desktop` can resize the window. The example assumes a surface ID of 7.

```json
{"action":"focus","app":"guest","surface_id":7,"x":100,"y":72,"w":624,"h":398}
```

## Display protocol

A Linux program uses the existing x86-64 `vmmcall` interface. The program puts the operation in RAX. The guest must make the source pages resident before submitting a frame.

| RAX | Operation |
| --- | --- |
| `0xc4a00004` | RBX holds the guest virtual address of RGBA8 pixels. The high 32 bits of RCX hold the width. The low 32 bits hold the height. RDX holds the byte stride. |
| `0xc4a00001` | The same operation uses a guest physical address in RBX. |
| `0xc4a00002` | RAX returns one input event. An empty queue returns zero and yields the guest to the desktop. |

The maximum frame size is 1920 by 1080. A successful copy returns zero. A failed copy returns all ones and keeps the previous image. The host displays the newest complete frame. It scales that image to the client area and maps pointer coordinates back to the source pixels. The guest can use the resize event to change resolution.

Each input event uses the high 16 bits for the kind. The next 24 bits hold A. The low 24 bits hold B. The queue holds 128 events. Consecutive motion samples coalesce. A loss of focus clears old input.

| Kind | A | B |
| --- | --- | --- |
| 1 | X pixel | Y pixel |
| 2 | Primary button code 272 | 1 for press or 0 for release |
| 3 | Linux key code for a supported US key | 1 for press or 0 for release |
| 5 | Client width in logical pixels | Client height in logical pixels |
| 6 | 1 for focus or 0 for blur | 0 |

The host handles window controls. Closing the foreground surface cancels Linux even when the program has stopped polling. The runtime retains the existing guest execution limits.

The CRNW client uses the same frame handoff for `POST /remote/pull?present=1`. It accepts remote input through `POST /remote/input`. The desktop does not send keystrokes to the remote peer automatically. A broken connection retires the remote surface. The remote client and Linux share one display slot.

## Verification

The [live test](../scripts/test_live_guest.py) requires an idle test machine with a floating desktop. The optional `--chat` flag sends one prompt to a loaded model. The optional `--remote-ip` flag serves synthetic frames on the specified local IPv4 address and cuts the connection during the second frame. The test reads `CRANOS_TOKEN` from the environment.

```sh
python3 scripts/test_live_guest.py HOST --capture NEW_DIRECTORY --chat
```

The test measures the interval from host input routing to the end of the first focused compositor presentation with a corresponding guest frame. The reported p95 covers 20 arrow keys. It excludes network transit and physical scanout. The `max_tick_us` statistic measures the largest interval between desktop passes during the session. That interval includes time spent in HTTP handlers and inference.
