# From a request to a running task

> Record the GPU temperature once a second. Remember the peak and show a graph of the last minute when I ask.

A tool-capable local model can use `task` for this request. CranOS parses the definition once, samples existing power telemetry on the desktop loop and keeps the last 60 readings in RAM. Cranpose draws the graph only when a view is attached. Loading a different model, clearing chat or hiding the window leaves the sampler running.

## Reproduce the request

Send each JSON object separately to `POST /tool`. Include your usual bearer token if configured. Inspect the response's `result` for tool diagnostics. HTTP success only confirms dispatch.

```jsonl
{"name":"task","args":{"action":"sources"}}
{"name":"task","args":{"action":"run","id":"heat","source":"gpu_c 1000 60 1 line"}}
{"name":"task","args":{"action":"query","id":"heat"}}
{"name":"task","args":{"action":"open","id":"heat"}}
{"name":"task","args":{"action":"run","id":"heat","source":"gpu_c 1000 60 5 bars"}}
{"name":"task","args":{"action":"undo","id":"heat"}}
{"name":"task","args":{"action":"close","id":"heat"}}
```

The second revision displays a five-sample moving average. Check that the instance ID stays the same. The peak always uses the raw values since start. Missing readings and missed intervals produce gaps. A missing GPU sensor reports `unavailable`. Try a different name with `cpu_mhz` if needed.

Any CranScript program can query `task_value("heat", "peak")` or `task_value("heat", "latest")`. Each returns an integer or null. Unknown tasks and fields return errors. A generated script can read the same task without owning its timer.

| Definition field | Accepted values |
| --- | --- |
| Source | `gpu_c`, `cpu_c`, `cpu_mhz`, `cpu_w`, `gpu_fan_pct`, `cpu_fan_pct` |
| Sample period | 250 to 60000 milliseconds |
| Samples retained | 2 to 600 |
| Moving average width | 1 through the sample count |
| Plot | `line` or `bars` |

Use `list` to find existing definitions. Names have 1 to 32 ASCII letters, digits, underscores or hyphens. Up to eight definitions can coexist. Repeating `run` reuses the sampler. Changing the source, period or capacity requires another name. Invalid edits leave the current definition and readings intact. Undo swaps the two most recent revisions.

- `open` starts the sampler if needed and attaches one graph. Select the task in the window **Scripts** to reopen it without a model.
- `close` detaches the view. `stop` also drops samples and peak. `start` starts a fresh instance after a stop. `remove` forgets the definition.
- `pin` writes the definition to `/esp/CRANTASK.DAT`. Changes to a pinned definition require a successful save. The loader checks the CRC and tries `CRANTASK.BAK` on failure. The next boot restores definitions in a stopped state. Readings, peak and undo history stay in RAM. `unpin` removes the saved copy from the active catalog.

This first runtime accepts a bounded telemetry program. Its only inputs are the clock and the chosen sensor. The separate `compose_app` path still runs general CranScript. Its `check` and `run` actions reject undeclared capitalized control names before saving. A successful check cannot guarantee method arguments, callbacks or the first rendered frame will work.

## Run the native chat test

The test uses the focused CranOS chat window on a fresh, idle node with a real GPU temperature sensor. It needs a tool-capable model loaded from disk at boot. The test unloads the model and clears the conversation. A later load uses the original volume path. The test leaves the graph open.

```sh
python3 scripts/test_native_chat.py HOST --capture native-chat
```

The client types a request through the keyboard interface. The model chooses a task name and starts a one-second sampler. The client only reads the task list. The sampler continues through model unload. A second chat starts without the previous conversation or task name. The model must find the same running instance and open its graph. The test checks the screenshot against the window state. The optional capture directory contains the two kernel logs and the screen images. The client reads `CRANOS_TOKEN` from the environment.

The optional `--edits` flag waits for more than 60 readings. The test asks the model to display a five-sample average as bars. It checks the restored line after undo. It then checks a peak query while the graph is hidden and a final request to reopen it. Each turn saves a log and screenshot when the client has a capture directory.

The task report names the current smoothing mode. The latest value and peak always use raw measurements. A smoothed graph also reports its last point as `plotted_average`. A gap in the averaging interval makes that point unavailable.

The `samples` field counts slots in the rolling history, including gaps. The `valid` field counts actual readings in those slots. The `readings` field counts successful sensor reads since the instance started. It keeps increasing after the history fills. The model loader and inference loop service the sampler while they refresh hardware telemetry. The desktop draws any pending changes on the next frame.

## Boot into a model

An unconfigured image keeps the manual chooser. Use F7 or `GET /models` to find the exact volume-qualified path. To build a configured image, run the following after building the EFI binary.

```sh
python3 scripts/make_usb_image.py dist/cranos.efi dist/configured.img --boot-model 'vol0:/cranos/chat.gguf'
```

This stores the path in `/EFI/cranos/MODEL.CFG` on the EFI system partition. The example assumes the GGUF is already on a separate mounted volume. A path depends on volume numbering, so check it after changing disk order. Remove the file to restore manual mode. A firmware-preloaded GGUF takes precedence.

The desktop presents a frame before normal GPU setup. Model construction follows device selection. Press Escape during disk streaming to cancel. A missing path, ambiguous path, read error or GGUF load error returns to the chooser. Configured boots defer the Kiwix catalog scan until needed. Serial logs distinguish `[DESKTOP_FRAME]`, `[MODEL_READY]`, `[TOOLS_READY]` for capable models, `[MODEL_RECOVERY]`, `[CRANOS_READY]` and `[FIRST_TOKEN]`.

## Disposable builds

`vm_exec` takes a snapshot of the RAM workspace at submission. Use `inputs` to select newline-separated paths relative to `/ram`. The default `run` action waits for completion while the main loop polls the compiler. Use `start` to detach. For example, submit the first request and use its returned ID in the second.

```jsonl
{"name":"vm_exec","args":{"action":"start","cmd":"rustc --version","inputs":""}}
{"name":"vm_exec","args":{"action":"status","build_id":1}}
```

Use `cancel` with the same ID to interrupt the current job. There is one workspace slot. Another request gets a busy response. The compiler yields at VM exits after approximately four milliseconds of guest work. Image setup, individual device operations and result processing can still take longer. The [Guest window](linux-window.md) uses the same scheduler for interactive Linux jobs.

Each admitted build invalidates the previous transient ELF selection. A successful result requires normal guest shutdown, a complete workspace and a zero command status. Output names and SHA-256 digests appear in the report. Use `build_id` with `artifact` for an explicit selection. Only a sole application ELF can be selected implicitly. Kernel staging always requires a matching explicit `kernel_output` declaration and both identifiers. Installed modules have a separate lifetime. Rebuild the guest initramfs with the updated `scripts/cranos_builder_init.c` to propagate guest packing failures.

## Checks

```sh
cargo +nightly test -p cranos-runtime
bash scripts/build.sh
python3 scripts/test_task_boot.py
```

The boot test uses QEMU, OVMF and `mkfs.ext4` on Linux. It creates disposable disks, forwards HTTP only to loopback and runs without downloaded model weights. The one-layer synthetic GGUF verifies the inference path by returning a fixed token. Hardware validation still needs a real sensor, a tool-capable model, the Turing backend and an AMD SVM builder image.

### Live compiler test

The live test needs an idle CranOS test machine with AMD SVM. The default builder uses the [Linux kernel in the EFI](guest-kernel.md) and the first program in `/EFI/cranos/CRANOSBL.CPO`. The read-only disk at `vol0:/cranos/slotb_builder.img` supplies Rust and the sandbox linker script. The client reads `CRANOS_TOKEN` when the node requires authentication.

```sh
python3 scripts/test_live_builder.py HOST --port 8080
```

The test replaces the current transient build selection. It sends an empty input list so the guest receives no files from `/ram`. It cancels a running guest and checks that CranOS releases the guest memory. A successful compile returns 42 in the sandbox. A subsequent compiler error leaves a partial executable in the guest. The test checks that CranOS rejects both the partial output and the previous build. The retry produces two executables with different return values. The final command prints a log and leaves no executable selected.

The compiler reads ext4 images in chunks of at most 512 KiB. The desktop can process a cancellation between reads. A running job can report zero guest memory during this stage. The live test waits for the guest memory reservation before it tests teardown. The optional `--max-startup-ms` flag checks the longest observed poll through guest startup. Storage latency can vary by host.

The main launcher lists pinned monitors alongside saved native apps. The [application routing interface](architecture.md#application-routing) lets a caller open either kind by handle. A stopped monitor keeps its definition. A new run gets a fresh sensor grant.
