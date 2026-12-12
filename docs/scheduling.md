# Process scheduling on the desktop core

CranOS schedules standalone programs one turn at a time. Each turn returns control to the desktop. A process with pending work goes behind the other ready processes. A hidden process can finish its current work. A new view requests a fresh frame. An earlier view cannot publish into the replacement.

A launch returns an activation ID and an optional view ID as soon as the host accepts the request. A returned view ID says nothing about frame readiness. Clients use the [application tool](architecture.md#application-routing) with the current handle and run to query `metrics`.

| Field | Scope |
| --- | --- |
| width, height | Last content size in the attached view |
| loading | True until the host has prepared the executable and its grants |
| load_ns | Elapsed time through the latest loader poll |
| load_polls | Number of turns spent on launch |
| turns | User mode entries, including resumes and service continuations |
| yields | Timer interruptions that returned control to the desktop |
| cpu_ns | Total elapsed time inside the user dispatch boundary |
| longest_ns | Longest user dispatch in this run |
| service_ns | Time inside service calls and file polls, excluding waits between polls |
| io_ns | Total elapsed time for completed private file requests, including waits |
| io_polls | Scheduler polls of private file requests |
| waiting_for_io | True while a private file request awaits a reply |
| frames | Complete frames from the process |
| published | Frames delivered to the current view |
| presented | Distinct frame sequences in a completed framebuffer update of this view |
| replaced | Frames superseded before that update |
| missed | Elapsed 60 Hz periods without an update when the next paced frame arrived |
| max_gap_ns | Longest interval between completed updates during animation |
| discarded | Frames that arrived after their view closed |
| pending | True while the process has unfinished work, queued input or a due animation tick |

The CPU measurements include transitions between user and kernel modes. A virtual machine can lose host CPU time during a measurement. The counters do not measure display scanout.

## Execution contract

The [scheduler](../crates/cranos-runtime/src/scheduler.rs) rotates through runnable processes. A turn ends on a timer yield, a service request or a complete frame. A fault stops that activation. A 250 Hz local timer supplies the interrupts. The first tick at least one millisecond after entry can suspend the process. This lower bound lets the program execute even when an interrupt was pending at entry. Interrupt latency can extend a turn.

The kernel saves the complete user interrupt frame and the x87 and SSE state. It also saves AVX state on a supported processor with AVX enabled. A suspended process keeps its own saved context. The host restores its page table before it touches a service. A resume continues at the interrupted instruction with the same stack. A new entry starts with a clean floating-point state.

The startup budget is 350 ms of dispatch time. A later frame has a 50 ms budget. Suspension leaves the remaining budget intact. A service continuation spends the same budget. A pending file request keeps its own continuation. Each poll returns to the desktop before the process resumes. File waiting time does not consume the user CPU budget. The process loses its activation after it exhausts the budget. A stop drops pending computation and releases all service grants.

This first scheduler targets standalone applications on one core. Final page allocation and grant verification still take one turn. A synchronous save can also delay the desktop. The NVMe driver checks for fast completions for up to 50 microseconds before idle. A later reply waits for another desktop turn. The bootstrap runner retains its synchronous deadline.

## Regression checks

```sh
bash scripts/build.sh
bash scripts/build_user.sh
python3 scripts/test_scheduler_boot.py --efi dist/cranos.efi \
    --app dist/schedule.elf --stalled dist/stalled.elf --capture dist/scheduling
```

The [test](../scripts/test_scheduler_boot.py) launches two copies of a [finite computation](../crates/cranos-user/src/bin/schedule.rs). Each holds an independent accumulator in a volatile SIMD register. The program checks the sum before submitting its first frame. The test observes both programs in progress. It also closes a window during execution and rejects a stale query after cancellation. A separate stalled process consumes its CPU budget while the desktop answers requests. The output reports the longest measured dispatch and the number of timer yields.

## Frame delivery

An adaptive process requests another frame with `animation_reply(width, height)`. The [Cranpose adapter](../crates/cranos-user/src/shell.rs) uses this reply for pending animation and transient callbacks. The [stripe test](../crates/cranos-user/src/bin/cadence.rs) uses the same interface without a toolkit. A standard `window_reply` ends the request. A hidden view loses its clock. A new view gets fresh counters.

The scheduler offers one `TICK` event when 16,666,667 ns have elapsed. Pending input takes priority. An input frame can satisfy the same period. Late work skips older ticks. The scheduler preserves the original phase. A steady animation needs no synthetic pointer input.

The compositor tracks each image by view and sequence. The counter advances after the host composites that window and flushes the framebuffer. An unrelated redraw cannot acknowledge an unrendered image. A late update satisfies one target. The counter records the other elapsed targets as missed. A replaced image has its own counter. A stopped view has no outstanding target.

The [boot test](../scripts/test_frame_boot.py) checks movement in two screen captures. It measures completed updates across a process timeout and a write to a separate disposable NVMe image. The storage interval includes opening the writer and at least five updates. The maximum interval covers the entire view lifetime. The test also checks that a hidden process stops drawing. The operating system cannot infer the time of panel scanout or headset latency from these counters. A higher window can cover the completed image.

```sh
python3 scripts/test_frame_boot.py --efi dist/cranos.efi --app dist/cadence.elf \
    --stalled dist/stalled.elf --store dist/private.elf --capture dist/frames
```
