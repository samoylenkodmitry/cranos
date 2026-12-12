# Process scheduling on the desktop core

CranOS schedules standalone programs one turn at a time. Each turn returns control to the desktop. A process with pending work goes behind the other ready processes. A hidden process can finish its current work. A new view requests a fresh frame. An earlier view cannot publish into the replacement.

A launch returns an activation ID and an optional view ID as soon as the host accepts the request. A returned view ID says nothing about frame readiness. Clients use the [application tool](architecture.md#application-routing) with the current handle and run to query `metrics`.

| Field | Scope |
| --- | --- |
| turns | User mode entries, including resumes and service continuations |
| yields | Timer interruptions that returned control to the desktop |
| cpu_ns | Total elapsed time inside the user dispatch boundary |
| longest_ns | Longest user dispatch in this run |
| service_ns | Time spent in synchronous service calls |
| frames | Complete frames from the process |
| published | Frames delivered to the current view |
| discarded | Frames that arrived after their view closed |
| pending | True while the process has unfinished work or queued input |

The CPU measurements include transitions between user and kernel modes. A virtual machine can lose host CPU time during a measurement. The counters do not measure display scanout.

## Execution contract

The [scheduler](../crates/cranos-runtime/src/scheduler.rs) rotates through runnable processes. A turn ends on a timer yield, a service request or a complete frame. A fault stops that activation. A 250 Hz local timer supplies the interrupts. The first tick at least one millisecond after entry can suspend the process. This lower bound lets the program execute even when an interrupt was pending at entry. Interrupt latency can extend a turn.

The kernel saves the complete user interrupt frame and the x87 and SSE state. It also saves AVX state on a supported processor with AVX enabled. A suspended process keeps its own saved context. The host restores its page table before it touches a service. A resume continues at the interrupted instruction with the same stack. A new entry starts with a clean floating-point state.

The startup budget is 350 ms of dispatch time. A later frame has a 50 ms budget. Suspension leaves the remaining budget intact. A service continuation spends the same budget. The process loses its activation after it exhausts the budget. A stop drops pending computation and releases all service grants.

This first scheduler targets standalone applications on one core. An image load or a blocking device operation can still delay the desktop. The bootstrap runner retains its synchronous deadline. Window drawing still depends on input. The system needs measurements of actual frame presentation under sustained load.

## Regression checks

```sh
bash scripts/build.sh
bash scripts/build_user.sh
python3 scripts/test_scheduler_boot.py --efi dist/cranos.efi \
    --app dist/schedule.elf --stalled dist/stalled.elf --capture dist/scheduling
```

The [test](../scripts/test_scheduler_boot.py) launches two copies of a [finite computation](../crates/cranos-user/src/bin/schedule.rs). Each holds an independent accumulator in a volatile SIMD register. The program checks the sum before submitting its first frame. The test observes both programs in progress. It also closes a window during execution and rejects a stale query after cancellation. A separate stalled process consumes its CPU budget while the desktop answers requests. The output reports the longest measured dispatch and the number of timer yields.
