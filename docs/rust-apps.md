# Interactive Rust apps

The local model can build a small native app from a request in Chat. The machine needs the [Linux builder](generated-tasks.md#live-compiler-test) and an idle compiler slot. A tool-capable model handles chat requests. The HTTP interface also works without a model.

> Create a stopwatch with start, pause and reset buttons.

The model writes one Rust handler per button. A disposable Linux VM compiles the code. CranOS tests the resulting executable in its Ring 3 sandbox and opens a Cranpose window. Linux exits before the app opens. The clock continues without inference.

> Add a lap counter. Keep the elapsed time.

The compiler leaves the old controls active. CranOS keeps the live clock when it accepts the edit. A pause during compilation takes effect in the new version. A failed build or preview leaves the previous buttons in place.

**Hide** closes the view. The app keeps its state in RAM. **Cranpose Apps** can reopen it. Removing an app or rebooting discards its data. CranOS currently supports four named apps at once. Each app has one timer and one unsigned counter.

## Tool interface

The following requests go to `POST /tool` separately. The `result` field holds a JSON report or an error message.

```jsonl
{"name":"rust_app","args":{"action":"build","name":"Race","source":"Start: running=true;\nPause: running=false;\nReset: running=false; ms=0; count=0;"}}
{"name":"rust_app","args":{"action":"press","name":"Race","button":"Start"}}
{"name":"rust_app","args":{"action":"append","name":"Race","source":"Lap: count+=1;","counter":"Laps"}}
{"name":"rust_app","args":{"action":"query","name":"Race"}}
```

The `build` action supplies the full set of buttons. The `append` action adds buttons to an existing app. The source contains one to four lines. Each line starts with a label and a colon. The rest of that line contains Rust statements. The app name accepts up to 24 ASCII characters. Button labels accept up to ten. The optional `counter` field labels the count display. The label **Reset** reserves a full reset. Its handler must stop the clock and clear both numbers. A partial reset needs another label.

| Variable | Rust type | Meaning |
| --- | --- | --- |
| `ms` | `u64` | Elapsed milliseconds. The host adds monotonic time while the clock runs. The maximum is 2^40 minus one. |
| `running` | `bool` | The clock advances when this value is true. |
| `count` | `u64` | The counter accepts values from zero through 1,048,575. |

The `list` action reports all instances. The `press` action invokes the named handler. The `close` and `open` actions control visibility. The `undo` action swaps the last two compiled revisions and retains the current data. The `remove` action drops both revisions and the clock.

The host sends the generated Rust file and a fixed build script to the compiler. The script links a small static executable. The host checks the ELF layout and runs each button on copies of the data. The test includes the latest live snapshot. The preview rejects an invalid result or a handler that changes none of the test cases. A preview cannot establish that every possible input works. A failed live action leaves the previous state intact.

## Verification on a test machine

The tests require an empty Rust app list and an idle floating desktop. The client reads `CRANOS_TOKEN` from the environment. The second command also needs a fresh native chat with tools enabled.

```sh
python3 scripts/test_rust_app.py HOST --capture scripted
python3 scripts/test_rust_app.py HOST --chat --capture chat
```

The scripted test locates controls in desktop captures. It pauses the timer while the Linux compiler owns guest memory. It checks that a Rust error and a bad compiled result leave the same app usable. The chat test sends the two natural language requests above. It checks the preserved reading and presses Lap twice. It leaves the generated app open after a reset.
