# Interactive Rust apps

The local model can build a small native app from a request in Chat. The machine needs the [Linux builder](generated-tasks.md#live-compiler-test) and an idle compiler slot. A tool-capable model handles chat requests. The HTTP interface also works without a model.

> Create a stopwatch with start, pause and reset buttons.

The model writes one Rust handler per button. A disposable Linux VM compiles the code. CranOS tests the resulting executable in its Ring 3 sandbox and opens a Cranpose window. Linux exits before the app opens. The clock continues without inference.

> Add a lap counter. Keep the elapsed time.

The compiler leaves the old controls active. CranOS keeps the live clock when it accepts the edit. A pause during compilation takes effect in the new version. A failed build or preview leaves the previous buttons in place.

> Save this stopwatch and put it in my launcher.

The **Save** button in the app window does the same job. A saved app appears in the launcher after reboot. The launcher opens the compiled app without a model or a Linux builder. The clock reopens paused at its saved reading. **Undo** switches to the previous executable and keeps the current reading.

The red button closes the view. A running clock keeps advancing while the view is closed. The window **Scripts** can also reopen an unsaved app until reboot. CranOS currently supports four named apps at once. The timer adapter provides one clock and one unsigned counter. The [field adapter](#editable-input) supports text programs.

## Tool interface

The following requests go to `POST /tool` separately. The `result` field holds a JSON report or an error message.

```jsonl
{"name":"rust_app","args":{"action":"build","name":"Race","source":"Start: running=true;\nPause: running=false;\nReset: running=false; ms=0; count=0;"}}
{"name":"rust_app","args":{"action":"press","name":"Race","button":"Start"}}
{"name":"rust_app","args":{"action":"append","name":"Race","source":"Lap: count+=1;","counter":"Laps"}}
{"name":"rust_app","args":{"action":"save","name":"Race"}}
{"name":"rust_app","args":{"action":"query","name":"Race"}}
```

The `build` action supplies the full set of buttons. The `append` action adds buttons to an existing app. The source contains one to four lines. Each line starts with a label and a colon. The rest of that line contains Rust statements. The app name accepts up to 24 ASCII characters. Button labels accept up to ten. The optional `counter` field labels the count display. The label **Reset** reserves a full reset. Its handler must stop the clock and clear both numbers. A partial reset needs another label.

| Variable | Rust type | Meaning |
| --- | --- | --- |
| `ms` | `u64` | Elapsed milliseconds. The host adds monotonic time while the clock runs. The maximum is 2^40 minus one. |
| `running` | `bool` | The clock advances when this value is true. |
| `count` | `u64` | The counter accepts values from zero through 1,048,575. |

The `list` action reports all instances. The `press` action invokes the named handler. The `close` and `open` actions control visibility. The `undo` action swaps the last two compiled revisions. Compatible revisions share the current data. The `remove` action drops both revisions and the clock.

The host sends the generated Rust file and a fixed build script to the compiler. The script links a small static executable. The host checks the ELF layout and runs each button on copies of the data. The test includes the latest live snapshot. The preview rejects an invalid result or a handler that changes none of the test cases. A preview cannot establish that every possible input works. A failed live action leaves the previous state intact.

## Saved apps

The `save` action records both verified revisions and the current data. The report includes `saved` and `undo_build_id`. A zero undo ID means the app has only one revision. The `unpin` action keeps the app in memory for this session and removes its entry from the next boot. The `remove` action also drops the live instance. Backup files can still contain earlier data.

CranOS stores the Rust button source and compiled code in `CRAPP*.DAT` on the EFI partition. Separate `CRDAT*.DAT` records select a code file by SHA-256 and store the application payload. An update writes the inactive code file first. It publishes the new record after readback. A failed save preserves the previous revision. CranOS checks the files at boot and tries the previous record if the newest pair fails validation. The first use of a restored executable repeats its sandbox preview.

Button presses and accepted edits update saved data. Hiding the app or requesting a clean reboot also saves a running clock. The clock does not write to storage on every tick. A sudden loss of power can lose time since the last save.

## Verification on a test machine

The tests require an empty Rust app list and an idle floating desktop. The client reads `CRANOS_TOKEN` from the environment. The second command also needs a fresh native chat with tools enabled.

```sh
python3 scripts/test_rust_app.py HOST --capture scripted
python3 scripts/test_rust_app.py HOST --chat --capture chat
```

The scripted test locates controls in desktop captures. It pauses the timer while the Linux compiler owns guest memory. It checks that a Rust error and a bad compiled result leave the same app usable. The chat test sends the two natural language requests above. It checks the preserved reading and presses Lap twice. It leaves the generated app open after a reset.

The [reboot test](../scripts/test_saved_app.py) takes two boots on a dedicated test machine. The first phase needs an empty Rust app list. The optional `--chat` flag uses native Chat for all three requests. The default phase uses direct tool calls. The test writes an app to the EFI partition and leaves it saved.

```sh
python3 scripts/test_saved_app.py HOST save --chat --capture saved-test
```

The second boot needs the same EFI partition without a loaded model. The test checks the main launcher and both compiled revisions. The same capture directory supplies the expected values.

```sh
python3 scripts/test_saved_app.py HOST restore --capture saved-test
```

### Storage compatibility

The runtime stores bounded bytes under a nonzero schema number. A commit selects a revision from the matching code file. The application adapter owns the conversion between bytes and live data. Each payload can hold 16 KiB. A checkpoint must match a known revision and its schema.

The reader accepts `CRAPP001` and `CRDAT001` from the first timer release. The clock adapter reads those 16 bytes as schema 1. Opening the launcher preserves the existing files. A changed reading writes `CRDAT002` and can still refer to the original executable. A code update writes `CRAPP002`. Older CranOS builds cannot read new records. Keep a backup of the EFI partition before a downgrade.

## Editable input

The field adapter uses the same build, save and restore path as the timer. A program can declare a UTF-8 field with a schema number from 2 through 4294967295. Each button supplies a Rust expression that returns a string slice. The value `state` holds the last accepted text. The value `input` holds the draft. This example defines a small editor.

```text
@field 2
Apply: input
Revert: state
Clear: ""
```

A click on **Pin** saves the app in the launcher. **Apply** commits the draft. A pinned app also writes that value to disk. **Revert** discards the draft. **Clear** commits an empty string. **Undo** keeps the current data when both revisions use the same schema.

The window marks a pending edit as **Unsaved draft**. Hiding the window keeps that draft in memory. An external button press cannot replace the draft. A reboot loses uncommitted text. The field accepts up to 16 KiB of UTF-8. An update with a different schema requires an explicit migration. The current adapter rejects that update.

```jsonl
{"name":"rust_app","args":{"action":"build","name":"Journal","source":"@field 2\nApply: input\nRevert: state"}}
{"name":"rust_app","args":{"action":"save","name":"Journal"}}
{"name":"rust_app","args":{"action":"press","name":"Journal","button":"Apply","input":"First entry"}}
{"name":"rust_app","args":{"action":"append","name":"Journal","source":"Clear: \"\""}}
```

### Changing a field schema

An update must name the old schema and supply a conversion when it changes the schema number. The conversion runs in the new executable in user mode. The following test program keeps the first line of a schema 2 document.

```text
@field 3
@migrate 2: state.split('\n').next().unwrap_or(state)
Apply: input
Revert: state
```

The handler receives the current text as `state`. The runtime reserves selector `u64::MAX` for conversion. The handler returns a string slice under the same size and encoding rules as a normal button. A pending draft blocks conversion. A compatible edit skips conversion. The runtime checks the candidate against the latest value after compilation. An invalid reply or a failed preview leaves the original revision active.

A saved app writes both revisions before it publishes a `CRDAT003` record with two payloads. Each revision now has its own value. **Undo** restores the old program with the old text. A second **Undo** returns to the new program with its most recent edit. The next successful build replaces the inactive revision and its rollback data. The two slots provide one step of history. A user still needs a separate backup for personal files.

The [KVM test](../scripts/test_migration_boot.py) needs a Linux host with nested SVM and the [builder files](generated-tasks.md#live-compiler-test). The test creates temporary disks. It fills a test EFI partition and checks recovery on a separate boot. The final two boots omit the compiler disk and check both directions of the revision change.

```sh
python3 scripts/test_migration_boot.py --efi dist/cranos_demo_wgpu.efi \
    --builder /path/to/slotb_builder.img --initrd /path/to/CRANOSBL.CPO \
    --kernel /path/to/vmlinuz-linux-lts
```

### Execution contract

The runtime supplies a private buffer to each invocation. The first argument selects a button. Button zero returns the current value. The second argument points to the buffer in user space. The remaining arguments hold the lengths of the current value and input. The buffer reserves 16 KiB each for the current value, the input and the candidate output. The host rejects overlap with ELF data segments. It checks the response version and size before it validates UTF-8. It copies the output from a fixed location and clears the exchange after the call. Both the handler and its preview run in Ring 3. The host still owns the Cranpose controls. Full process isolation remains a separate milestone.

### Two-app test

The [test](../scripts/test_application.py) requires one saved timer with a nonzero paused reading and two laps. Both boots use the same EFI partition without a loaded model. The first boot needs the builder. The second can omit its disk. The test creates a new saved app named Notes.

```sh
python3 scripts/test_application.py HOST write --capture application-test
python3 scripts/test_application.py HOST reopen --capture application-test
```
