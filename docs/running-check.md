# Check of a running CranOS

`scripts/check_running.py` checks the CranOS that runs on a computer and compares its times with an earlier version. Run it after each installation, while nobody uses the computer. It needs no preparation and no root. It never restarts the computer.

```sh
export CRANOS_TOKEN=...  # Only for a CranOS with a token.
python3 scripts/check_running.py --host ADDRESS --folder ~/cranos-checks \
  --linux "Name in the launcher" \
  --windows 'C:\Windows\System32\charmap.exe' --disk vol0:/cranos/windows.img \
  --model model.gguf --need linux,windows,model
```

The script leaves out a part without its argument. `--prepare` names a Linux program for the click on a prepared program, see below. `--need` makes a part that did not run a failure. `--card` names a Linux program that draws with the graphics card. It opens beside the model. `--folder` holds the numbers of all runs. It must be outside of the repository, because the evidence of a failed step has names of windows and lines of the log.

## Steps

| Step | A failure |
| --- | --- |
| Start of the computer | CranOS crashed since the last check. |
| Stored systems | The stored Linux or Windows is missing, or CranOS prepares one now. |
| A Linux program | A start did not come from the stored Linux or from the copy that CranOS prepared. The program shows no typed text or does not end. |
| A prepared Linux program | CranOS does not prepare the program in 150 s. Time above 94 °C and the preparation of other programs do not count. A click did not continue the prepared memory. The program shows no typed text or does not end. |
| A Windows program | A start did not come from the stored copy. An interrupt woke no processor. The program draws nothing after a key. |
| The model | It does not run on the chosen device. It gives no answer after a stopped one. |
| A program starts beside the model | The model stops, or the desktop stands still for 100 ms. |
| A Windows program beside the model | The model stops. |
| The model starts beside a program | The same, or the program shows no typed text any more. |
| Everything ends | A program, memory or a new error in the log stays. |

The model waits while the graphics card is too hot. The script names this pause and leaves its numbers out. A pause without this reason is a failure.

Each start of a Linux program has a line with its steps: when the guest ran, its first read and its first window. A picture of a whole X11 display has no step for the window. The line also has the time of all reads from the image and the work of the processors until the first picture. The reads happen one after another. Two processors at work count twice. Another line counts the reasons for which the guest gave a processor back to CranOS, also in other open programs. The end of the line has four parts of this work: the runs of the guest, the first writes to 2 MiB of the stored Linux with a copy, the first uses of 2 MiB of empty memory, and the short waits of a processor without work. The disk also makes copies and empty memory, so these two can hold time outside of the processors of the guest. All times begin when CranOS starts to build the guest, so the start in the table is longer.

Two more lines describe the times in which no processor of the guest worked. The first one names the longest of them. Several waits with less than 0.5 ms of work between them count as one wait in pieces. The second one sums all of them by the event that ended them and by the requests that were open. "Another processor" means that one processor woke another one and then had no more work itself. This time is the way of the wake and belongs to CranOS, not to the program. "The timer" can be a helper that looks for work each millisecond and cuts a long wait into pieces. An open request to the card or to a disk then shows what the program waits for.

The first start of a program can read the disk, so it has its own number. The script takes the middle value of three later starts. The time of a start holds the requests of the script. A desktop at rest answers them later, so these requests can take 0.7 s. The number "by the log of CranOS" is the time from the start of the container to the first picture.

CranOS starts a program that a person uses before the next click and keeps its memory. `--prepare` names a program for a measurement of this click. When this program has a home, the script adds the entry "CranOS check" to the launcher. The entry has no home, so no home changes. CranOS allows two entries of one program only when they draw in different ways. So the entry draws without the graphics card, and the program must have an entry with it. Otherwise the step counts as "not run". The script opens the program once, waits for the preparation and measures the clicks. CranOS prepares a program only when nobody has used the computer for 10 s and 4 GiB of memory are free. Then it removes the entry and its memory. The next run removes an entry that an interrupted run left there.

The last step compares the memory of all guests with the memory before the check. The storage service keeps files that it read, up to 1 GiB, also after the end of a program. It gives them back about a minute later. The check leaves this service out and prints its memory in a note. `GET /vm/snapshots` has it as `storage_service_bytes`.

Windows can have one processor or two of them, see [the stored Windows](windows.md#the-stored-windows). `--processors` names the number for this run. When the stored Windows has another number, the step counts as "not run". Without `--processors` the step also counts as "not run" while CranOS replaces the stored Windows after a change of this setting.

## Result

The script compares with the last run of another version. `--against` names a version. The name of a version is the start of its hash, or the text of `--version`. A CranOS that was not started by its update program does not know its hash. It needs `--version`, for example with the commit.

A time is worse when each new value lies outside of the old ones and the middle value moved by more than the limit in `LIMITS`. This needs three values on both sides. The table marks a number with fewer values, but it changes no exit code.

The time of a start holds the requests of the script. `longest request during a start` is the slowest of them, and a note names what it asked for. A slow answer or a slow network raises this number together with the time of the start, but not the time by the log of CranOS.

The exit code is 0 without a finding, 1 after a failed step and 2 when only a time got worse.

## Limits for the computer of a person

- The script ends only what it started. It opens no Windows program and no model beside one of a person, and no Windows from another disk than the stored one. The step then counts as "not run".
- The Linux program opens in a temporary session. It changes no home and keeps no memory.
- CranOS can keep the memory of a program without a home after a close. A start would continue this program and the end would delete its memory. The step then counts as "not run". Quit the program first or name another one.
- The script types only into its own window in front.
- It stores a picture of the screen only with `--pictures`.
- The end of the model clears the chat. A text that waits in the input field of the chat goes away too.
- It stops at 100 °C and waits up to a minute for 92 °C before each measurement.

## Repaired points

Many repairs of [issue 415](https://github.com/samoylenkodmitry/cranos/issues/415) ran only in an emulator. `scripts/check_points.py` uses CranOS as a person does and names each point whose repair works on this computer. It takes about three minutes.

```sh
python3 scripts/check_points.py --host ADDRESS --folder ~/cranos-checks \
  --linux "Name in the launcher" --look "Another name" --editor "Name of an editor" \
  --windows 'C:\Windows\notepad.exe' --disk vol0:/cranos/windows.img
```

| Step | Points |
| --- | --- |
| A close keeps the text and the windows of a program without a pause of the desktop. Quit forgets them. The menu bar names the program. | 25, 26, 29, 30 |
| A program whose switch for kept memory is off keeps nothing. | 88 |
| Keep in Dock adds an icon, and Remove from Dock takes it away. | 7 |
| A program that a person closes in the middle of its start does not come later. | 81 |
| A program starts with a home folder on the Linux volume. A Temporary start opens a second program beside the saved one. After a change of a file in the home the program starts without its old memory. | 19, 22, 97 |
| The files of a program are on the disk after its end. | 125 |
| A program opens a text file from the menu Open With and saves it. A second file opens in the program that already runs. A closed program comes back from its memory with the file. The desktop shows no words of developers. | 1, 2, 18, 27 |
| The menu **Open With** names an editor for a text. It names the editor for a picture only behind **Other Programs**. | 39 |
| Files makes, renames, copies and moves files. A file comes back from the Trash. | 6 |
| Home, End, Ctrl+A, undo, redo and the mouse work in a text field. | 28, 56, 57 |
| The windows of CranOS show no old names and no words of developers. | 75, 78 |
| The desktop goes on while a web server gives no answer. | 16 |
| The storage service writes on the volume that holds the memory of programs. | 22 |
| A Linux program and a Windows program have the look of the desktop at their start and follow Dark and Light. | 119 |
| The menu bar shows the time of the zone. | 11 |
| The desktop goes on during a search for models. | 90 |
| Files does not open on the partition that starts the computer. | 72 |
| CranOS sends data with more than 50 MB/s. | 95 |
| The clock is less than 200 millionths wrong. | 33 |

`--linux` names a program that shows typed digits and nothing that moves, for example a calculator. Its entry needs a home and the graphics card. The script opens the program by the own entry "CranOS check", see above. `--editor` names a program that opens text files and saves them with Ctrl+S. Its entry needs a home and the graphics card too. `--look` names a program that follows Dark and Light. `--windows` and `--disk` name such a program inside of Windows and the disk of Windows. The script reads only how bright its window is. Without these arguments their steps count as "not run". `--only` takes numbers of points. CranOS must reach a port of the computer that runs the script, or the step with the web server counts as "not run". `--own-address` names another address for it. The step for the network needs a cable for 1 Gbit/s on the whole way. A slower result counts as "not run", because the script cannot tell the reason. The time in the menu bar needs a time zone in the settings.

The script writes only in its own folder on the Linux volume. This folder also holds the home of the own entry. The script changes the look and the icons of the dock for some seconds. At the end it puts both back and removes the folder, the entry and its memory. A window of CranOS that is open stays as it is, and the step that needs it counts as "not run". The exit code is 1 after a failed step or when something stays.

`points.json` in the folder of the run holds the state of each point.

## Tests

`scripts/test_check_running.py` runs the script against a small imitation of CranOS with 27 faults. `scripts/test_linux_base_boot.py` runs the Linux part in an emulator, also without the stored Linux. The emulator has no stored Windows and no graphics card. These parts need the hardware.

`scripts/test_check_points_boot.py` runs the check of the points in an emulator, also with a fault for each step and after a stop by a person. The steps for Dark and Light and for files in an editor need a real program, so the test runs them only with `--look-image`. The emulator has no model.
