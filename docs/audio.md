# Audio output from an independent process

The first audio operation plays one bounded clip. The [test program](../crates/cranos-user/src/bin/music.rs) uses the existing Cranpose desktop MusicPlayer and its piano renderer in a user process. The service handles only PCM samples. The program also uses the [private file service](private-files.md) to remember a pitch.

## Boot test

The [audio test](../scripts/test_audio_boot.py) uses QEMU with KVM and the WAV backend. The recording stays on the test host. A wall clock comparison measures early cancellation. The virtual device needs no external speakers.

```sh
bash scripts/build.sh
bash scripts/build_user.sh
python3 scripts/test_audio_boot.py --efi dist/cranos.efi \
    --app dist/music.elf --capture dist/audio-test
```

The first boot omits the device. Five further boots record the following cases.

| File | Test |
| --- | --- |
| cut.wav | The host stops the owner after 200 ms. The recording must end early. |
| busy.wav | A second process tries to play. Its exit must leave the first clip audible for its full duration. |
| denied.wav | A changed executable digest must produce no signal. |
| change.wav | The first note has a 440 Hz fundamental. A click changes the pitch to 880 Hz. |
| restart.wav | A fresh session must recover the saved pitch and play 880 Hz. |

The test checks the rendered status of a competing client. It measures frequency in the samples from the emulated device. The color frames serve only as test output. An audio failure cannot pass the pitch check with a successful status alone.

## Access and protocol

The installer places one uppercase ELF filename and its SHA-256 digest on each line of `EFI/cranos/AUDIO.CFG`. Whitespace separates fields. The limit is 4096 bytes. Duplicate names invalidate the policy. The [process loader](processes.md) checks the exact file bytes at each launch. Audio permission and file permission are independent.

The process writes interleaved signed 16-bit little-endian stereo frames into its exchange buffer at offset zero. The sample rate is 48 kHz. The process returns [PLAY](../crates/cranos-runtime/src/audio.rs) with a frame count from 1 to 60000 in the low 16 bits. STOP takes a zero count. The four requests per frame include file operations. The host returns the result on the next entry in RDX. The service distinguishes a busy output from a denied request or an unavailable device.

The host gives each authorized process its own output handle. The Intel HDA driver copies the clip into a driver-owned buffer and clears the remaining samples. A second process receives a busy result while the owner plays. The owner can replace its clip. A closed window leaves its process running. Process exit releases its output. The driver checks ownership before stopping the device. A reset by a legacy system sound clears the previous owner.

## Continuous speaker output

A native process with the same audio grant can submit STREAM with 1 to 2400 frames. The input format matches PLAY. A successful call appends all samples. BUSY leaves the queue unchanged. STOP or process exit releases that source. The older PLAY operation retains its exclusive short clip contract. It returns BUSY during streaming. Legacy system sounds can still interrupt DMA.

The [mixer](../crates/cranos-runtime/src/audio/mixer.rs) accepts up to eight sources. Each queue holds 160 ms. The process handle or the Linux application instance and surface identify the owner. A closed guest cannot write to a new guest in the same slot. The mixer adds each channel in 32 bits and clamps the result to signed 16 bits. A gap contributes silence.

A new source joins the mix with 20 ms of samples in its queue, or 60 ms after its first sound. The silence before the first sound does not count. A Linux guest delivers up to 16 ms of audio at once, so the reserve covers the pauses between its timer ticks. An interrupted source waits for the same reserve. One interruption therefore makes one gap and one count in `underruns`. The other sources continue. A source that sends only silence for one second leaves the mix until its next sound. The output can then stop, and an idle guest can stop its packets without a count in `underruns`.

A source can run late while another one has samples in its queue. The mixer waits for it until the device has less than 20 ms of audio left. Then the late source leaves the mix and the others fill the buffer. The late source comes back with its whole lead after one gap. A shorter gap would restore less lead and lead to more gaps. This is a known limit: the emulator runs showed gaps of up to 50 ms in a playing guest at the start of another one, or about one second after its own start.

The [player](../crates/cranos-runtime/src/audio/player.rs) reads the HDA link position and clears consumed frames. It keeps up to 50 ms of mixed audio ahead of that position. The desktop poll moves this clock. Each packet from a Linux guest moves it too, on the core that runs the guest. Playback of a guest continues while a long task blocks the desktop core, such as the memory snapshot of another guest.

A native process runs on the desktop core, so an idle core covers it. While sound plays, the lowest pooled core wakes every 5 ms. It refills the device when no core did so for 10 ms. It also looks after its share of each parallel job, and between two blocks of 2 MiB while all cores copy or check the memory of a Linux program. It never waits for a lock and tries again at its next turn. The sound poll of the desktop core does not wait for it either. A call of a program for its sound can wait for one step, as it does for a packet of a guest. Without sound this core sleeps as before. After the stop of the stream or of the driver it does not touch the device. The samples in the queue of the program cover up to 160 ms. The program itself runs on the desktop core, so a longer pause still gives a gap. The copy of the memory of a running program makes such a pause, 154 to 348 ms for 1.2 GiB in the emulator. Only `POST /vm/snapshot/app` with `exit: false` and the close of a program with a passed-through device start this copy.

Virtual machines take the cores from the top down. The lowest one goes last. Three Linux programs with four processors each and the graphics service take all cores of a computer with 16 cores. Then each core of a machine looks at the sound device every few milliseconds and refills it like the idle core. While the lowest core works on one long piece of a job and no machine runs, only the desktop core refills the device.

`spare_core` in `GET /audio` counts since the boot: `turns` are the wakes of the idle core. They stand still while machines have all cores. `refills` are the steps of the idle core or of a machine core for a late desktop core, `locked` the turns that found a lock taken, and `missed` the steps of any core that came more than 20 ms after the step before. `longest_us` is the longest time for which such a core held the locks. `longest_packet_us` is the same for the packet of a guest.

A guest that waits for its disk has no such cover either. The desktop core serves the disks of the guests, so a blocked desktop core can stop all CPUs of a guest during a read. The launch of an application then silences another one that still loads its files. An emulator run showed gaps of up to 166 ms.

An individual stop can leave 50 ms of sound in the shared buffer. The last stop clears the buffer on the next poll. The device parks after 200 ms of silence. A stall of both clocks longer than a full DMA lap (about 2.73 s) can repeat samples. The next poll restarts the stream in that case. Physical playback still needs a hardware test.

The [stream test](../scripts/test_audio_boot.py) records two native processes in one boot. The first saves a file while both play. The test checks both tones through a buffer wrap. It then checks the remaining tone after one exit and silence after both exits. A new process reads the saved pitch.

```sh
python3 scripts/test_audio_boot.py --efi dist/cranos.efi \
    --app dist/stream.elf --stream --capture dist/stream-test
```

## Status

`GET /audio` and the `system` tools report the output. `output` is `none` without a device, `idle`, `playing` or `lost`. `output_restarts` counts the restorations of a lost device. `underruns` counts the interruptions of all sources since the boot. `dropped_frames` counts the frames of guests that met a full queue. Each entry of `active_streams` has its own `underruns` and `dropped_frames`. The settings window shows the same values in the device line.

`causes` splits `underruns`, for each stream and in total. Its three counts add up to `underruns`.

| Cause | Meaning |
| --- | --- |
| `late_alone` | The source had no samples when the device ran empty. No other source had any, so the output became silent. |
| `late_in_mix` | The source had no samples in time. Another source had some, so the late one left the mix. |
| `device_empty` | The source had samples in time. No step of the player moved them into the device buffer. |

The time of the packet decides between the first and the last cause. A step often follows a packet at once, so the packet that finds a gap is already in the queue. It came after the device ran empty. Its source is late. The device counts as empty with less than 5 ms of audio left. The end of a sound looks like a late source and counts as one. A route without speakers has no device that runs empty. It counts only `late_in_mix`.

`gaps` holds the last 16 gaps since the boot in memory. The oldest one comes first. The kernel log has no line for a gap. All times are in microseconds. The values that end in `frames` count stereo frames at 48 kHz.

| Field | Meaning |
| --- | --- |
| `number` | The first gap has the number 1. A jump between two replies means that older gaps are lost. |
| `at_us` | The time of the count on the clock of `now_us` in the same reply. |
| `lead_frames` | The audio left in the device buffer at that time. A route without speakers has `null`. |
| `since_step_us` | The time since the previous step of the player. A long time shows that neither the desktop poll nor a packet moved the clock. |
| `device_ahead_frames` | The frames taken by the device since its start beyond 48 kHz. A fast device uses up the lead of a source that is in time. It then counts as a late source. The value also contains the difference between the clock of the device and the clock of the processor. |
| `sources` | All open sources. `cause` is `null` for a source without an interruption. |

`start_ahead_frames` belongs to the device. It holds the frames taken by the device beyond 48 kHz in the first half second after its last start. The player starts with a lead of 50 ms, and these frames are missing in it from then on. The emulated device of QEMU takes 700 to 1,400 frames, which is 15 to 29 ms. The value is `null` until a sound has played for half a second.

Each source of a gap has `queued_frames` and `since_packet_us`, the time since its last packet. A packet that finds the gap has a time near zero. `pause_us` then holds the pause before the packet that filled the empty queue. It is `null` without such a packet since the previous step.

## Loss of the output

The driver gives up the device in four cases. The stream does not start. The stream does not stop. The device reports no running stream, or it answers no access. The position stands still for 250 ms during playback. The driver then clears the DMA buffer. The state becomes `lost`.

The queues of all sources empty in real time while the device is away. A client continues and its queue stays below 160 ms. The desktop poll tries to restore the device at once. The pause after a failed attempt is 500 ms. It doubles with each further failure, up to 60 seconds. A loss soon after a restoration also waits for this pause and doubles it. The pause ends after five seconds of playback. An empty PCI slot keeps the pause of 500 ms, because this check costs no time. The restoration writes the bus address and the command register, resets the controller, starts the verb rings and repeats the settings of the codec. It uses the DMA memory of the first start. Playback continues with the current samples of each source.

A codec that loses its settings while the controller still moves the position stays unnoticed. A controller from another PCI address also needs a new boot. A controller that does not leave its reset costs the desktop core up to 40 ms at each attempt, in the end once per minute. Such a controller can stay lost for a minute after it works again.

The [loss test](../scripts/test_audio_loss_boot.py) needs KVM. It writes the device registers through the debug port of QEMU. It stops the stream, takes the converter off the stream, resets the controller and switches the power of the PCI slot for three seconds. The recording must contain the tone again after each fault. Two more faults follow directly. Their pauses must grow.

```sh
python3 scripts/test_audio_loss_boot.py --efi dist/cranos.efi \
    --app dist/stream.elf --capture dist/loss-test
```

## Linux producers

The [Linux installer](linux-window.md#speaker-output) can grant local output. Linux mixes applications within one guest through ALSA dmix and snd-aloop. The unprivileged capture process submits up to 240 frames per call. VMMCALL 0xc4a00011 takes a page-aligned writable user pointer in RBX and a byte length in RCX. RAX returns accepted bytes, zero for a full queue or UINT64_MAX for an invalid request. The writer drops a whole period on backpressure. It makes at most four attempts when page translation fails.

The single-vCPU and SMP handlers derive the binding from the calling VM. The kernel copies samples into its queue. It retains no guest pointer. The native recording test covers the common output path. The ALSA capture test uses the null device, replaces VMMCALL and lets single ALSA calls fail.

The capture process has no supervisor, so only a signal ends it. ALSA ends a blocked read with an I/O error after 100 ms without progress. A stalled virtual CPU causes this error. The process then stops the capture and prepares it again. After a second failure in a row it opens the device again. The pause between two attempts grows from 10 ms to 100 ms. The same pause applies when the kernel rejects the sound. A client program gets such errors as well. CranOS cannot bring back the sound of a program that gives up. The capture process is one of the [guest tools](linux-window.md#guest-tools), so an installed image gets the one of the running CranOS.

The programs of a busy guest can hold all of its CPUs for longer than 20 ms. The start script therefore gives the capture process a real-time priority. ALSA keeps up to 160 ms of sound for it. A program can fill [up to 80 ms ahead](../scripts/linux_app/asound.conf). The settings of ALSA are a guest tool too. A capture returns after each period of 5 ms, so this buffer adds no delay. A delay of the guest that is longer than the reserve still makes a gap, but no sound is lost.

The capture stops after two seconds of silence when no program has an open sound output. The process then waits for an event of the loopback card. Before this, each idle guest with sound woke its processor and CranOS 200 times in a second.

The [guest test](../scripts/test_audio_guests_boot.py) needs AMD SVM, or KVM with nested SVM. It records two Linux guests with different tones on the two channels. Both play through a series of file saves for longer than one DMA lap. The second guest stops. In a second run it resets its virtual machine. The first tone must continue both times. The output must stop after the last exit. The option `--chrome` plays the second tone with Web Audio in Chrome. The option `--busy-host` accepts gaps, because other work on the host causes them. Each tone must still play until its end.

With `--native dist/stream.elf` the test plays a native tone during five starts and closes of a Linux program. The last one uses 1 GiB, and CranOS copies this memory while the program runs. No gap may have the cause `device_empty`. The idle core must have no turns without sound. A restart during the tone must reach the next boot.

The [stall test](../scripts/test_audio_stall_boot.py) uses the same image and options. It stops all virtual CPUs of the machine 153 times for 0.12 to 2 seconds. The time counter runs on, as during a long disk wait of a guest. The tone must come back. The stop also holds the clock and the desktop core of CranOS, so the test does not show a busy desktop core. Both tests use the capture process of the EFI. The option `--bridge` takes the source of another one.

The option `--busy-guest` of the guest test plays one tone for a minute, while twelve programs of the same guest work without a pause. The recording must have no break after the first five seconds.

```sh
python3 scripts/linux_app/build.py --out apps.img --calculator --audio KERNEL_VERSION
python3 scripts/test_audio_guests_boot.py --efi dist/cranos.efi --image apps.img \
    --kernel /boot/vmlinuz-linux-lts --initrd dist/CRANOSBL.CPO --capture dist/guest-test --chrome
```

## Output route

| Route | Speakers | Headset |
| --- | --- | --- |
| Auto | without a connected headset | with a connected headset |
| Speakers | yes | no |
| Headset | no | yes |
| Both | yes | yes |

The mixer renders each frame once. The headset receives a copy of the frames that enter the speaker buffer. A route without speakers has no device clock. It consumes the queues in real time. A muted output does the same without a render. The [route test](../crates/cranos-runtime/tests/audio_player.rs) sends numbered frames through a model of the device. No output repeats a frame, also after a change of the route. The change drops up to 50 ms from the speaker buffer.

All programs of one guest share one capture process. A guest of a VR game uses it as well. The launcher starts no second reader of the loopback device.

## Headset playback

The headset receives a copy of the current stereo clip after the HDA controller starts. The driver accepts up to 512 KiB for native playback. The process limit remains 60000 frames. A replacement clears the previous clip. A successful stop cancels any samples still on the host. The game has an independent audio queue.

The host timestamps each packet from its first sample at 48 kHz. Each poll sends up to four packets of five milliseconds each. A late poll skips older samples to keep pace with the local device. The final packet can contain fewer samples. Blocking tone playback services the headset during each wait.

The `vr_runtime` object at `/vr/status` reports two counters since boot. The `host_audio_skipped_frames` counter counts stereo frames skipped after a late poll. The `game_audio_queue_overflows` counter counts packets evicted from the game queue before transmission. The receiver measures its own buffer underruns separately.
