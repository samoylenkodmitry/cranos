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

The [mixer](../crates/cranos-runtime/src/audio/mixer.rs) accepts up to eight sources. Each queue holds 160 ms. The process handle or the Linux application instance and surface identify the owner. A closed guest cannot write to a new guest in the same slot. The mixer adds each channel in 32 bits and clamps the result to signed 16 bits. A gap contributes silence. The HDA summary counts underruns once per interrupted source until samples resume.

The desktop poll reads the HDA link position and clears consumed frames. It queues at most 50 ms of mixed audio ahead of that position. An individual stop can leave that much sound in the shared buffer. The last stop clears the buffer on the next poll. The device parks after 200 ms of silence. A poll stall longer than a full DMA lap (about 2.73 s) can repeat samples before recovery. The next poll restarts the stream in that case. Device removal and physical playback still need hardware tests.

The [stream test](../scripts/test_audio_boot.py) records two native processes in one boot. The first saves a file while both play. The test checks both tones through a buffer wrap. It then checks the remaining tone after one exit and silence after both exits. A new process reads the saved pitch.

```sh
python3 scripts/test_audio_boot.py --efi dist/cranos.efi \
    --app dist/stream.elf --stream --capture dist/stream-test
```

## Linux producers

The [Linux installer](linux-window.md#speaker-output) can grant local output. Linux mixes applications within one guest through ALSA dmix and snd-aloop. The unprivileged capture process submits up to 240 frames per call. VMMCALL 0xc4a00011 takes a page-aligned writable user pointer in RBX and a byte length in RCX. RAX returns accepted bytes, zero for a full queue or UINT64_MAX for an invalid request. The writer drops a whole period on backpressure. It makes at most four attempts when page translation fails.

The single-vCPU and SMP handlers derive the binding from the calling VM. The kernel copies samples into its queue. It retains no guest pointer. A guest with a headset route keeps its existing transport. The speaker mixer does not forward streams to the headset. The native recording test covers the common output path. The ALSA capture test uses the null device and replaces VMMCALL. A full Linux guest test requires AMD SVM.

## Headset playback

The headset receives a copy of the current stereo clip after the HDA controller starts. The driver accepts up to 512 KiB for native playback. The process limit remains 60000 frames. A replacement clears the previous clip. A successful stop cancels any samples still on the host. The game has an independent audio queue.

The host timestamps each packet from its first sample at 48 kHz. Each poll sends up to four packets of five milliseconds each. A late poll skips older samples to keep pace with the local device. The final packet can contain fewer samples. Blocking tone playback services the headset during each wait.

The `vr_runtime` object at `/vr/status` reports two counters since boot. The `host_audio_skipped_frames` counter counts stereo frames skipped after a late poll. The `game_audio_queue_overflows` counter counts packets evicted from the game queue before transmission. The receiver measures its own buffer underruns separately.
