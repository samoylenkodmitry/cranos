# Desktop boot timing

The 50 ms experiment starts when the firmware returns success from
`ExitBootServices`. A useful desktop must paint a frame and process input.
The earlier power-on interval needs a firmware record or an external
measurement. CranOS cannot infer that interval from the kernel uptime.

## Loader work

The loader keeps a linear 1920 by 1080 console when it already has one.
Otherwise it stops the mode search at the first suitable 1920 by 1080
candidate. The firmware owns the active mode. The loader releases each
temporary result of [GOP QueryMode](https://github.com/tianocore/edk2/blob/master/MdePkg/Include/Protocol/GraphicsOutput.h).
The console retains failure reports and the trial slot messages.

Every [kernel generation](kernel-updates.md) uses the same ELF reader. The reader checks
the load ranges and entry address before it requests pages. It copies
ordered segments directly into those pages and clears every gap including
the last page tail. It clears the whole allocation first when segments
overlap or appear out of order.

The slot test needs the default release kernel and the cadence application
from the build commands below.

```sh
python3 scripts/test_efi_slots.py --efi dist/cranos.efi --app dist/cadence.elf --kernel target/x86_64-cranos/release/cranos-kernel.elf
```

The first boot verifies the trial watchdog and application presentation.
The second boot supplies an incomplete ELF with matching size and checksum
metadata. The loader must fall back to the embedded kernel. The test opens
the launcher and runs the application again.

## Clock and compatibility

The loader passes the original `BootInfo` prefix in RDI by address.
The little-endian tag `CRANTSC2` in RSI identifies the extended structure.
The tail records the generation and trial flag. It includes SHA-256
digests of the active kernel and consumed trial metadata. It also supplies
the boot partition GUID. The kernel reads this tail only for V2.
Both `CRANTSC1` and `CRANTSC2` supply the loader entry counter in RDX
and the counter after successful exit in RCX. Older kernels can ignore
the new tag and use their own entry time. A missing tag or inconsistent counter order
causes the new kernel to omit `loader` and `entry`. Other milestones then use
kernel entry as their origin. Such a boot cannot establish the 50 ms target.

The bootstrap CPU records raw TSC values before calibration. The kernel
converts deltas to microseconds after the first desktop pass and device probes.
The `clock` field identifies the source of `hz`. The base frequency
gives an estimate. The fixed fallback frequency cannot support a performance
claim. QEMU instruction counting provides a virtual clock.

## Reading a sample

| Field | Meaning |
| --- | --- |
| `BOOT_US loader` | Loader entry through the successful firmware exit, including retries |
| `BOOT_US entry` | Firmware exit to the kernel entry sample |
| `BOOT_US cpu` through `ui_tests` | Cumulative completion times from the same origin. Subtract adjacent fields to isolate each phase. |
| `BOOT_US pci` | End of shared PCI discovery. Subtract `i2c` to isolate the inventory scan. The `usb` and `nvme` intervals now measure driver setup on that inventory. |
| `BOOT_US pci_buses` | Number of buses probed. A full scan visits 256 buses. |
| `BOOT_US esp` | End of the Ring 0 setup and the NVMe FAT scan. The kernel checks the diagnostic marker here. |
| `BOOT_US frame` | First full desktop framebuffer update |
| `BOOT_US ready` | End of startup work after the first frame, including configured model loading |
| `BOOT_US dispatch` | Start of the first regular desktop input dispatch |
| `BOOT_INPUT_US dispatch_to_frame` | First key or button press in a batch that requests a redraw and completes a desktop paint in the same turn, through that paint |
| `BOOT_INPUT_US max_dispatch_gap` | Longest interval between regular dispatches through the first such response, including the final partial turn |
| `application metrics open_to_frame_ns` | Time from opening this surface until its first composited frame reaches the framebuffer. The value stays null until presentation. Opening a stopped process includes loading. |

The input measurement excludes device polling and transport before
dispatch. A framebuffer update alone cannot establish a visible change.
The test also checks the launcher window and verifies that its pixels
appear and disappear. A physical latency measurement needs an external
observation of the display.

## Repeat the check

```sh
bash scripts/build.sh
bash scripts/build_user.sh
python3 scripts/test_boot_timing.py --efi dist/cranos.efi --app dist/cadence.elf --runs 10
```

Each sample starts a new QEMU process with disposable media and no model.
The script prints the median and nearest-rank p95. KVM and software
emulation belong in separate reports. Physical cold starts and warm
restarts each need a separate set of samples. The desktop must also work
when a configured service is unavailable.

## The start of the disks

The kernel stops each NVMe disk and starts it again with its own queues. All disks do this at the same time. The start
waits for the disk with the boot partition and for each disk before it on the PCI bus. Other disks come after the first
picture, before CranOS looks at SATA disks and volumes. So the disks keep their order and their names. A start without
a boot partition on an NVMe disk waits for all of them. The log has a line for each disk:

```
[nvme] 00:03.0 stopped after 12 us, ready after 60 us, gave its data after 300 us
```

## The load of the boot file

`BOOT_US loader` starts with the first instruction of CranOS. The firmware reads the whole EFI file before it. A
firmware with the ACPI table `FPDT` records this time, and CranOS writes it into its log:

```
[firmware-load] before_us=17105481 load_us=424235
```

`before_us` is the time from the reset to the start of this load. `load_us` ends at the first instruction of the boot
file. A boot menu can stand between the firmware and CranOS. The times then belong to the menu. The firmware of QEMU
has no such table, and the line is missing.

The size of the EFI decides this time. The build therefore leaves the symbols out of the kernel in the EFI and packs it
with LZ4. Two power-ons of the test laptop with each file and the same kernel gave these times:

| EFI file | load by the firmware | `loader` | both |
| --- | --- | --- | --- |
| 94.4 MB, plain with symbols | 754 and 821 ms | 145 and 146 ms | 899 and 967 ms |
| 43.8 MB, packed without symbols | 406 and 424 ms | 163 and 163 ms | 569 and 588 ms |

Each MB of the EFI needs about 7 ms there. The unpacking needs about 18 ms more than the copy of the plain kernel.

## The end of the firmware

`ExitBootServices` runs code of the firmware. On the test laptop the loader needs 25 ms before this call. The memory map
and the call then need about 113 ms. CranOS writes the time of each call into its log. This line comes from the emulator:

```
[firmware-exit] calls=1 us=95264
```

A test for one power-on shows which driver of the firmware needs this time. Write the file `EXITTEST` into the folder
`EFI/cranos` of the boot partition and start the computer again. The loader deletes the file first. It then stops the
drivers of the firmware for the USB, NVMe, SATA and network controllers and measures each kind. The line then has the
number of the controllers and the time in microseconds:

```
[firmware-exit] calls=1 us=12332 USB=1:327 NVMe=1:6461 SATA=1:2711 network=1:82806
```

In the emulator the network card needed most of the time. The sum did not get smaller, so an earlier stop alone saves
nothing. The test finds the driver, and a setting of the firmware can then leave it out.

The loader does no test when the file cannot leave the disk. A firmware that hangs in the test needs a new power-on.
CranOS then starts as always, because the file is gone.

```sh
python3 scripts/test_firmware_exit_boot.py --efi dist/cranos.efi
```

## Processor startup

The bootstrap processor sends INIT to each selected processor. It waits
10 ms after the last INIT. Each target then receives its startup vector
in turn. Only one target can read the shared stack pointer at a time.
The bootstrap processor assigns a worker slot only after a primary
thread has sampled the dispatch epoch and reported readiness. A timeout
after the second attempt closes the mailbox and ends startup of further
processors. A late arrival parks without joining a dispatch.

The following test checks the logical processor count and the participation
mask across 200 barriers. The `processor_start` sample covers the interval
between the memory and SMP milestones. It includes platform setup and
timer calibration. The KVM default uses two processors. The default
software emulation run uses one processor and an instruction clock.

```sh
python3 scripts/test_boot_timing.py --efi dist/cranos.efi --app dist/cadence.elf --cpus 8 --runs 5
```

## Desktop startup

A manual boot mounts the NVMe ESP and restores application manifests before
the first paint. The desktop then runs a regular input and presentation pass
before each secondary probe. SATA discovery precedes filesystem mounts
because the block layer assigns SATA indices before USB. Model discovery
follows the mounts. Audio setup precedes Ethernet. The desktop processes input again after
Ethernet setup. A supported physical GPU gets its own turn before archive
discovery. The optional `gpu` field records the end of the firmware
initialization attempt. The desktop publishes
the completed inventory before serving remote clients. The `archives`
timestamp includes the archive scan.

The `dispatch` timestamp can precede `ready`. Each probe still occupies
the bootstrap CPU until it returns. A slow disk can delay the next input
pass. The KVM network test queues F9 during startup. It requires the
System and Triage window and its actual framebuffer update before SATA
initialization completes. A QEMU run without the physical GPU cannot
measure firmware startup latency. GPU setup still occupies a desktop pass.

A configured or firmware-supplied model needs its dependencies before
loading. Those boots run the same probes synchronously. A standalone
application, an air gap request or a diagnostic image also takes that path.

### Diagnostic image

```sh
python3 scripts/make_usb_image.py dist/cranos.efi dist/diagnostic.img --self-test
```

The kernel reads `/EFI/cranos/SELFTEST` from the first NVMe ESP. It requires
exactly the digit 1 followed by a newline. The marker remains in the image
on subsequent boots. The ordinary image keeps the protected mappings and
checks that the application exchange rejects a second owner and discards
a faulted invocation. The diagnostic image also runs the hardware isolation
suite with its intentional timeout. The QEMU tests enable the extra desktop
and rescue checks on that image. The ext4 fixture supplies the rescue
volumes and an audio controller.

## Network readiness

The desktop starts while Ethernet negotiates a link. The network service
checks all candidate controllers for a link. It reduces polling frequency
after 4.2 seconds. Each desktop poll can
advance the address exchange. A DHCP offer alone cannot assign an address.
The client applies the existing static fallback on a live link after a
timeout or rejection.
A machine without a fallback retries acquisition in the background.

The first NIC log line describes the driver. The IP field can still read
`unassigned`. Remote clients need the address from the DHCP lease or the
static fallback. The `net_diag` renewal command now returns the start status
of the exchange. The old address remains active until a new ACK arrives.
The `info` command reports the current address.

The KVM check uses virtual Ethernet devices and boots from disposable media.

```sh
python3 scripts/test_network_boot.py --efi dist/cranos.efi
```

The test sends a virtual key press through QEMU while the link is down.
The desktop must open System and Triage. The test reconnects the link,
checks HTTP access and renews the lease. A second case connects only the
second controller after the fast polling window expires. A separate boot uses an isolated
Ethernet hub with no DHCP server. The test checks the longest gap across a
retry. Another boot verifies the configured fallback.

## Verify PCI discovery

The loader queries the [UEFI root bridge protocol](https://github.com/tianocore/edk2/blob/master/MdePkg/Include/Protocol/PciRootBridgeIo.h)
before firmware exit. It passes the little-endian tag `CRANPCI1` in R8.
R9 holds up to eight segment-zero root bus numbers in ascending byte order
from the least significant byte. Zero padding precedes the required bus zero.
The loader passes no PCI tag when a bridge lacks a usable bus descriptor,
the ranges overlap or the list exceeds eight entries.

The kernel visits each root and follows the secondary bus of each configured
bridge. It probes additional functions only when function zero advertises
them. The inventory keeps bus, device and function order. USB and NVMe share
this inventory. Drivers can still read live configuration registers.

An older loader or an invalid handoff selects the full segment-zero scan.
Inconsistent bridge windows also trigger the full scan. This path fills in
the remaining buses without probing any bus twice. Firmware must describe
every independent root for the shorter scan to cover the whole machine.
The current configuration ports address segment zero only.

```sh
python3 scripts/test_pci_boot.py --efi dist/cranos.efi
```

The first boot tests two buses. One xHCI controller shares a slot with
a bridge. The second controller sits behind that bridge. The test checks
the USB keyboard and the NVMe boot volume through the network console.
The SATA case adds an independent root at bus 80 hex with a third xHCI
controller on bus 81 hex. The test expects four buses. It checks AHCI
disk detection. The FAT32 driver still mounts EFI partitions only on NVMe.

The optional `--trace-reads` check requires the QEMU `pci_cfg_read` log
backend. It checks for a probe on the first secondary bus and rejects
a probe of the last empty slot on bus ff hex in these two configurations.
