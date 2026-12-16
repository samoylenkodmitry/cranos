# Desktop boot timing

The 50 ms experiment starts when the firmware returns success from
`ExitBootServices`. A useful desktop must paint a frame and process input.
The earlier power-on interval needs a firmware record or an external
measurement. CranOS cannot infer that interval from the kernel uptime.

## Clock and compatibility

The loader keeps the existing `BootInfo` layout and passes its address in
RDI. It passes the little-endian tag `CRANTSC1` in RSI, the loader entry
counter in RDX and the counter after successful exit in RCX. A previous
kernel ignores these registers. A missing tag or inconsistent counter order
causes the new kernel to omit `loader` and `entry`. Other milestones then use
kernel entry as their origin. Such a boot cannot establish the 50 ms target.

The bootstrap CPU records raw TSC values before calibration. The kernel
converts deltas to microseconds once the desktop has processed its first
loop. The `clock` field identifies the source of `hz`. The base frequency
gives an estimate. The fixed fallback frequency cannot support a performance
claim. QEMU instruction counting provides a virtual clock.

## Reading a sample

| Field | Meaning |
| --- | --- |
| `BOOT_US loader` | Loader entry through the successful firmware exit, including retries |
| `BOOT_US entry` | Firmware exit to the kernel entry sample |
| `BOOT_US cpu` through `ui_tests` | Cumulative completion times from the same origin. Subtract adjacent fields to isolate each phase. |
| `BOOT_US pci` | End of shared PCI discovery. Subtract `i2c` to isolate the inventory scan. The `usb` and `nvme` intervals now measure driver setup on that inventory. |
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

The kernel scans all 256 buses of segment zero once before it starts USB
and NVMe. The inventory records the boot addresses. Drivers read live
configuration registers for operations that depend on current state.

The following test puts one xHCI controller on function one of a shared
slot. A bridge leads to the second controller. The test checks the USB
keyboard binding and the NVMe boot volume. It queries the inventory over
Ethernet. A second boot replaces NVMe with a SATA disk and checks that
the same USB and network devices work. The SATA check covers AHCI disk
detection. The FAT32 driver still mounts EFI partitions only on NVMe.
A regular timing boot also covers a machine without xHCI.

```sh
python3 scripts/test_pci_boot.py --efi dist/cranos.efi
```

QEMU builds with the `pci_cfg_read` log backend can also count accesses
to the last empty slot. The additional `--trace-reads` option expects
one read there with the Q35 test topology and OVMF.
