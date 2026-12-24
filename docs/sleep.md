# Sleep

CranOS has no sleep state yet. This page says what it offers instead, what the sleep state S3 needs and what can damage the data of a person. No part of S3 has code.

## Today

"Save and Shut Down" keeps the memory of the open programs on the disk and turns the computer off. The next start opens the programs again. [The architecture](architecture.md) describes the list and its limits. The battery loses nothing while the computer is off. The next start takes the time of a normal start.

A closed lid does not start this. A program can ask its question about unsaved work while nobody sees the display.

## What S3 needs

| Part | Exists | Missing |
| --- | --- | --- |
| Way in | The reader of the ACPI tables and the registers for S5 | The values for S3, the wake address in the FACS, the methods `_PTS` and `_WAK`. CranOS runs no ACPI code. |
| Processors | The start of the other processors | The return of the first processor from real mode, then its registers, SVM, the interrupt controllers and the IOMMU |
| Clock | The reader of the hardware clock, in seconds | A new offset for CranOS and for each guest, because the TSC can start at zero |
| NVMe | A stop with a shutdown notice. The driver builds its queues again after a disk returned to the bus. | The same path for a planned stop, with the requests of the guests held back |
| SATA, USB, sound, network, Wi-Fi | A start and a stop | A second start in a running system |
| Display | The mode that the UEFI firmware set | A way to set a mode. The firmware does not do it after S3, so the display can stay dark. |
| Guests | A barrier that stops all processors of one guest | A stop and a new start of the GPU service, because it holds the real device. Programs that draw through it lose their GPU memory. |
| Watchdog | A start and the regular reset of its timer | A stop before the sleep and a start after it |

QEMU can test all of this except the GPU, the display, Wi-Fi, the touchpad, the lid and the use of the battery.

## Rules for the data

- S3 keeps the open work only in the RAM. An empty battery or a failed wake loses it. So each sleep must first write the files and the copies, as "Save and Shut Down" does it.
- The storage guest must write its files, and CranOS must flush each disk before the sleep.
- Another system can change a disk during the sleep. A mounted file system would then write old metadata over it. So the storage guest unmounts before the sleep and starts new after it. It never returns from a copy.
- The file systems stay read-only after the wake until each disk answers with the same identity and size.
- A copy works once. A second return would bring back an old state of a program whose files are newer.
- The copies can hold passwords. CranOS does not encrypt them. The lock screen does not protect a disk from another system.

## Order

1. S3 in QEMU without a GPU.
2. The display mode after the wake, on hardware.
3. S3 on a laptop, with its owner present.
