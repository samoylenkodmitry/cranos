# CranOS development

Read [the architecture](docs/architecture.md) and [the active roadmap](https://github.com/samoylenkodmitry/cranos/issues/1) before planning a feature. Work in dependency order. Update the issue with merged evidence and the next unverified step.

Keep the [container model](docs/architecture.md#the-container-model) in each change. Our own software comes first. Each Linux or Windows program runs in its own container or in a shared one. A start forks a stored, prewarmed container or a kept program, also after a cold power on. Never replace this with a cold boot, a `chroot` or a mount of an installed Linux system. The partition of an installed Linux system is plain storage for the folder `cranos` and nothing else. An installed Windows can be a container and storage. As a container it only reads the real disks. Each program behaves in the same way. Never add code for the name of one program. Name a gap in issue 415 before you work around it.

CranOS remains the bare-metal host. A Linux or macOS result can establish a comparison. A compatibility milestone needs a run under CranOS. Keep personal applications and machine-specific logs outside the public tree.

Give each platform interface a second consumer. Keep application fields and business rules out of common storage and kernel interfaces. Preserve existing installations. Test cancellation or failure as well as success. Verify the distributed EFI image. State which results came from a host test, an emulator or hardware.
