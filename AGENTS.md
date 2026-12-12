# CranOS development

Read [the architecture](docs/architecture.md) and [the active roadmap](https://github.com/samoylenkodmitry/cranos/issues/1) before planning a feature. Work in dependency order. Update the issue with merged evidence and the next unverified step.

CranOS remains the bare-metal host. A Linux or macOS result can establish a comparison. A compatibility milestone needs a run under CranOS. Keep personal applications and machine-specific logs outside the public tree.

Give each platform interface a second consumer. Keep application fields and business rules out of common storage and kernel interfaces. Preserve existing installations. Test cancellation or failure as well as success. Verify the distributed EFI image. State which results came from a host test, an emulator or hardware.
