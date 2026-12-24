# CranOS development

Read [the architecture](docs/architecture.md) and [the active roadmap](https://github.com/samoylenkodmitry/cranos/issues/1) before planning a feature. Work in dependency order. Update the issue with merged evidence and the next unverified step.

Read the [container model](docs/architecture.md#the-container-model) before changing app launch or storage. Native apps come first. Every legacy Linux or Windows app runs in a dedicated or shared container. One booted Linux is stored for all Linux apps. One booted Windows is stored for all Windows apps. A launch reuses a compatible running group or forks the stored system and attaches the app image and home, even after a cold power-on. Never boot a guest at a launch. Never tie the stored system to one app image. The app then starts or resumes. Closing one app must preserve the others in its group.

CranOS owns the window frame and controls. Keep window actions consistent across native and legacy apps. Use declared capabilities and container settings. Never select behavior by app name, executable name or window title.

An installed Windows system can supply a prewarmed container and storage. The guest keeps changes to the system image in a separate layer. A Linux partition can hold CranOS files under `cranos`. Never use the installed Arch Linux system as the runtime. Never mount its system root for an app or enter it with `chroot`. Record gaps in [issue 415](https://github.com/samoylenkodmitry/cranos/issues/415).

Read the [shared GPU design](docs/architecture.md#shared-gpu) before changing graphics or model execution. One driver must serve accelerated windows and the offline model. Keep the display and conversation alive during a pause. Never choose a GPU owner at power-on from past use. Test both launch orders. Record hardware evidence for [point 117](https://github.com/samoylenkodmitry/cranos/issues/415).

CranOS remains the bare-metal host. A Linux or macOS result can establish a comparison. A compatibility milestone needs a run under CranOS. Keep personal applications and machine-specific logs outside the public tree.

Give each platform interface a second consumer. Keep application fields and business rules out of common storage and kernel interfaces. Preserve existing installations. Test cancellation or failure as well as success. Verify the distributed EFI image. State which results came from a host test, an emulator or hardware.
