# CranOS as a daily driver

CranOS boots the machine and owns the devices throughout a session. The desktop must work with no model loaded and no guest running. A user can launch an installed app, edit a file and recover work after a failed update. A user can also start a game that requires SteamVR and return to that same desktop.

The [roadmap](https://github.com/samoylenkodmitry/cranos/issues/1) tracks delivery. This document specifies design targets. Each milestone below defines an observable result.

## Ownership

| Owner | Contract | Failure boundary |
| --- | --- | --- |
| Kernel | Address spaces, CPU time, interrupt delivery, mappings and access checks | A faulting program loses its mappings. The desktop and other apps keep running. |
| System services | Typed requests over versioned messages. Each instance receives explicit rights to specific resources. | The supervisor revokes handles at exit. A restarted service rejects stale handles. |
| Application runtime | Package identity and immutable revisions, running instances, durable storage and recovery | A failed upgrade preserves the last working code and compatible data. |
| Application | Domain logic, data schema and migration, views and background actions | A closed view releases its surface. The app can continue without a view. |
| Cranpose | Composition and input inside the app. The platform supplies surfaces and service providers. | A stalled producer cannot block the compositor. |
| Local model | Discover actions and request them through the same interface as other clients | The system records the outcome independently of chat. Unloading a model leaves the work intact. |
| Compatibility service | Start a guest on demand. Grant only the devices and files needed for that session. | Cancellation releases memory and returns device ownership to CranOS. |

Kernel-linked code is a bootstrap technique. A native program must eventually run as a separately installed process. Rust objects, callbacks and raw pointers stay inside their owning process. The portable interface uses bounded messages with explicit versions. A request names an instance, an operation and any required resource handles. The receiver validates lengths and rights. Identity comes from the caller's execution context. A display label conveys no authority.

## Desktop readiness

The [boot trace](boot-timing.md) separates the first desktop paint from the first regular input dispatch. A desktop readiness test opens and closes the launcher. A native launch has its own measurement through the first composited application frame.

## Ordered work and evidence

### 1. Independent applications

The monitor and native apps share lifecycle controls. The guest window still has a separate runtime. The [first milestone](https://github.com/samoylenkodmitry/cranos/issues/7) covers installation and persistent revisions.

1. Store bounded application bytes with an explicit schema. Keep revision selection independent of data. Read existing saved timers without rewriting them at boot. Reject unknown formats without reusing the slot. Preserve the prior pair on a failed write.
2. Install a text editor and a timer on the same image. Each owns its data. A change to the text handler requires no kernel change. A failed update and a reboot must preserve edited Unicode text. Reopen both without the model or builder. The editor is an acceptance test.
3. Unify identities and lifecycle across the monitor and interactive programs. Route launcher actions and chat to the same instance. Detach a view without losing background work. Stop the instance and verify that no service can still use its grants. Require an explicit [schema conversion](rust-apps.md#changing-a-field-schema) for an incompatible update. Test rollback with a full volume.

The EFI partition is transitional storage for small records. The [private file service](private-files.md) exercises a separate volume on disposable media. A separate data volume must support private namespaces and quotas before storing personal files. The recovery suite must cover full media, torn writes, upgrade and rollback. A checksum detects damage. It provides no publisher identity.

### 2. Native applications and services

Run a separately compiled Cranpose app in user mode with the same application source as its desktop build. Start with input and a bounded surface queue. Give each surface an instance ID and generation. Test two windows with the same title. Reject input after close and reclaim every buffer after a fault.

The [desktop scheduler](scheduling.md) preempts a slow application. A view can request a timed frame. The compositor counts completed framebuffer updates independently of submitted images. The [private file service](private-files.md#device-ownership-and-cancellation) polls the controller between desktop turns. The [loader](processes.md#launch-and-cancellation) reads executable images and policy files between desktop updates. A concurrent save invalidates the pending snapshot.

Move one resource at a time behind a revocable service interface. Start with read-only telemetry. Add private files with explicit user grants for shared files. Test revocation during an in-flight request. The [audio boot test](audio.md) records a short clip from the Cranpose music player. Exercise continuous playback and measure underruns during storage activity. Keep private app source out of the public tree. The [isolation backlog](https://github.com/samoylenkodmitry/cranos/issues/2) covers driver mediation and process separation.

The [offline build volume](build-volume.md) holds a versioned sysroot outside the application workspace. A headless process receives read-only snapshots of selected inputs. The kernel verifies the bytes before execution. The volume grants no access to the underlying namespace.

### 3. Installed Linux applications

The [Linux launcher](linux-window.md) selects a read-only image and an entry point. Each guest uses the same X11 bridge for its clients. The desktop receives a surface with an instance identity. The kernel has no application-specific paths. The installed image contains the application and its userspace dependencies. CranOS supplies the guest kernel and owns the devices.

The first hardware test opened an offline archive in Chrome. Installed applications have separate lifetimes from compiler jobs. A running client renews its execution allowance when it yields after presenting a frame. The scheduler polls one runnable guest per desktop pass. The physical allocator gives each guest an independent reservation above the model and KV cache. Four slots accommodate two application sessions and a workspace job. One slot remains available for a future GPU service. Each slot has a private VMCB and nested page tables. The host flushes translations before a suspended guest resumes. Each session has its own input channel and pending frame. The foreground session receives desktop input. A trusted group can share one guest and its temporary home. A boot catalog grant enables public HTTP and HTTPS through the CranOS network stack. Closing the session releases the network mappings. The [home volume](linux-homes.md) uses a separate virtual block device. The catalog selects a provisioned volume ID independently of the read-only system image. The launcher can omit the grant for a temporary session. Guests in different sessions have independent homes and network grants. Members of a trusted group share the group's home. The host does not interpret the guest filesystem.

### 4. Steam and graphics

The [Wine guest](windows.md) uses the existing Linux launcher. The boot catalog sets a memory limit for each application. The network grant can include a short range of public ports. The guest image supplies Wine and the Windows client. The Windows prefix follows the installation's [home grant](linux-homes.md). Temporary launches discard the overlay. The Steam client still needs a successful sign-in and a library check after restart.

Prove graphics ownership on a machine with one GPU. Chrome must report accelerated compositing and rasterization. Verify the renderer with actual GPU work in the guest. Count host desktop copies separately. Reserve desktop memory and bound inference submissions. Exercise model eviction and cancellation while the display stays responsive. Verify recovery after a lost GPU context. A reset round trip alone cannot demonstrate usable guest graphics.

The [XRGB path](linux-window.md#graphics-checks) converts pixels after a client has rendered a frame. The host owns the copy engine and both buffers. A separate [render device](linux-render.md) lets Linux submit a restricted set of commands through its stock virtio GPU driver. The driver in CranOS for a QEMU display handles the opposite direction. The host keeps the physical PCI device.

The first Linux client uses the DRM interface for an offscreen texture clear. For full Vulkan and OpenGL acceleration across multiple isolated guests on one GPU, CranOS boots an on-demand Linux GPU-service micro-VM owning the physical GPU behind AMD-Vi and exposes pure [Mesa Venus](https://docs.mesa3d.org/drivers/venus.html) (`capset 4`) per app guest with two-phase NPT blob revocation and `cranos_pfnmap.ko` PFN translation. When the last Venus app guest exits, CranOS drains DMA, runs PCIe FLR, and restores bare-metal GPU ownership with zero Linux running at rest.

Chrome on native Wayland reported hardware compositing, rasterization, WebGL and WebGPU on the physical RTX 2070. The opt-in Core WebGPU test verified 65,536 results. The scroll test counted 14 command buffers during input and zero at idle. The renderer sandbox checks passed in Linux KVM. Chrome's GPU process reported `Sandboxed: false` on physical CranOS in #94. GPU process isolation remains open.

The desktop still copies pixels on the host CPU. The optional #92 path skips a guest CPU copy for eligible frames. The [GPU service display worker](venus-guest.md#gpu-service-frame-transfer) can copy a fenced image into its own allocation on the render node. The renderer checks the client generation and creation sequence of each bound blob before the copy. The [guest page flip test](venus-guest.md#guest-page-flips-and-display-handback) verifies retirement and console restoration on a virtual display. The [optional compositor output](venus-guest.md#live-compositor-output) mirrors eligible surfaces through dedicated GPU images. The [GPU service display owner](venus-guest.md#gpu-service-display-owner) can bind one renderer generation to an active KMS console. The firmware console still needs a verified physical handback path. Cancellation must retire the affected buffers without stopping another client's display. Physical presentation must preserve the firmware console during recovery.

The optional service image check asks the driver to validate the current return framebuffer without a mode change. The owner withholds the recovery receipt if the output or mode changes. CranOS must verify firmware recovery separately after the GPU resets.

Separate the persistent game library from disposable guest memory. Run a Vulkan test in a guest under CranOS. Render into a buffer with explicit ownership and completion signals. Pass it to a hardware encoder without copying full frames through CPU memory. Measure submission delays and reclaim all allocations on guest failure. Keep the host in control of display recovery. Require working DMA isolation before any direct device assignment.

### 5. Quest and SteamVR

Keep the existing CranVR headset client and protocol. Separate the host's platform-specific frame source and encoder from tracking and transport. Use a real headset to measure a native test scene before introducing a game. Test network streaming first. Test USB networking with the same protocol next. Treat a launch from another host OS as a comparison measurement only.

The final test starts in the CranOS launcher. SteamVR runs in an isolated compatibility session under CranOS. Play Beat Saber with stereo video, sound, head tracking, controller input and haptics. Test both Wi-Fi and USB. Record headset refresh rate, missed frames, pose-to-display percentiles and audio dropouts. Disconnect and reconnect. Quit the game and verify desktop recovery, unchanged documents and released guest memory. Repeat with the model initially loaded. A missing headset leaves the hardware result pending.

### 6. A recoverable work session

The [kernel update protocol](kernel-updates.md) keeps the embedded Recovery kernel available during every trial. A successful promotion saves a verified Stable copy before the next candidate replaces B.

Boot a known-good slot. Edit and save a real document while playing audio. Disconnect storage, restore the connection and recover without corrupting the last saved file. Test sleep and resume, a failed system update and a restart without network access. Verify the backup on a separate volume. Keep a working recovery path until this passes. Record dropped audio, time to resume and any lost work.

## Change review

Each platform change names a second consumer and a failure that the test can detect. The pull request records the last verified boundary. Tests distinguish a host simulation from an EFI boot and a physical device run. An untested milestone stays open. Existing app formats retain a reader or a tested migration path.

## Application routing

The desktop and the `application` tool address installed processes through the same catalog as native controls and monitors. The menu shows pinned entries and their kind. The `list` action includes unpinned entries. A monitor and a compiled program can have the same display name. The handle selects one registration on this boot.

| Action | Required fields | Result |
| --- | --- | --- |
| `list` | None | Current registration handles with run and surface IDs. Zero indicates an inactive run or a detached view. |
| `metrics` | `handle`, `run` | Read [scheduling counters](scheduling.md) and current frame availability for an independent process. |
| `start` | `handle` | Start a background run or reuse the existing one. |
| `open` | `handle` | Start if needed and attach a window. A repeated open reuses that window. |
| `close` | `handle`, `run`, `surface` | Detach only the identified view. Background work continues. |
| `invoke` | `handle`, `run`, `surface`, `control` and optional `input` | Invoke one of the listed controls. Use the returned surface ID for the next event. |
| `stop` | `handle`, `run` | End one activation and retire its grants. A native app retains the last committed value. A monitor releases its samples. |

Clients refresh the catalog after boot. A callback for a closed window cannot close a new window. A stop request from an earlier run cannot end its replacement. The service verifies those IDs under the same lock as the operation. The numbers carry no permissions. The telemetry adapter binds the selected source to a run. The current implementation enforces this rule inside the host. Separate process credentials remain part of milestone 2.

The catalog exposes each native control label in `controls`. A monitor exposes an empty list. Invoking a control on a detached surface fails. The service also rejects an old ID after a successful edit replaces a window. The existing `rust_app` tool still supports programmatic input by name without a window.

The telemetry service reserves one sample per due monitor under the registry lock. The provider reads outside the lock. Delivery checks the original run and its outstanding request. A closed view can still receive a reading. A new deadline leaves a gap for a missing reply. A stop revokes outstanding reads even if the replacement selects the same sensor.

The bootstrap runner grants one invocation exclusive access to its pages. A fault discards the reply. The runner clears the whole region before releasing ownership. Each EFI boot checks the fault path and a successful reply. The [standalone shell](processes.md) uses a private address space per process. The [scheduler](scheduling.md) returns control to the desktop between turns. The older handler format still uses the bootstrap runner.

The [lifecycle test](../scripts/test_lifecycle.py) needs a dedicated desktop with a pinned native program named Notes. It temporarily creates a monitor of the same name. It opens each row through the menu and checks the effects of stale commands. It removes the test monitor and leaves the native app stopped.
