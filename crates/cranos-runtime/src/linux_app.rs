#![forbid(unsafe_code)]
//! A boot-owned list of Linux launch targets. Names carry no authority.
//! Each entry selects a read-only image and one entry point inside that image.
use crate::clipboard::ClipboardPolicy;
use crate::guest_memory::MAX_GUEST_RAM_MIB;
use crate::guest_net::{Ports, VrPeerGrant};
use crate::guest_request::Link;
use crate::openai_sse::push_u64_dec;
use crate::render::Backend;
use crate::vfs_bridge::{
    ContainerMount, MAX_CONTAINER_MOUNTS, MountMode, parse_host_path, valid_mount_alias,
};
use alloc::{string::String, vec::Vec};

pub const MAX_BYTES: usize = 8192;
pub const MAX_ENTRIES: usize = 32;
pub const MAX_LABEL_CHARS: usize = 36;

const DEVPTS_SETUP: &str = "if [ ! -x /mnt/cranos_root ]; then\nmkdir -p /dev/pts\nif ! grep -q ' /dev/pts ' /proc/mounts 2>/dev/null; then mount -n -t devpts -o newinstance,ptmxmode=0666,mode=0620 devpts /dev/pts 2>/dev/null || mount -n -t devpts devpts /dev/pts 2>/dev/null || true; fi\n[ -c /dev/pts/ptmx ] && ln -sfn /dev/pts/ptmx /dev/ptmx 2>/dev/null || true\nchmod 666 /dev/ptmx /dev/pts/ptmx 2>/dev/null || true\nfi\n";

/// OpenVR runtime layer selected inside a VR guest (`CRANVR_OPENVR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpenVrRuntime {
    /// Direct OpenXR via OpenComposite + BasaltVR DXVK stereo slots (no SteamVR).
    OpenComposite,
    /// Valve SteamVR compositor (`vrserver.exe` + `driver_cranvr.dll`).
    SteamVr,
}

/// Structured Wine executable launch metadata carried separately from any document handoff.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WineLaunchSpec {
    pub exe: String,
    pub workdir: Option<String>,
    pub args: Vec<String>,
}

impl WineLaunchSpec {
    pub fn validate(&self) -> Result<(), &'static str> {
        let valid_field = |s: &str| {
            !s.is_empty()
                && s.len() <= 512
                && !s.bytes().any(|b| b == 0 || b == b'\n' || b == b'\r')
        };
        if !valid_field(&self.exe) {
            return Err("invalid Wine executable path");
        }
        if let Some(ref wd) = self.workdir
            && !valid_field(wd)
        {
            return Err("invalid Wine working directory");
        }
        for arg in &self.args {
            if !valid_field(arg) {
                return Err("invalid Wine argument");
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    image: String,
    program: String,
    pub label: String,
    pub web: bool,
    pub audio: bool,
    pub vfs_ro: bool,
    pub allow_grants: bool,
    pub clipboard_policy: ClipboardPolicy,
    pub mounts: Vec<ContainerMount>,
    pub share_group: Option<String>,
    pub home: Option<crate::block_volume::Id>,
    pub home_dir: Option<String>,
    pub render: Option<Backend>,
    pub nvenc: bool,
    pub vrbus: bool,
    pub openvr: Option<OpenVrRuntime>,
    pub extra: Option<Ports>,
    pub vr_grant: Option<VrPeerGrant>,
    pub memory_mib: usize,
    pub vcpus: usize,
    /// The switch "Keep programs after a close" of its container. See [`crate::kept_memory`].
    pub keep_memory: bool,
    pub wine_launch: Option<WineLaunchSpec>,
}

// Structured single-pass arguments for constructing a validated `Entry`.
pub(crate) struct EntryParts<'a> {
    pub image: &'a str,
    pub program: &'a str,
    pub label: &'a str,
    pub web: bool,
    pub audio: bool,
    pub vfs_ro: bool,
    pub allow_grants: bool,
    pub clipboard_policy: ClipboardPolicy,
    pub mounts: Vec<ContainerMount>,
    pub share_group: Option<String>,
    pub home: Option<crate::block_volume::Id>,
    pub home_dir: Option<String>,
    pub render: Option<Backend>,
    pub nvenc: bool,
    pub vrbus: bool,
    pub openvr: Option<OpenVrRuntime>,
    pub extra: Option<Ports>,
    pub vr_grant: Option<VrPeerGrant>,
    pub memory_mib: usize,
    pub vcpus: usize,
    pub keep_memory: bool,
}

/// Zero-allocation borrowed mount specification parsed from a `LINUX.CFG` `+mount=` option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BorrowedMount<'a> {
    /// Mount alias inside `/host/<alias>`.
    pub alias: &'a str,
    /// Host VFS path backing the mount.
    pub host_path: &'a str,
    /// Container filesystem access mode.
    pub mode: MountMode,
}

impl BorrowedMount<'_> {
    fn validate(self, check_host_path: bool) -> Result<(), &'static str> {
        if !valid_mount_alias(self.alias) {
            return Err("invalid container mount alias");
        }
        if self.host_path.is_empty()
            || self.host_path.len() > 256
            || self
                .host_path
                .bytes()
                .any(|b| b.is_ascii_control() || b == b' ' || b == b'+' || b == b':' || b == b'=')
        {
            return Err("invalid container mount host path");
        }
        if check_host_path {
            let target =
                parse_host_path(self.host_path).map_err(|_| "invalid container mount host path")?;
            if matches!(target, crate::vfs_bridge::HostVfsTarget::VirtualRoot) {
                return Err("container mount must select a specific host volume or directory");
            }
        }
        Ok(())
    }
}

/// Zero-allocation borrowed `LINUX.CFG` entry emitted by [`scan_catalog`] and [`parse_entry_line`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BorrowedEntry<'a> {
    /// Container image stem name.
    pub image: &'a str,
    /// Entry-point program name within the image.
    pub program: &'a str,
    /// Trimmed display label.
    pub label: &'a str,
    /// Whether network access (`+web`) is granted.
    pub web: bool,
    /// Whether audio forwarding (`+audio`) is granted.
    pub audio: bool,
    /// Whether shared read-only VFS (`+vfs=ro`) is enabled.
    pub vfs_ro: bool,
    /// Whether on-demand file grants (`+grants=off/on`) are permitted.
    pub allow_grants: bool,
    /// Host-to-container clipboard policy.
    pub clipboard_policy: ClipboardPolicy,
    /// Fixed-capacity array of parsed mounts (active entries occupy `..mount_count`).
    pub mounts: [Option<BorrowedMount<'a>>; MAX_CONTAINER_MOUNTS],
    /// Number of initialized mounts stored in `mounts`.
    pub mount_count: usize,
    /// Optional container share group name (`+share=...`).
    pub share_group: Option<&'a str>,
    /// Legacy persistent block volume ID (`+home=<hex>`).
    pub home: Option<crate::block_volume::Id>,
    /// Native host directory home (`+home=dir:<path>`).
    pub home_dir: Option<&'a str>,
    /// Configured GPU rendering backend.
    pub render: Option<Backend>,
    /// Whether NVENC hardware video encoding is enabled.
    pub nvenc: bool,
    /// Whether low-latency VR bus transport is enabled.
    pub vrbus: bool,
    /// Selected OpenVR guest runtime, if configured.
    pub openvr: Option<OpenVrRuntime>,
    /// Optional public port range (`+ports=...`).
    pub extra: Option<Ports>,
    /// Optional legacy VR peer firewall grant (`+vr=...`).
    pub vr_grant: Option<VrPeerGrant>,
    /// Guest RAM ceiling in MiB (`0` = automatic).
    pub memory_mib: usize,
    /// Guest vCPU count (`0` = automatic).
    pub vcpus: usize,
    /// Container persistence toggle for keeping programs after close.
    pub keep_memory: bool,
}

impl<'a> BorrowedEntry<'a> {
    /// Iterates the validated mounts configured on this borrowed entry.
    pub fn mounts(&self) -> impl Iterator<Item = BorrowedMount<'a>> {
        self.mounts[..self.mount_count].iter().flatten().copied()
    }

    /// Returns `true` when this container specifies either a directory home or a block-volume home.
    pub const fn has_persistent_home(&self) -> bool {
        self.home_dir.is_some() || self.home.is_some()
    }

    /// Copies this borrowed view into `dst`, reusing existing `String` and `Vec` capacities.
    pub fn assign_to(&self, dst: &mut Entry) {
        dst.image.clear();
        dst.image.push_str(self.image);
        dst.program.clear();
        dst.program.push_str(self.program);
        dst.label.clear();
        dst.label.push_str(self.label);
        dst.web = self.web;
        dst.audio = self.audio;
        dst.vfs_ro = self.vfs_ro;
        dst.allow_grants = self.allow_grants;
        dst.clipboard_policy = self.clipboard_policy;
        let common = dst.mounts.len().min(self.mount_count);
        for (slot, bm) in dst.mounts[..common]
            .iter_mut()
            .zip(self.mounts().take(common))
        {
            slot.alias.clear();
            slot.alias.push_str(bm.alias);
            slot.host_path.clear();
            slot.host_path.push_str(bm.host_path);
            slot.mode = bm.mode;
        }
        dst.mounts.truncate(common);
        for bm in self.mounts().skip(common) {
            dst.mounts.push(ContainerMount {
                alias: String::from(bm.alias),
                host_path: String::from(bm.host_path),
                mode: bm.mode,
            });
        }
        assign_opt_str(&mut dst.share_group, self.share_group);
        dst.home = self.home;
        assign_opt_str(&mut dst.home_dir, self.home_dir);
        dst.render = self.render;
        dst.nvenc = self.nvenc;
        dst.vrbus = self.vrbus;
        dst.openvr = self.openvr;
        dst.extra = self.extra;
        dst.vr_grant = self.vr_grant;
        dst.memory_mib = self.memory_mib;
        dst.vcpus = self.vcpus;
        dst.keep_memory = self.keep_memory;
        dst.wine_launch = None;
    }

    /// Converts this borrowed view into an owned [`Entry`].
    pub fn to_owned_entry(&self) -> Entry {
        let mut mounts = Vec::with_capacity(self.mount_count);
        for m in self.mounts() {
            mounts.push(ContainerMount {
                alias: String::from(m.alias),
                host_path: String::from(m.host_path),
                mode: m.mode,
            });
        }
        Entry {
            image: String::from(self.image),
            program: String::from(self.program),
            label: String::from(self.label),
            web: self.web,
            audio: self.audio,
            vfs_ro: self.vfs_ro,
            allow_grants: self.allow_grants,
            clipboard_policy: self.clipboard_policy,
            mounts,
            share_group: self.share_group.map(String::from),
            home: self.home,
            home_dir: self.home_dir.map(String::from),
            render: self.render,
            nvenc: self.nvenc,
            vrbus: self.vrbus,
            openvr: self.openvr,
            extra: self.extra,
            vr_grant: self.vr_grant,
            memory_mib: self.memory_mib,
            vcpus: self.vcpus,
            keep_memory: self.keep_memory,
            wine_launch: None,
        }
    }

    fn eq_owned(&self, owned: &Entry) -> bool {
        owned.wine_launch.is_none()
            && self.image == owned.image
            && self.program == owned.program
            && self.label == owned.label
            && self.web == owned.web
            && self.audio == owned.audio
            && self.vfs_ro == owned.vfs_ro
            && self.allow_grants == owned.allow_grants
            && self.clipboard_policy == owned.clipboard_policy
            && self.mount_count == owned.mounts.len()
            && self
                .mounts()
                .zip(owned.mounts.iter())
                .all(|(b, o)| b.alias == o.alias && b.host_path == o.host_path && b.mode == o.mode)
            && self.share_group == owned.share_group.as_deref()
            && self.home == owned.home
            && self.home_dir == owned.home_dir.as_deref()
            && self.render == owned.render
            && self.nvenc == owned.nvenc
            && self.vrbus == owned.vrbus
            && self.openvr == owned.openvr
            && self.extra == owned.extra
            && self.vr_grant == owned.vr_grant
            && self.memory_mib == owned.memory_mib
            && self.vcpus == owned.vcpus
            && self.keep_memory == owned.keep_memory
    }
}

/// Appends the desktop image path (`vol0:/cranos/<image>.img`) into `out` after clearing it.
pub fn image_disk_into(image: &str, out: &mut String) {
    out.clear();
    let need = 17 + image.len();
    if out.capacity() < need {
        out.reserve(need - out.capacity());
    }
    out.push_str("vol0:/cranos/");
    out.push_str(image);
    out.push_str(".img");
}

/// The name of an image for the desktop. An image of the App Installer has this name too, but its
/// file is in `cranos/images` on a volume. `GuestDiskFile` in the kernel finds both.
pub fn image_disk(image: &str) -> String {
    let mut out = String::with_capacity(17 + image.len());
    image_disk_into(image, &mut out);
    out
}

impl Entry {
    /// Constructs a validated `LINUX.CFG` entry without allowing unvalidated image/program names
    /// or contradictory capability combinations.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        image: String,
        program: String,
        label: String,
        web: bool,
        audio: bool,
        vfs_ro: bool,
        home: Option<crate::block_volume::Id>,
        render: Option<Backend>,
        nvenc: bool,
        vrbus: bool,
        openvr: Option<OpenVrRuntime>,
        extra: Option<Ports>,
        vr_grant: Option<VrPeerGrant>,
        memory_mib: usize,
        vcpus: usize,
    ) -> Result<Self, &'static str> {
        let entry = Self {
            keep_memory: true,
            image,
            program,
            label: label.trim().into(),
            web,
            audio,
            vfs_ro,
            allow_grants: true,
            clipboard_policy: ClipboardPolicy::Manual,
            mounts: Vec::new(),
            share_group: None,
            home,
            home_dir: None,
            render,
            nvenc,
            vrbus,
            openvr,
            extra,
            vr_grant,
            memory_mib,
            vcpus,
            wine_launch: None,
        };
        validate_entry(&entry)?;
        Ok(entry)
    }

    pub(crate) fn from_parts(parts: EntryParts<'_>) -> Result<Self, &'static str> {
        let entry = Self {
            image: String::from(parts.image),
            program: String::from(parts.program),
            label: String::from(parts.label.trim()),
            web: parts.web,
            audio: parts.audio,
            vfs_ro: parts.vfs_ro,
            allow_grants: parts.allow_grants,
            clipboard_policy: parts.clipboard_policy,
            mounts: parts.mounts,
            share_group: parts.share_group,
            home: parts.home,
            home_dir: parts.home_dir,
            render: parts.render,
            nvenc: parts.nvenc,
            vrbus: parts.vrbus,
            openvr: parts.openvr,
            extra: parts.extra,
            vr_grant: parts.vr_grant,
            memory_mib: parts.memory_mib,
            vcpus: parts.vcpus,
            keep_memory: parts.keep_memory,
            wine_launch: None,
        };
        validate_entry(&entry)?;
        Ok(entry)
    }

    /// Attaches an explicit validated Wine executable + workdir + args launch specification,
    /// kept completely separate from any document (`CRANOS_OPEN_FILE`).
    pub fn with_wine_launch(mut self, spec: WineLaunchSpec) -> Result<Self, &'static str> {
        spec.validate()?;
        self.wine_launch = Some(spec);
        Ok(self)
    }

    /// Sets the host-to-container clipboard transfer policy (`Manual` vs `Auto`).
    pub fn with_clipboard_policy(mut self, policy: ClipboardPolicy) -> Self {
        self.clipboard_policy = policy;
        self
    }

    /// Sets the switch "Keep programs after a close".
    pub fn with_keep_memory(mut self, keeps: bool) -> Self {
        self.keep_memory = keeps;
        self
    }

    // Returns true for two programs of one shared container.
    fn shares_container(&self, other: &Self) -> bool {
        self.share_group.is_some()
            && (&self.image, &self.share_group) == (&other.image, &other.share_group)
    }

    /// Applies and validates per-container mount, on-demand grant, and sharing policy.
    pub fn with_policy(
        mut self,
        allow_grants: bool,
        mounts: Vec<ContainerMount>,
        share_group: Option<String>,
    ) -> Result<Self, &'static str> {
        self.allow_grants = allow_grants;
        self.mounts = mounts;
        self.share_group = share_group;
        validate_entry(&self)?;
        Ok(self)
    }

    /// Attaches or clears a native host directory home (`+home=dir:<host_path>`), clearing any
    /// legacy `CRANVOL1` disk home when `home_dir` is `Some`.
    pub fn with_home_dir(mut self, home_dir: Option<String>) -> Result<Self, &'static str> {
        if home_dir.is_some() {
            self.home = None;
        }
        self.home_dir = home_dir;
        validate_entry(&self)?;
        Ok(self)
    }

    /// Returns `true` when this container has either a native host directory home or a legacy
    /// `CRANVOL1` home volume.
    pub fn has_persistent_home(&self) -> bool {
        self.home_dir.is_some() || self.home.is_some()
    }

    /// The program writes to a folder outside of its image, so its start waits for the storage service.
    pub fn writes_to_folders(&self) -> bool {
        self.home_dir.is_some()
            || self
                .mounts
                .iter()
                .any(|m| m.mode == crate::vfs_bridge::MountMode::ReadWrite)
    }

    /// Populates `out` with the shared group host entry reusing all string and mount capacities
    /// with zero heap allocations on steady-state reuse; returns `false` when `self.share_group` is `None`.
    pub fn group_host_into(&self, out: &mut Self) -> bool {
        let Some(group) = self.share_group.as_deref() else {
            return false;
        };
        out.image.clear();
        out.image.push_str(&self.image);
        out.program.clear();
        out.program.push_str("zygote");
        out.label.clear();
        out.label.push_str("Shared: ");
        out.label.push_str(group);
        out.web = self.web;
        out.audio = self.audio;
        out.vfs_ro = self.vfs_ro;
        out.allow_grants = self.allow_grants;
        out.clipboard_policy = self.clipboard_policy;
        let common = out.mounts.len().min(self.mounts.len());
        for (dst, src) in out.mounts[..common].iter_mut().zip(&self.mounts[..common]) {
            dst.alias.clear();
            dst.alias.push_str(&src.alias);
            dst.host_path.clear();
            dst.host_path.push_str(&src.host_path);
            dst.mode = src.mode;
        }
        out.mounts.truncate(common);
        for src in &self.mounts[common..] {
            out.mounts.push(src.clone());
        }
        assign_opt_str(&mut out.share_group, Some(group));
        out.home = self.home;
        assign_opt_str(&mut out.home_dir, self.home_dir.as_deref());
        out.render = self.render;
        out.nvenc = self.nvenc;
        out.vrbus = self.vrbus;
        out.openvr = self.openvr;
        out.extra = self.extra;
        out.vr_grant = self.vr_grant;
        out.memory_mib = self.memory_mib;
        out.vcpus = self.vcpus;
        out.keep_memory = self.keep_memory;
        out.wine_launch = None;
        true
    }

    /// Returns the entry of the guest that runs all applications of this share group.
    pub fn group_host(&self) -> Option<Self> {
        let group = self.share_group.as_deref()?;
        let mut label = String::with_capacity(8 + group.len());
        label.push_str("Shared: ");
        label.push_str(group);
        Some(Self {
            image: self.image.clone(),
            program: String::from("zygote"),
            label,
            web: self.web,
            audio: self.audio,
            vfs_ro: self.vfs_ro,
            allow_grants: self.allow_grants,
            clipboard_policy: self.clipboard_policy,
            mounts: self.mounts.clone(),
            share_group: self.share_group.clone(),
            home: self.home,
            home_dir: self.home_dir.clone(),
            render: self.render,
            nvenc: self.nvenc,
            vrbus: self.vrbus,
            openvr: self.openvr,
            extra: self.extra,
            vr_grant: self.vr_grant,
            memory_mib: self.memory_mib,
            vcpus: self.vcpus,
            keep_memory: self.keep_memory,
            wine_launch: None,
        })
    }

    pub fn image(&self) -> &str {
        &self.image
    }

    pub fn program(&self) -> &str {
        &self.program
    }

    /// Writes `self.disk()` into `out` after clearing it without allocations when capacity fits.
    pub fn disk_into(&self, out: &mut String) {
        image_disk_into(&self.image, out);
    }

    pub fn disk(&self) -> String {
        image_disk(&self.image)
    }

    pub fn script(&self) -> String {
        self.script_with_open_file(None)
    }

    /// `open_rel_path` is the first file of the program. It can also be a link.
    pub fn script_with_open_file(&self, open_rel_path: Option<&str>) -> String {
        let mut out = String::with_capacity(512);
        self.write_script_with_open_file_into(open_rel_path, &mut out);
        out
    }

    /// Writes the launch shell script for this entry directly into `out`, avoiding temporary
    /// intermediate string and mount list allocations.
    pub fn write_script_with_open_file_into(&self, open_rel_path: Option<&str>, out: &mut String) {
        out.push_str("#!/usr/bin/bash\nexport CRANOS_XRGB=1\n");
        out.push_str(DEVPTS_SETUP);
        if self.web {
            out.push_str("export CRANOS_WEB=1\n");
        }
        if self.audio {
            out.push_str(
                "(test -f /mnt/etc/cran-audio-v1 || test -f /mnt/etc/cran-vr-audio) || exit 78\nexport CRANOS_AUDIO=1\n",
            );
        }
        if self.vfs_ro {
            out.push_str("test -f /mnt/etc/cran-vfs-ro-v1 || exit 79\nexport CRANOS_VFS_RO=1\n");
        }
        if !self.allow_grants {
            out.push_str("export CRANOS_GRANTS=0\n");
        }
        if !self.mounts.is_empty() {
            out.push_str("export CRANOS_MOUNTS=");
            for (idx, m) in self.mounts.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&m.alias);
                out.push(':');
                out.push_str(m.mode.as_str());
            }
            out.push('\n');
        }
        if let Some(group) = self.share_group.as_deref()
            && valid_share_group(group)
        {
            out.push_str("export CRANOS_SHARE_GROUP=");
            out.push_str(group);
            out.push('\n');
        }
        if self.home_dir.is_some() {
            out.push_str("export CRANOS_DIR_HOME=1\n");
        } else if self.home.is_some() {
            out.push_str("test -f /mnt/etc/cran-home-v1 || exit 70\nexport CRANOS_HOME=1\n");
        }
        match self.render {
            Some(Backend::Venus) => out.push_str(
                "export CRANOS_VENUS=1\nexport CRANOS_WAYLAND=1\nexport CRANOS_WL_DIRECT=1\nbash /render.sh || exit 1\n",
            ),
            Some(Backend::DirectGpu) => {
                out.push_str("export CRANOS_DIRECT_GPU=1\nexport CRANOS_WAYLAND=1\n");
            }
            Some(_) => out.push_str("bash /render.sh || exit 1\n"),
            None => {}
        }
        if self.nvenc {
            out.push_str("export CRANOS_NVENC=1\n");
        }
        if self.vrbus {
            out.push_str("export CRANOS_VR_BUS=1\n");
        }
        if let Some(vr) = self.vr_grant {
            out.push_str("export CRANOS_VR_PORT=");
            push_u64_dec(out, u64::from(vr.tcp_port));
            out.push('\n');
            if let Some(udp) = vr.udp_ports {
                out.push_str("export CRANOS_VR_UDP_PORTS=");
                push_u64_dec(out, u64::from(udp.first()));
                out.push('-');
                push_u64_dec(out, u64::from(udp.last()));
                out.push('\n');
            }
        }
        match self.openvr {
            Some(OpenVrRuntime::OpenComposite) => {
                out.push_str("export CRANVR_OPENVR=opencomposite\n")
            }
            Some(OpenVrRuntime::SteamVr) => out.push_str("export CRANVR_OPENVR=steamvr\n"),
            None => {}
        }
        if let Some(spec) = self.wine_launch.as_ref()
            && spec.validate().is_ok()
        {
            out.push_str("export CRANOS_WINE_EXE=");
            write_shell_single_quote_into(&spec.exe, out);
            out.push('\n');
            if let Some(ref wd) = spec.workdir {
                out.push_str("export CRANOS_WINE_WORKDIR=");
                write_shell_single_quote_into(wd, out);
                out.push('\n');
            }
            if !spec.args.is_empty() {
                out.push_str("export CRANOS_WINE_ARGS='");
                for (idx, arg) in spec.args.iter().enumerate() {
                    if idx > 0 {
                        out.push(' ');
                    }
                    write_shell_single_quoted_body(arg, out);
                }
                out.push_str("'\n");
            }
        }
        match open_rel_path {
            Some(path) if is_safe_grant_open_path(path) => {
                out.push_str("export CRANOS_OPEN_FILE='");
                out.push_str(path);
                out.push_str("'\n");
            }
            Some(rel) if is_safe_open_rel(rel) => {
                out.push_str("export CRANOS_OPEN_FILE=/work/");
                out.push_str(rel);
                out.push('\n');
            }
            Some(text) if Link::parse(text).is_ok_and(|link| link.address == text) => {
                out.push_str("export CRANOS_OPEN_URL='");
                out.push_str(text);
                out.push_str("'\n");
            }
            _ => {}
        }
        // launch.sh starts cranos_root before all other work. This shell can do the same. An image with its own
        // older tools can lack this program.
        out.push_str("[ -x /mnt/cranos_root ] && exec /mnt/cranos_root ");
        out.push_str(&self.program);
        out.push_str(" /mnt/launch.sh\nexec bash /mnt/launch.sh ");
        out.push_str(&self.program);
        out.push('\n');
    }
}

fn write_shell_single_quoted_body(s: &str, out: &mut String) {
    if !s.as_bytes().contains(&b'\'') {
        out.push_str(s);
        return;
    }
    for (idx, seg) in s.split('\'').enumerate() {
        if idx > 0 {
            out.push_str("'\"'\"'");
        }
        out.push_str(seg);
    }
}

fn write_shell_single_quote_into(s: &str, out: &mut String) {
    out.push('\'');
    write_shell_single_quoted_body(s, out);
    out.push('\'');
}

pub fn is_safe_grant_open_path(path: &str) -> bool {
    let Some(rest) = path.strip_prefix("/grants/") else {
        return false;
    };
    let Some((id_str, name)) = rest.split_once('/') else {
        return false;
    };
    !id_str.is_empty()
        && id_str.len() <= 20
        && id_str.bytes().all(|b| b.is_ascii_digit())
        && !name.is_empty()
        && name.len() <= 200
        && !name.contains('/')
        && !name.contains("..")
        && !name
            .bytes()
            .any(|b| b.is_ascii_control() || b == b'\'' || b == b'\\')
}

pub fn valid_share_group(group: &str) -> bool {
    !group.is_empty()
        && group.len() <= 24
        && (group.as_bytes()[0].is_ascii_lowercase() || group.as_bytes()[0].is_ascii_digit())
        && group
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'-'))
}

fn is_safe_open_rel(rel: &str) -> bool {
    let Some(name) = rel.strip_prefix("open/") else {
        return false;
    };
    !name.is_empty()
        && name.len() <= crate::intent::MAX_OPEN_FILENAME_LEN
        && !name.starts_with('.')
        && !name.contains('/')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// Returns `true` when launching `candidate` as a saved session conflicts with an already-running
/// saved session at `running` (either the same catalog index or a sibling render mode sharing the
/// same home volume).
pub fn saved_home_conflict(entries: &[Entry], running: usize, candidate: usize) -> bool {
    running == candidate
        || entries
            .get(running)
            .zip(entries.get(candidate))
            .is_some_and(|(a, b)| {
                (a.home.is_some() && a.home == b.home)
                    || (a.home_dir.is_some() && a.home_dir == b.home_dir)
            })
}

// The row after this line uses the saved home of its share group. A version of CranOS without shared
// homes skips the line. It refuses a file with one home in two rows.
const GROUP_HOME_LINE: &str = "#group-home";

// The container of the row after this line keeps no programs. An option in the row itself would make an
// older CranOS refuse the whole file.
const NO_MEMORY_LINE: &str = "#keep-memory=off";

// Returns the saved home of the share group of `entry`.
fn group_home<'a>(rows: &'a [Entry], entry: &Entry) -> Option<&'a String> {
    rows.iter()
        .filter(|row| entry.shares_container(row))
        .find_map(|row| row.home_dir.as_ref())
}

/// Adds a row. All programs of a container keep their memory, or none does.
pub fn add_entry(entries: &mut Vec<Entry>, entry: Entry) {
    let keeps = entry.keep_memory
        && entries
            .iter()
            .all(|row| row.keep_memory || !entry.shares_container(row));
    let index = entries.len();
    entries.push(entry);
    set_keep_memory(entries, index, keeps);
}

// Changes the switch "Keep programs after a close" for the container of this row.
fn set_keep_memory(entries: &mut [Entry], index: usize, keeps: bool) {
    let (head, rest) = entries.split_at_mut(index);
    let (pivot, tail) = rest.split_first_mut().expect("valid entry index");
    pivot.keep_memory = keeps;
    if pivot.share_group.is_some() {
        for row in head.iter_mut().chain(tail.iter_mut()) {
            if pivot.shares_container(row) {
                row.keep_memory = keeps;
            }
        }
    }
}

/// Changes one row. The other rows with the saved home of its share group follow it. The switch "Keep
/// programs after a close" changes for the whole container. A row that comes into a container takes the
/// switch from there.
pub fn replace_entry(entries: &mut [Entry], index: usize, entry: Entry) {
    let old = core::mem::replace(&mut entries[index], entry);
    let new_keep_memory = entries[index].keep_memory;
    let new_home = entries[index].home;
    let same_group = old.share_group.is_some()
        && old.home_dir.is_some()
        && old.image == entries[index].image
        && old.share_group == entries[index].share_group;
    let (head, rest) = entries.split_at_mut(index);
    let (pivot, tail) = rest.split_first_mut().expect("valid entry index");
    if same_group {
        for row in head.iter_mut().chain(tail.iter_mut()) {
            if row.image == old.image
                && row.share_group == old.share_group
                && row.home_dir == old.home_dir
            {
                row.home = new_home;
                row.home_dir.clone_from(&pivot.home_dir);
            }
        }
    }
    let of_container = head
        .iter()
        .chain(tail.iter())
        .find(|row| pivot.shares_container(row))
        .map(|row| row.keep_memory);
    let is_new_choice = old.keep_memory != new_keep_memory;
    let keeps = of_container
        .filter(|_| !is_new_choice)
        .unwrap_or(new_keep_memory);
    set_keep_memory(entries, index, keeps);
}

/// Validates a native host directory container home path (`+home=dir:<host_path>`).
pub fn validate_home_dir(path: &str) -> Result<(), &'static str> {
    if path.is_empty()
        || path.len() > 160
        || path.bytes().any(|b| {
            b.is_ascii_control() || b.is_ascii_whitespace() || b == b'+' || b == b'\'' || b == b'"'
        })
    {
        return Err("invalid native home directory path");
    }
    let target = parse_host_path(path).map_err(|_| "invalid native home directory path")?;
    let Some((_, rel)) = target.service_path() else {
        return Err("native home directory requires a writable physical filesystem");
    };
    if matches!(target, crate::vfs_bridge::HostVfsTarget::Iso { .. }) {
        return Err("native home directory requires a writable physical filesystem");
    }
    if rel.trim_matches('/').is_empty() {
        return Err("native home directory must point to a subdirectory, not a partition root");
    }
    Ok(())
}

pub(crate) fn identifier(word: &str) -> bool {
    !word.is_empty()
        && word.len() <= 48
        && word.as_bytes()[0].is_ascii_alphanumeric()
        && word
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
}

pub(crate) fn valid_entry_label(label: &str) -> bool {
    if label.is_ascii() {
        return !label.is_empty()
            && label.len() <= MAX_LABEL_CHARS
            && !label.bytes().any(|b| b.is_ascii_control());
    }
    !label.is_empty()
        && label.chars().count() <= MAX_LABEL_CHARS
        && !label.chars().any(char::is_control)
}

pub(crate) struct EntryScalars<'a> {
    pub image: &'a str,
    pub program: &'a str,
    pub label: &'a str,
    pub memory_mib: usize,
    pub vcpus: usize,
    pub web: bool,
    pub render: Option<Backend>,
    pub nvenc: bool,
    pub vrbus: bool,
    pub openvr: Option<OpenVrRuntime>,
    pub extra: Option<Ports>,
    pub vr_grant: Option<VrPeerGrant>,
}

pub(crate) fn validate_entry_scalars(s: &EntryScalars<'_>) -> Result<(), &'static str> {
    if !identifier(s.image) || !identifier(s.program) || !valid_entry_label(s.label) {
        return Err("invalid Linux entry");
    }
    if s.memory_mib != 0
        && (!(256..=MAX_GUEST_RAM_MIB).contains(&s.memory_mib) || !s.memory_mib.is_multiple_of(2))
    {
        return Err("invalid guest memory size");
    }
    if s.vcpus > crate::mp_table::MAX_VM_VCPUS {
        return Err("invalid guest vCPU count");
    }
    if s.extra.is_some() && !s.web {
        return Err("additional ports require a network grant");
    }
    if s.nvenc && s.render != Some(Backend::Venus) {
        return Err("nvenc requires render=venus");
    }
    if s.vrbus && (!s.nvenc || s.render != Some(Backend::Venus)) {
        return Err("vrbus requires render=venus and nvenc");
    }
    if s.vrbus && s.vr_grant.is_some() {
        return Err("vrbus cannot be combined with legacy vr peer grant");
    }
    if s.vr_grant.is_some() && !s.nvenc && s.render != Some(Backend::DirectGpu) {
        return Err("VR peer grant requires nvenc or render=direct");
    }
    if s.openvr.is_some() && !s.vrbus && s.vr_grant.is_none() {
        return Err("openvr requires vrbus or a VR peer grant");
    }
    Ok(())
}

/// Validates a single container catalog entry against every `LINUX.CFG` invariant.
pub fn validate_entry(entry: &Entry) -> Result<(), &'static str> {
    validate_entry_scalars(&EntryScalars {
        image: &entry.image,
        program: &entry.program,
        label: &entry.label,
        memory_mib: entry.memory_mib,
        vcpus: entry.vcpus,
        web: entry.web,
        render: entry.render,
        nvenc: entry.nvenc,
        vrbus: entry.vrbus,
        openvr: entry.openvr,
        extra: entry.extra,
        vr_grant: entry.vr_grant,
    })?;
    if entry.mounts.len() > MAX_CONTAINER_MOUNTS {
        return Err("too many container mounts");
    }
    for (idx, m) in entry.mounts.iter().enumerate() {
        m.validate()?;
        if entry.mounts[..idx].iter().any(|prev| prev.alias == m.alias) {
            return Err("duplicate container mount alias");
        }
    }
    if entry.home.is_some() && entry.home_dir.is_some() {
        return Err("choose either CRANVOL1 home or native directory home");
    }
    if let Some(ref dir) = entry.home_dir {
        validate_home_dir(dir)?;
    }
    if let Some(ref group) = entry.share_group
        && !valid_share_group(group)
    {
        return Err("invalid container share group");
    }
    Ok(())
}

fn write_entry_into(entry: &Entry, omit_home_dir: bool, out: &mut String) {
    out.push_str(&entry.image);
    out.push(' ');
    out.push_str(&entry.program);
    if entry.web {
        out.push_str("+web");
    }
    if entry.audio {
        out.push_str("+audio");
    }
    if entry.vfs_ro {
        out.push_str("+vfs=ro");
    }
    if !entry.allow_grants {
        out.push_str("+grants=off");
    }
    if entry.clipboard_policy == ClipboardPolicy::Auto {
        out.push_str("+clip=auto");
    }
    for m in &entry.mounts {
        out.push_str("+mount=");
        out.push_str(&m.alias);
        out.push('=');
        out.push_str(&m.host_path);
        out.push(':');
        out.push_str(m.mode.as_str());
    }
    if let Some(ref group) = entry.share_group {
        out.push_str("+share=");
        out.push_str(group);
    }
    if let Some(ports) = entry.extra {
        out.push_str("+ports=");
        push_u64_dec(out, u64::from(ports.first()));
        out.push('-');
        push_u64_dec(out, u64::from(ports.last()));
    }
    if entry.memory_mib != 0 {
        out.push_str("+ram=");
        push_u64_dec(out, entry.memory_mib as u64);
    }
    if entry.vcpus != 0 {
        out.push_str("+vcpus=");
        push_u64_dec(out, entry.vcpus as u64);
    }
    if let Some(render) = entry.render {
        out.push_str("+render=");
        out.push_str(match render {
            Backend::Hardware => "gpu",
            Backend::Reference => "cpu",
            Backend::Venus => "venus",
            Backend::DirectGpu => "direct",
        });
    }
    if entry.nvenc {
        out.push_str("+nvenc");
    }
    if entry.vrbus {
        out.push_str("+vrbus");
    }
    if let Some(openvr) = entry.openvr {
        out.push_str("+openvr=");
        out.push_str(match openvr {
            OpenVrRuntime::OpenComposite => "opencomposite",
            OpenVrRuntime::SteamVr => "steamvr",
        });
    }
    if !omit_home_dir && let Some(ref home_dir) = entry.home_dir {
        out.push_str("+home=dir:");
        out.push_str(home_dir);
    } else if let Some(home) = entry.home {
        out.push_str("+home=");
        write_block_volume_hex(home, out);
    }
    if let Some(vr) = entry.vr_grant {
        let ip = vr.peer;
        out.push_str("+vr=");
        push_u64_dec(out, u64::from(ip[0]));
        out.push('.');
        push_u64_dec(out, u64::from(ip[1]));
        out.push('.');
        push_u64_dec(out, u64::from(ip[2]));
        out.push('.');
        push_u64_dec(out, u64::from(ip[3]));
        out.push(':');
        push_u64_dec(out, u64::from(vr.tcp_port));
        if let Some(udp) = vr.udp_ports {
            out.push(':');
            push_u64_dec(out, u64::from(udp.first()));
            out.push('-');
            push_u64_dec(out, u64::from(udp.last()));
        }
    }
    out.push(' ');
    out.push_str(entry.label.trim());
}

#[inline(never)]
fn block_volume_id_bytes(id: crate::block_volume::Id) -> [u8; 16] {
    let header = id.header(0);
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&header[8..24]);
    bytes
}

pub(crate) fn write_block_volume_hex(id: crate::block_volume::Id, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hex = [0u8; 32];
    for (idx, b) in block_volume_id_bytes(id).into_iter().enumerate() {
        hex[idx * 2] = HEX[(b >> 4) as usize];
        hex[idx * 2 + 1] = HEX[(b & 0x0f) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&hex) {
        out.push_str(s);
    }
}

/// Formats one catalog entry cleanly into `out` without intermediate spec/mount allocations.
pub fn format_entry_into(entry: &Entry, out: &mut String) {
    write_entry_into(entry, false, out);
}

/// Formats one catalog entry as a canonical `LINUX.CFG` line.
pub fn format_entry(entry: &Entry) -> String {
    let mut out = String::with_capacity(96);
    write_entry_into(entry, false, &mut out);
    out
}

/// Validates and serializes a complete `LINUX.CFG` catalog directly into `out`, verifying
/// exact round-trip parity without cloning entries or allocating temporary line buffers.
pub fn format_catalog_into(entries: &[Entry], out: &mut String) -> Result<(), &'static str> {
    out.clear();
    if entries.len() > MAX_ENTRIES {
        return Err("too many Linux entries");
    }
    out.reserve((entries.len() * 96).min(MAX_BYTES));
    for (i, entry) in entries.iter().enumerate() {
        validate_entry(entry)?;
        if !entry.keep_memory {
            out.push_str(NO_MEMORY_LINE);
            out.push('\n');
        }
        let omit_home_dir =
            entry.home_dir.is_some() && group_home(&entries[..i], entry) == entry.home_dir.as_ref();
        if omit_home_dir {
            out.push_str(GROUP_HOME_LINE);
            out.push('\n');
        }
        write_entry_into(entry, omit_home_dir, out);
        out.push('\n');
    }
    if out.len() > MAX_BYTES {
        out.clear();
        return Err("Linux catalog too large");
    }
    let mut checked = 0usize;
    let roundtrip = parse_catalog_core(out.as_bytes(), false, |parsed| {
        if checked >= entries.len() || !parsed.eq_owned(&entries[checked]) {
            return Err("Linux catalog round-trip mismatch");
        }
        checked += 1;
        Ok(())
    });
    if let Err(err) = roundtrip {
        out.clear();
        return Err(err);
    }
    if checked != entries.len() {
        out.clear();
        return Err("Linux catalog round-trip mismatch");
    }
    Ok(())
}

/// Validates and serializes a complete `LINUX.CFG` catalog with self-checked round-trip parsing.
pub fn format_catalog(entries: &[Entry]) -> Result<String, &'static str> {
    let mut out = String::with_capacity((entries.len() * 96).min(MAX_BYTES));
    format_catalog_into(entries, &mut out)?;
    Ok(out)
}

/// The parts of a package image used by its existing entries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImageUse {
    pub programs: Vec<String>,
    pub web: bool,
    pub audio: bool,
    pub venus: bool,
}

/// Zero-allocation capability summary produced by [`plan_install_summary`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageUseSummary {
    /// Number of unique programs currently using the image.
    pub program_count: usize,
    /// Whether any entry requires network access (`+web`).
    pub web: bool,
    /// Whether any entry requires audio (`+audio`).
    pub audio: bool,
    /// Whether any entry requires the Venus Vulkan GPU backend (`+render=venus`).
    pub venus: bool,
}

/// Writes the canonical container image name for `package` into `out` after clearing it, avoiding
/// heap allocations when `out` has sufficient capacity.
pub fn package_image_into(package: &str, out: &mut String) {
    out.clear();
    let plain = |b: u8| b.is_ascii_alphanumeric() || b == b'-';
    if package.bytes().all(plain) {
        let need = 4 + package.len();
        if out.capacity() < need {
            out.reserve(need - out.capacity());
        }
        out.push_str("pkg_");
        out.push_str(package);
        return;
    }
    let need = 5 + package.len();
    if out.capacity() < need {
        out.reserve(need - out.capacity());
    }
    out.push_str("pkg2_");
    let bytes = package.as_bytes();
    let mut clean_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'_' => "__",
            b'.' => "_d",
            b'+' => "_p",
            b'@' => "_a",
            _ => continue,
        };
        out.push_str(&package[clean_start..i]);
        out.push_str(esc);
        clean_start = i + 1;
    }
    out.push_str(&package[clean_start..]);
}

/// Returns the image name of an installed package. Two packages never share a name, also on a
/// volume that ignores case. A name with another character than `[a-z0-9-]` gets the `pkg2_`
/// prefix and escapes. Older installs replaced these characters by `_` below `pkg_`, so the
/// package of such an image is unknown.
pub fn package_image(package: &str) -> String {
    let mut image = String::with_capacity(6 + package.len());
    package_image_into(package, &mut image);
    image
}

/// Checks the application of a package for a catalog row. The builder guest can run foreign code, so
/// the program must be a plain name. The label loses the characters that a row cannot hold.
pub fn package_app(package: &str, program: &str, label: &str) -> Result<(String, String), String> {
    if !identifier(program) {
        return Err(String::from("the builder sent an invalid program name"));
    }
    let clean = |text: &str| -> String {
        let mut s = String::with_capacity(text.len().min(MAX_LABEL_CHARS));
        for ch in text
            .chars()
            .filter(|c| !c.is_control())
            .take(MAX_LABEL_CHARS)
        {
            s.push(ch);
        }
        let trimmed = s.trim();
        if trimmed.len() == s.len() {
            s
        } else {
            String::from(trimmed)
        }
    };
    let mut cleaned_label = clean(label);
    if cleaned_label.is_empty() {
        cleaned_label = clean(package);
    }
    Ok((program.into(), cleaned_label))
}

/// Writes `job-<hex16>` directly into `out` after clearing it with zero heap allocations.
pub fn install_folder_into(job_id: u64, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.clear();
    let need = INSTALL_FOLDER.len() + 16;
    if out.capacity() < need {
        out.reserve(need - out.capacity());
    }
    out.push_str(INSTALL_FOLDER);
    let mut buf = [0u8; 16];
    let mut v = job_id;
    for slot in buf.iter_mut().rev() {
        *slot = HEX[(v & 0xf) as usize];
        v >>= 4;
    }
    if let Ok(hex) = core::str::from_utf8(&buf) {
        out.push_str(hex);
    }
}

/// The folder of one install. The builder guest writes only there.
pub fn install_folder(job_id: u64) -> String {
    let mut out = String::with_capacity(INSTALL_FOLDER.len() + 16);
    install_folder_into(job_id, &mut out);
    out
}

/// Returns true for the name of a folder from [`install_folder`].
pub fn is_install_folder(name: &str) -> bool {
    name.strip_prefix(INSTALL_FOLDER)
        .is_some_and(|id| id.len() == 16 && id.bytes().all(|b| b.is_ascii_hexdigit()))
}

const INSTALL_FOLDER: &str = "job-";

/// Returns true for the image names of the package installer.
pub fn is_package_image(image: &str) -> bool {
    image.starts_with("pkg_") || image.starts_with("pkg2_")
}

/// Collects the unique program names using `image` into `out` after clearing it (0 allocs when reused).
pub fn programs_for_image_into<'a>(entries: &'a [Entry], image: &str, out: &mut Vec<&'a str>) {
    out.clear();
    for entry in entries.iter().filter(|e| e.image == image) {
        let prog = entry.program.as_str();
        if !out.contains(&prog) {
            out.push(prog);
        }
    }
}

/// Single-pass zero-allocation install plan summary validator (`plan_install` without heap clones).
pub fn plan_install_summary(
    entries: &[Entry],
    image: &str,
    added: Option<&Entry>,
) -> Result<ImageUseSummary, String> {
    if !identifier(image) {
        let mut err = String::with_capacity(30 + image.len());
        err.push_str("The image name '");
        err.push_str(image);
        err.push_str("' is too long");
        return Err(err);
    }
    let mut progs: [&str; MAX_ENTRIES] = [""; MAX_ENTRIES];
    let mut prog_count = 0usize;
    let mut summary = ImageUseSummary::default();
    for entry in entries.iter().filter(|e| e.image == image).chain(added) {
        if entry.nvenc
            || entry.vrbus
            || entry.openvr.is_some()
            || entry.vr_grant.is_some()
            || !matches!(entry.render, None | Some(Backend::Venus))
        {
            let mut err = String::with_capacity(84 + entry.label.len() + image.len());
            err.push('\'');
            err.push_str(&entry.label);
            err.push_str("' uses guest support that the installer cannot build. Rebuild ");
            err.push_str(image);
            err.push_str(".img on a host.");
            return Err(err);
        }
        if entry.image == image {
            let prog = entry.program.as_str();
            if !progs[..prog_count].contains(&prog) && prog_count < MAX_ENTRIES {
                progs[prog_count] = prog;
                prog_count += 1;
            }
        }
        summary.web |= entry.web;
        summary.audio |= entry.audio;
        summary.venus |= entry.render == Some(Backend::Venus);
    }
    if prog_count == 0 && entries.len() >= MAX_ENTRIES {
        return Err(String::from("LINUX.CFG has no room for another container"));
    }
    summary.program_count = prog_count;
    Ok(summary)
}

/// Populates `out` with the planned image usage in a single pass, reusing vector and string capacities.
pub fn plan_install_into(
    entries: &[Entry],
    image: &str,
    added: Option<&Entry>,
    out: &mut ImageUse,
) -> Result<(), String> {
    let summary = plan_install_summary(entries, image, added)?;
    out.web = summary.web;
    out.audio = summary.audio;
    out.venus = summary.venus;
    let mut written = 0usize;
    for entry in entries.iter().filter(|e| e.image == image) {
        let prog = entry.program.as_str();
        if out.programs[..written].iter().any(|p| p == prog) {
            continue;
        }
        if written < out.programs.len() {
            out.programs[written].clear();
            out.programs[written].push_str(prog);
        } else {
            out.programs.push(String::from(prog));
        }
        written += 1;
    }
    out.programs.truncate(written);
    Ok(())
}

/// Returns what a new build of `image` must keep for the existing entries. The installer calls it
/// before a build replaces the installed file. `added` is the entry of an application that joins an
/// existing container. An error means that the new image could not serve an entry, or that the
/// catalog has no room for a new container.
pub fn plan_install(
    entries: &[Entry],
    image: &str,
    added: Option<&Entry>,
) -> Result<ImageUse, String> {
    let mut used = ImageUse::default();
    plan_install_into(entries, image, added, &mut used)?;
    Ok(used)
}

/// What [`register_install`] did with the catalog. Both variants carry the label in the catalog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InstalledEntry {
    Added(String),
    Kept(String),
}

/// Records a finished package install in the catalog.
///
/// A second install of a package changes no entry: [`plan_install`] made the image fit the
/// existing ones. A new entry gets a numbered label when another entry has its label.
pub fn register_install(entries: &mut Vec<Entry>, mut installed: Entry) -> InstalledEntry {
    if let Some(entry) = entries
        .iter()
        .find(|e| e.image == installed.image && e.program == installed.program)
    {
        return InstalledEntry::Kept(entry.label.clone());
    }
    if entries.iter().any(|e| e.label == installed.label) {
        let base = core::mem::take(&mut installed.label);
        let mut candidate = String::with_capacity(MAX_LABEL_CHARS);
        let mut n = 2u32;
        loop {
            let digits = decimal_len(n);
            let head_limit = MAX_LABEL_CHARS.saturating_sub(1 + digits);
            let cut = base
                .char_indices()
                .nth(head_limit)
                .map_or(base.len(), |(idx, _)| idx);
            candidate.clear();
            candidate.push_str(base[..cut].trim_end());
            candidate.push(' ');
            push_u64_dec(&mut candidate, u64::from(n));
            if !entries.iter().any(|e| e.label == candidate) {
                installed.label = candidate;
                break;
            }
            n += 1;
        }
    }
    let label = installed.label.clone();
    add_entry(entries, installed);
    InstalledEntry::Added(label)
}

#[inline]
const fn decimal_len(mut n: u32) -> usize {
    let mut len = 1usize;
    while n >= 10 {
        n /= 10;
        len += 1;
    }
    len
}

#[derive(Clone, Copy)]
struct EntryMeta<'a> {
    image: &'a str,
    program: &'a str,
    label: &'a str,
    share_group: Option<&'a str>,
    home: Option<crate::block_volume::Id>,
    home_dir: Option<&'a str>,
    render: Option<Backend>,
    vrbus: bool,
    openvr: Option<OpenVrRuntime>,
}

impl<'a> EntryMeta<'a> {
    const EMPTY: Self = Self {
        image: "",
        program: "",
        label: "",
        share_group: None,
        home: None,
        home_dir: None,
        render: None,
        vrbus: false,
        openvr: None,
    };
}

#[inline]
fn assign_opt_str(dst: &mut Option<String>, src: Option<&str>) {
    match src {
        Some(s) => {
            if let Some(existing) = dst {
                existing.clear();
                existing.push_str(s);
            } else {
                *dst = Some(String::from(s));
            }
        }
        None => *dst = None,
    }
}

#[inline]
fn parse_u16_ascii(value: &str) -> Result<u16, &'static str> {
    if value.is_empty() {
        return Err("invalid application parameter");
    }
    let mut acc = 0u32;
    for b in value.bytes() {
        if !b.is_ascii_digit() {
            return Err("invalid application parameter");
        }
        acc = acc * 10 + u32::from(b - b'0');
        if acc > u16::MAX as u32 {
            return Err("invalid application parameter");
        }
    }
    Ok(acc as u16)
}

fn parse_line_borrowed<'a>(
    line: &'a str,
    seen: &[EntryMeta<'a>],
    uses_group_home: bool,
    keep_memory: bool,
    validate_host_paths: bool,
) -> Result<BorrowedEntry<'a>, &'static str> {
    let (image, rest) = line.split_once(' ').ok_or("missing Linux program")?;
    let (program, label) = rest
        .trim_start()
        .split_once(' ')
        .ok_or("missing Linux label")?;
    let mut parameters = program.split('+');
    let program = parameters.next().unwrap_or_default();
    let mut web = false;
    let mut audio = false;
    let mut vfs_ro = false;
    let mut allow_grants = true;
    let mut saw_grants_opt = false;
    let mut clipboard_policy = None;
    let mut mounts: [Option<BorrowedMount<'a>>; MAX_CONTAINER_MOUNTS] =
        [None; MAX_CONTAINER_MOUNTS];
    let mut mount_count = 0usize;
    let mut share_group: Option<&'a str> = None;
    let mut home = None;
    let mut home_dir: Option<&'a str> = None;
    let mut extra = None;
    let mut vr_grant = None;
    let mut memory = None;
    let mut vcpus = None;
    let mut render = None;
    let mut nvenc = false;
    let mut vrbus = false;
    let mut openvr = None;

    for parameter in parameters {
        match parameter.split_once('=') {
            None if parameter == "audio" && !audio => audio = true,
            None if parameter == "web" && !web => web = true,
            Some(("vfs", "ro")) if !vfs_ro => vfs_ro = true,
            Some(("grants", "off")) if !saw_grants_opt => {
                allow_grants = false;
                saw_grants_opt = true;
            }
            Some(("grants", "on")) if !saw_grants_opt => {
                allow_grants = true;
                saw_grants_opt = true;
            }
            Some(("clip", val)) if clipboard_policy.is_none() => {
                clipboard_policy =
                    Some(ClipboardPolicy::parse(val).ok_or("invalid clipboard policy")?);
            }
            Some(("mount", value)) => {
                if mount_count >= MAX_CONTAINER_MOUNTS {
                    return Err("too many container mounts");
                }
                let (alias, rhs) = value.split_once('=').ok_or("invalid container mount")?;
                let (host_path, mode_s) =
                    rhs.rsplit_once(':').ok_or("missing container mount mode")?;
                let mode = MountMode::parse(mode_s).ok_or("invalid container mount mode")?;
                let bm = BorrowedMount {
                    alias,
                    host_path,
                    mode,
                };
                bm.validate(validate_host_paths)?;
                if mounts[..mount_count]
                    .iter()
                    .flatten()
                    .any(|prev| prev.alias == alias)
                {
                    return Err("duplicate container mount alias");
                }
                mounts[mount_count] = Some(bm);
                mount_count += 1;
            }
            Some(("share", value)) if share_group.is_none() => {
                if !valid_share_group(value) {
                    return Err("invalid container share group");
                }
                share_group = Some(value);
            }
            None if parameter == "nvenc" && !nvenc => nvenc = true,
            None if parameter == "vrbus" && !vrbus => vrbus = true,
            Some(("home", value)) if home.is_none() && home_dir.is_none() => {
                if let Some(dir) = value.strip_prefix("dir:") {
                    if validate_host_paths {
                        validate_home_dir(dir)?;
                    }
                    home_dir = Some(dir);
                } else {
                    let id =
                        crate::block_volume::Id::parse(value).ok_or("invalid Linux home ID")?;
                    if seen.iter().any(|entry| {
                        entry.home == Some(id) && (entry.image != image || entry.program != program)
                    }) {
                        return Err("home already belongs to another installation");
                    }
                    home = Some(id);
                }
            }
            Some(("ports", value)) if extra.is_none() => {
                let (first, last) = value.split_once('-').ok_or("missing port range")?;
                extra = Some(
                    Ports::new(parse_u16_ascii(first)?, parse_u16_ascii(last)?)
                        .ok_or("invalid public port range")?,
                );
            }
            Some(("vr", value)) if vr_grant.is_none() => {
                let (ip_str, rest) = value.split_once(':').ok_or("invalid VR peer grant")?;
                let peer = parse_ipv4(ip_str).ok_or("invalid VR peer IPv4")?;
                let (tcp_str, udp_ports) = match rest.split_once(':') {
                    Some((tcp_s, udp_s)) => {
                        let (first, last) =
                            udp_s.split_once('-').ok_or("invalid VR UDP port range")?;
                        let ports = Ports::new(parse_u16_ascii(first)?, parse_u16_ascii(last)?)
                            .ok_or("invalid VR UDP port range")?;
                        (tcp_s, Some(ports))
                    }
                    None => (rest, None),
                };
                let tcp_port = parse_u16_ascii(tcp_str)?;
                vr_grant = Some(
                    VrPeerGrant::new(peer, tcp_port, udp_ports).ok_or("invalid VR peer grant")?,
                );
            }
            Some(("render", "gpu")) if render.is_none() => render = Some(Backend::Hardware),
            Some(("render", "cpu")) if render.is_none() => render = Some(Backend::Reference),
            Some(("render", "venus")) if render.is_none() => render = Some(Backend::Venus),
            Some(("render", "direct")) if render.is_none() => render = Some(Backend::DirectGpu),
            Some(("openvr", "opencomposite")) if openvr.is_none() => {
                openvr = Some(OpenVrRuntime::OpenComposite);
            }
            Some(("openvr", "steamvr")) if openvr.is_none() => {
                openvr = Some(OpenVrRuntime::SteamVr);
            }
            Some(("ram", "auto")) if memory.is_none() => {
                memory = Some(0);
            }
            Some(("ram", value)) if memory.is_none() => {
                let mib = parse_u16_ascii(value)? as usize;
                // Low RAM sits below 0xD000_0000 (up to 3 GiB); extra RAM maps above 4 GiB.
                if !(256..=MAX_GUEST_RAM_MIB).contains(&mib) || !mib.is_multiple_of(2) {
                    return Err("invalid guest memory size");
                }
                memory = Some(mib);
            }
            Some(("vcpus", "auto")) if vcpus.is_none() => {
                vcpus = Some(0);
            }
            Some(("vcpus", value)) if vcpus.is_none() => {
                let count = parse_u16_ascii(value)? as usize;
                if !(1..=crate::mp_table::MAX_VM_VCPUS).contains(&count) {
                    return Err("invalid guest vCPU count");
                }
                vcpus = Some(count);
            }
            _ => return Err("unknown or repeated Linux application option"),
        }
    }
    let label = label.trim();
    let memory_mib = memory.unwrap_or(0);
    let vcpus_val = vcpus.unwrap_or(0);
    validate_entry_scalars(&EntryScalars {
        image,
        program,
        label,
        memory_mib,
        vcpus: vcpus_val,
        web,
        render,
        nvenc,
        vrbus,
        openvr,
        extra,
        vr_grant,
    })?;
    if seen.len() == MAX_ENTRIES {
        return Err("too many Linux entries");
    }
    if seen.iter().any(|e| {
        e.label == label
            || (e.image == image
                && e.program == program
                && e.render == render
                && e.vrbus == vrbus
                && e.openvr == openvr)
    }) {
        return Err("duplicate Linux entry");
    }
    if uses_group_home {
        if home_dir.is_some() || home.is_some() {
            return Err("a row after #group-home cannot have its own home");
        }
        let found_home = share_group.and_then(|group| {
            seen.iter()
                .filter(|row| row.share_group == Some(group) && row.image == image)
                .find_map(|row| row.home_dir)
        });
        home_dir = Some(found_home.ok_or("no home before #group-home")?);
    }
    if let Some(dir) = home_dir
        && seen.iter().any(|e| {
            e.home_dir == Some(dir)
                && (e.image != image
                    || (e.program != program
                        && (e.share_group.is_none() || e.share_group != share_group)))
        })
    {
        return Err("home already belongs to another installation");
    }
    Ok(BorrowedEntry {
        image,
        program,
        label,
        web,
        audio,
        vfs_ro,
        allow_grants,
        clipboard_policy: clipboard_policy.unwrap_or(ClipboardPolicy::Manual),
        mounts,
        mount_count,
        share_group,
        home,
        home_dir,
        render,
        nvenc,
        vrbus,
        openvr,
        extra,
        vr_grant,
        memory_mib,
        vcpus: vcpus_val,
        keep_memory,
    })
}

fn parse_catalog_core<'a, F>(
    data: &'a [u8],
    validate_host_paths: bool,
    mut on_entry: F,
) -> Result<(), &'static str>
where
    F: FnMut(&BorrowedEntry<'a>) -> Result<(), &'static str>,
{
    if data.len() > MAX_BYTES {
        return Err("Linux catalog too large");
    }
    let mut seen: [EntryMeta<'a>; MAX_ENTRIES] = [EntryMeta::EMPTY; MAX_ENTRIES];
    let mut seen_len = 0usize;
    let mut uses_group_home = false;
    let mut keep_memory = true;
    for raw_line in core::str::from_utf8(data)
        .map_err(|_| "invalid Linux catalog encoding")?
        .lines()
    {
        let line = raw_line.trim();
        if line == GROUP_HOME_LINE {
            uses_group_home = true;
        }
        if line == NO_MEMORY_LINE {
            keep_memory = false;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let group_home_flag = core::mem::take(&mut uses_group_home);
        let mem_flag = core::mem::replace(&mut keep_memory, true);
        let entry = parse_line_borrowed(
            line,
            &seen[..seen_len],
            group_home_flag,
            mem_flag,
            validate_host_paths,
        )?;
        seen[seen_len] = EntryMeta {
            image: entry.image,
            program: entry.program,
            label: entry.label,
            share_group: entry.share_group,
            home: entry.home,
            home_dir: entry.home_dir,
            render: entry.render,
            vrbus: entry.vrbus,
            openvr: entry.openvr,
        };
        seen_len += 1;
        on_entry(&entry)?;
    }
    Ok(())
}

/// Validates and scans a single `LINUX.CFG` line into a zero-allocation [`BorrowedEntry`].
pub fn parse_entry_line(line: &str) -> Result<BorrowedEntry<'_>, &'static str> {
    parse_line_borrowed(line.trim(), &[], false, true, true)
}

/// Validates and streams every `LINUX.CFG` catalog entry into `on_entry` as a borrowed,
/// zero-allocation [`BorrowedEntry`].
pub fn scan_catalog<'a, F>(data: &'a [u8], mut on_entry: F) -> Result<(), &'static str>
where
    F: FnMut(BorrowedEntry<'a>) -> Result<(), &'static str>,
{
    parse_catalog_core(data, true, |entry| on_entry(*entry))
}

/// Parses a complete `LINUX.CFG` catalog directly into `out`, reusing existing vector and
/// element string/mount capacities cleanly.
pub fn parse_into(data: &[u8], out: &mut Vec<Entry>) -> Result<(), &'static str> {
    let mut count = 0usize;
    let res = parse_catalog_core(data, true, |entry| {
        if let Some(slot) = out.get_mut(count) {
            entry.assign_to(slot);
        } else {
            out.push(entry.to_owned_entry());
        }
        count += 1;
        Ok(())
    });
    match res {
        Ok(()) => {
            out.truncate(count);
            Ok(())
        }
        Err(err) => {
            out.clear();
            Err(err)
        }
    }
}

pub fn parse(data: &[u8]) -> Result<Vec<Entry>, &'static str> {
    let mut entries = Vec::with_capacity(8);
    parse_into(data, &mut entries)?;
    Ok(entries)
}

fn parse_ipv4(s: &str) -> Option<[u8; 4]> {
    let mut parts = s.split('.');
    let mut out = [0u8; 4];
    for octet in &mut out {
        let part = parts.next()?;
        if part.is_empty() || part.len() > 3 {
            return None;
        }
        let mut val: u16 = 0;
        for &b in part.as_bytes() {
            if !b.is_ascii_digit() {
                return None;
            }
            val = val * 10 + u16::from(b - b'0');
        }
        if val > u16::from(u8::MAX) {
            return None;
        }
        *octet = val as u8;
    }
    parts.next().is_none().then_some(out)
}

#[cfg(test)]
#[path = "tests/linux_app_tests.rs"]
mod tests;
