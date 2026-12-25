//! A boot-owned list of Linux launch targets. Names carry no authority.
//! Each entry selects a read-only image and one entry point inside that image.
use crate::clipboard::ClipboardPolicy;
use crate::guest_memory::MAX_GUEST_RAM_MIB;
use crate::guest_net::{Ports, VrPeerGrant};
use crate::guest_request::Link;
use crate::render::Backend;
use crate::vfs_bridge::{ContainerMount, MAX_CONTAINER_MOUNTS, MountMode};
use alloc::{format, string::String, vec::Vec};

pub const MAX_BYTES: usize = 8192;
pub const MAX_ENTRIES: usize = 32;
pub const MAX_LABEL_CHARS: usize = 36;

const DEVPTS_SETUP: &str = "mkdir -p /dev/pts\nif ! grep -q ' /dev/pts ' /proc/mounts 2>/dev/null; then mount -n -t devpts -o newinstance,ptmxmode=0666,mode=0620 devpts /dev/pts 2>/dev/null || mount -n -t devpts devpts /dev/pts 2>/dev/null || true; fi\n[ -c /dev/pts/ptmx ] && ln -sfn /dev/pts/ptmx /dev/ptmx 2>/dev/null || true\nchmod 666 /dev/ptmx /dev/pts/ptmx 2>/dev/null || true\n";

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
    /// The file bridge collects the changes in the home and in the mounted folders, see [`crate::gathered`].
    pub collects: bool,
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

/// The name of an image for the desktop. An image of the App Installer has this name too, but its
/// file is in `cranos/images` on a volume. `GuestDiskFile` in the kernel finds both.
pub fn image_disk(image: &str) -> String {
    format!("vol0:/cranos/{image}.img")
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
            collects: false,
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

    /// Returns true for two programs of one shared container.
    fn shares_container(&self, other: &Self) -> bool {
        self.share_group.is_some() && (&self.image, &self.share_group) == (&other.image, &other.share_group)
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
        self.home_dir.is_some() || self.mounts.iter().any(|m| m.mode == crate::vfs_bridge::MountMode::ReadWrite)
    }

    /// Returns the entry of the guest that runs all applications of this share group.
    pub fn group_host(&self) -> Option<Self> {
        let group = self.share_group.as_deref()?;
        let mut host = self.clone();
        host.program = String::from("zygote");
        host.label = format!("Shared: {group}");
        host.wine_launch = None;
        Some(host)
    }

    pub fn image(&self) -> &str {
        &self.image
    }

    pub fn program(&self) -> &str {
        &self.program
    }

    pub fn disk(&self) -> String {
        image_disk(&self.image)
    }

    pub fn script(&self) -> String {
        self.script_with_open_file(None)
    }

    /// `open_rel_path` is the first file of the program. It can also be a link.
    pub fn script_with_open_file(&self, open_rel_path: Option<&str>) -> String {
        let grant = if self.web {
            "export CRANOS_WEB=1\n"
        } else {
            ""
        };
        let audio = if self.audio {
            "(test -f /mnt/etc/cran-audio-v1 || test -f /mnt/etc/cran-vr-audio) || exit 78\nexport CRANOS_AUDIO=1\n"
        } else {
            ""
        };
        let vfs_ro = if self.vfs_ro {
            "test -f /mnt/etc/cran-vfs-ro-v1 || exit 79\nexport CRANOS_VFS_RO=1\n"
        } else {
            ""
        };
        let grants = if !self.allow_grants {
            "export CRANOS_GRANTS=0\n"
        } else {
            ""
        };
        let mounts = if self.mounts.is_empty() {
            String::new()
        } else {
            let list: Vec<String> = self
                .mounts
                .iter()
                .map(|m| format!("{}:{}", m.alias, m.mode.as_str()))
                .collect();
            format!("export CRANOS_MOUNTS={}\n", list.join(","))
        };
        let share = match self.share_group.as_deref() {
            Some(group) if valid_share_group(group) => format!("export CRANOS_SHARE_GROUP={group}\n"),
            _ => String::new(),
        };
        let home = if self.home_dir.is_some() {
            "export CRANOS_DIR_HOME=1\n"
        } else if self.home.is_some() {
            "test -f /mnt/etc/cran-home-v1 || exit 70\nexport CRANOS_HOME=1\n"
        } else {
            ""
        };
        let render = match self.render {
            Some(Backend::Venus) => {
                "export CRANOS_VENUS=1\nexport CRANOS_WAYLAND=1\nexport CRANOS_WL_DIRECT=1\nbash /render.sh || exit 1\n"
            }
            Some(Backend::DirectGpu) => "export CRANOS_DIRECT_GPU=1\nexport CRANOS_WAYLAND=1\n",
            Some(_) => "bash /render.sh || exit 1\n",
            None => "",
        };
        let nvenc = if self.nvenc {
            "export CRANOS_NVENC=1\n"
        } else {
            ""
        };
        let vrbus = if self.vrbus {
            "export CRANOS_VR_BUS=1\n"
        } else {
            ""
        };
        let vr = match self.vr_grant {
            Some(vr) => match vr.udp_ports {
                Some(udp) => format!(
                    "export CRANOS_VR_PORT={}\nexport CRANOS_VR_UDP_PORTS={}-{}\n",
                    vr.tcp_port,
                    udp.first(),
                    udp.last()
                ),
                None => format!("export CRANOS_VR_PORT={}\n", vr.tcp_port),
            },
            None => String::new(),
        };
        let openvr = match self.openvr {
            Some(OpenVrRuntime::OpenComposite) => "export CRANVR_OPENVR=opencomposite\n",
            Some(OpenVrRuntime::SteamVr) => "export CRANVR_OPENVR=steamvr\n",
            None => "",
        };
        let wine_env = match self.wine_launch.as_ref() {
            Some(spec) if spec.validate().is_ok() => {
                let mut out = format!("export CRANOS_WINE_EXE={}\n", shell_single_quote(&spec.exe));
                if let Some(ref wd) = spec.workdir {
                    out.push_str(&format!("export CRANOS_WINE_WORKDIR={}\n", shell_single_quote(wd)));
                }
                if !spec.args.is_empty() {
                    let joined = spec.args.join(" ");
                    out.push_str(&format!("export CRANOS_WINE_ARGS={}\n", shell_single_quote(&joined)));
                }
                out
            }
            _ => String::new(),
        };
        let open_file = match open_rel_path {
            Some(path) if is_safe_grant_open_path(path) => {
                format!("export CRANOS_OPEN_FILE='{path}'\n")
            }
            Some(rel) if is_safe_open_rel(rel) => format!("export CRANOS_OPEN_FILE=/work/{rel}\n"),
            Some(text) if Link::parse(text).is_ok_and(|link| link.address == text) => {
                format!("export CRANOS_OPEN_URL='{text}'\n")
            }
            _ => String::new(),
        };
        format!(
            "#!/usr/bin/bash\nexport CRANOS_XRGB=1\n{DEVPTS_SETUP}{grant}{audio}{vfs_ro}{grants}{mounts}{share}{home}{render}{nvenc}{vrbus}{vr}{openvr}{wine_env}{open_file}exec bash /mnt/launch.sh {}\n",
            self.program
        )
    }
}

fn shell_single_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\"'\"'");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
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
        && !name.bytes().any(|b| b.is_ascii_control() || b == b'\'' || b == b'\\')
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
        || entries.get(running).zip(entries.get(candidate)).is_some_and(|(a, b)| {
            (a.home.is_some() && a.home == b.home)
                || (a.home_dir.is_some() && a.home_dir == b.home_dir)
        })
}

/// The row after this line uses the saved home of its share group. A version of CranOS without shared
/// homes skips the line. It refuses a file with one home in two rows.
const GROUP_HOME_LINE: &str = "#group-home";

/// The container of the row after this line keeps no programs. An option in the row itself would make an
/// older CranOS refuse the whole file.
const NO_MEMORY_LINE: &str = "#keep-memory=off";

/// Returns the saved home of the share group of `entry`.
fn group_home<'a>(rows: &'a [Entry], entry: &Entry) -> Option<&'a String> {
    rows.iter().filter(|row| entry.shares_container(row)).find_map(|row| row.home_dir.as_ref())
}

/// Adds a row. All programs of a container keep their memory, or none does.
pub fn add_entry(entries: &mut Vec<Entry>, entry: Entry) {
    let keeps = entry.keep_memory && entries.iter().all(|row| row.keep_memory || !entry.shares_container(row));
    let index = entries.len();
    entries.push(entry);
    set_keep_memory(entries, index, keeps);
}

/// Changes the switch "Keep programs after a close" for the container of this row.
fn set_keep_memory(entries: &mut [Entry], index: usize, keeps: bool) {
    let entry = entries[index].clone();
    entries.iter_mut().filter(|row| entry.shares_container(row)).for_each(|row| row.keep_memory = keeps);
    entries[index].keep_memory = keeps;
}

/// Changes one row. The other rows with the saved home of its share group follow it. The switch "Keep
/// programs after a close" changes for the whole container. A row that comes into a container takes the
/// switch from there.
pub fn replace_entry(entries: &mut [Entry], index: usize, entry: Entry) {
    let old = core::mem::replace(&mut entries[index], entry);
    let new = entries[index].clone();
    if old.share_group.is_some()
        && old.home_dir.is_some()
        && (&old.image, &old.share_group) == (&new.image, &new.share_group)
    {
        for row in entries.iter_mut().filter(|e| {
            (&e.image, &e.share_group, &e.home_dir) == (&old.image, &old.share_group, &old.home_dir)
        }) {
            row.home = new.home;
            row.home_dir.clone_from(&new.home_dir);
        }
    }
    let mut rows = entries.iter().enumerate();
    let of_container = rows.find(|(i, row)| *i != index && new.shares_container(row)).map(|(_, row)| row.keep_memory);
    let is_new_choice = old.keep_memory != new.keep_memory;
    let keeps = of_container.filter(|_| !is_new_choice).unwrap_or(new.keep_memory);
    set_keep_memory(entries, index, keeps);
}

/// Validates a native host directory container home path (`+home=dir:<host_path>`).
pub fn validate_home_dir(path: &str) -> Result<(), &'static str> {
    if path.is_empty()
        || path.len() > 160
        || path
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace() || b == b'+' || b == b'\'' || b == b'"')
    {
        return Err("invalid native home directory path");
    }
    let target = crate::vfs_bridge::parse_host_path(path).map_err(|_| "invalid native home directory path")?;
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

fn identifier(word: &str) -> bool {
    !word.is_empty()
        && word.len() <= 48
        && word.as_bytes()[0].is_ascii_alphanumeric()
        && word
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
}

/// Validates a single container catalog entry against every `LINUX.CFG` invariant.
pub fn validate_entry(entry: &Entry) -> Result<(), &'static str> {
    if !identifier(&entry.image)
        || !identifier(&entry.program)
        || entry.label.is_empty()
        || entry.label.chars().count() > MAX_LABEL_CHARS
        || entry.label.chars().any(char::is_control)
    {
        return Err("invalid Linux entry");
    }
    if entry.memory_mib != 0
        && (!(256..=MAX_GUEST_RAM_MIB).contains(&entry.memory_mib)
            || !entry.memory_mib.is_multiple_of(2))
    {
        return Err("invalid guest memory size");
    }
    if entry.vcpus > crate::mp_table::MAX_VM_VCPUS {
        return Err("invalid guest vCPU count");
    }
    if entry.extra.is_some() && !entry.web {
        return Err("additional ports require a network grant");
    }
    if entry.nvenc && entry.render != Some(Backend::Venus) {
        return Err("nvenc requires render=venus");
    }
    if entry.vrbus && (!entry.nvenc || entry.render != Some(Backend::Venus)) {
        return Err("vrbus requires render=venus and nvenc");
    }
    if entry.vrbus && entry.vr_grant.is_some() {
        return Err("vrbus cannot be combined with legacy vr peer grant");
    }
    if entry.vr_grant.is_some() && !entry.nvenc && entry.render != Some(Backend::DirectGpu) {
        return Err("VR peer grant requires nvenc or render=direct");
    }
    if entry.openvr.is_some() && !entry.vrbus && entry.vr_grant.is_none() {
        return Err("openvr requires vrbus or a VR peer grant");
    }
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

/// Formats one catalog entry as a canonical `LINUX.CFG` line.
pub fn format_entry(entry: &Entry) -> String {
    let mut spec = String::from(entry.program.as_str());
    if entry.web {
        spec.push_str("+web");
    }
    if entry.audio {
        spec.push_str("+audio");
    }
    if entry.vfs_ro {
        spec.push_str("+vfs=ro");
    }
    if !entry.allow_grants {
        spec.push_str("+grants=off");
    }
    if entry.clipboard_policy == ClipboardPolicy::Auto {
        spec.push_str("+clip=auto");
    }
    for m in &entry.mounts {
        spec.push_str(&format!("+mount={}={}:{}", m.alias, m.host_path, m.mode.as_str()));
    }
    if let Some(ref group) = entry.share_group {
        spec.push_str(&format!("+share={group}"));
    }
    if let Some(ports) = entry.extra {
        spec.push_str(&format!("+ports={}-{}", ports.first(), ports.last()));
    }
    if entry.memory_mib != 0 {
        spec.push_str(&format!("+ram={}", entry.memory_mib));
    }
    if entry.vcpus != 0 {
        spec.push_str(&format!("+vcpus={}", entry.vcpus));
    }
    if let Some(render) = entry.render {
        let mode = match render {
            Backend::Hardware => "gpu",
            Backend::Reference => "cpu",
            Backend::Venus => "venus",
            Backend::DirectGpu => "direct",
        };
        spec.push_str(&format!("+render={mode}"));
    }
    if entry.nvenc {
        spec.push_str("+nvenc");
    }
    if entry.vrbus {
        spec.push_str("+vrbus");
    }
    if let Some(openvr) = entry.openvr {
        let mode = match openvr {
            OpenVrRuntime::OpenComposite => "opencomposite",
            OpenVrRuntime::SteamVr => "steamvr",
        };
        spec.push_str(&format!("+openvr={mode}"));
    }
    if let Some(ref home_dir) = entry.home_dir {
        spec.push_str(&format!("+home=dir:{home_dir}"));
    } else if let Some(home) = entry.home {
        spec.push_str(&format!("+home={}", home.to_hex()));
    }
    if entry.collects {
        spec.push_str("+writes=collected");
    }
    if let Some(vr) = entry.vr_grant {
        let ip = vr.peer;
        match vr.udp_ports {
            Some(udp) => spec.push_str(&format!(
                "+vr={}.{}.{}.{}:{}:{}-{}",
                ip[0],
                ip[1],
                ip[2],
                ip[3],
                vr.tcp_port,
                udp.first(),
                udp.last()
            )),
            None => spec.push_str(&format!(
                "+vr={}.{}.{}.{}:{}",
                ip[0], ip[1], ip[2], ip[3], vr.tcp_port
            )),
        }
    }
    format!("{} {} {}", entry.image, spec, entry.label.trim())
}

/// Validates and serializes a complete `LINUX.CFG` catalog with self-checked round-trip parsing.
pub fn format_catalog(entries: &[Entry]) -> Result<String, &'static str> {
    if entries.len() > MAX_ENTRIES {
        return Err("too many Linux entries");
    }
    let mut out = String::new();
    for (i, entry) in entries.iter().enumerate() {
        validate_entry(entry)?;
        if !entry.keep_memory {
            out.push_str(NO_MEMORY_LINE);
            out.push('\n');
        }
        if entry.home_dir.is_some() && group_home(&entries[..i], entry) == entry.home_dir.as_ref() {
            let mut row = entry.clone();
            row.home_dir = None;
            out.push_str(GROUP_HOME_LINE);
            out.push('\n');
            out.push_str(&format_entry(&row));
        } else {
            out.push_str(&format_entry(entry));
        }
        out.push('\n');
    }
    if out.len() > MAX_BYTES {
        return Err("Linux catalog too large");
    }
    let reparsed = parse(out.as_bytes())?;
    if reparsed != entries {
        return Err("Linux catalog round-trip mismatch");
    }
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

/// Returns the image name of an installed package. Two packages never share a name, also on a
/// volume that ignores case. A name with another character than `[a-z0-9-]` gets the `pkg2_`
/// prefix and escapes. Older installs replaced these characters by `_` below `pkg_`, so the
/// package of such an image is unknown.
pub fn package_image(package: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || c == '-';
    if package.chars().all(plain) {
        return format!("pkg_{package}");
    }
    let mut image = String::from("pkg2_");
    for c in package.chars() {
        match c {
            '_' => image.push_str("__"),
            '.' => image.push_str("_d"),
            '+' => image.push_str("_p"),
            '@' => image.push_str("_a"),
            c => image.push(c),
        }
    }
    image
}

/// Checks the application of a package for a catalog row. The builder guest can run foreign code, so
/// the program must be a plain name. The label loses the characters that a row cannot hold.
pub fn package_app(package: &str, program: &str, label: &str) -> Result<(String, String), String> {
    if !identifier(program) {
        return Err(String::from("the builder sent an invalid program name"));
    }
    let clean = |text: &str| {
        let text: String = text.chars().filter(|c| !c.is_control()).take(MAX_LABEL_CHARS).collect();
        String::from(text.trim())
    };
    let label = Some(clean(label)).filter(|l| !l.is_empty()).unwrap_or_else(|| clean(package));
    Ok((program.into(), label))
}

/// The folder of one install. The builder guest writes only there.
pub fn install_folder(job_id: u64) -> String {
    format!("{INSTALL_FOLDER}{job_id:016x}")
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

/// Returns what a new build of `image` must keep for the existing entries. The installer calls it
/// before a build replaces the installed file. `added` is the entry of an application that joins an
/// existing container. An error means that the new image could not serve an entry, or that the
/// catalog has no room for a new container.
pub fn plan_install(entries: &[Entry], image: &str, added: Option<&Entry>) -> Result<ImageUse, String> {
    if !identifier(image) {
        return Err(format!("The image name '{image}' is too long"));
    }
    let mut used = ImageUse::default();
    for entry in entries.iter().filter(|e| e.image == image) {
        if !used.programs.contains(&entry.program) {
            used.programs.push(entry.program.clone());
        }
    }
    for entry in entries.iter().filter(|e| e.image == image).chain(added) {
        if entry.nvenc
            || entry.vrbus
            || entry.openvr.is_some()
            || entry.vr_grant.is_some()
            || !matches!(entry.render, None | Some(Backend::Venus))
        {
            return Err(format!(
                "'{}' uses guest support that the installer cannot build. Rebuild {image}.img on a host.",
                entry.label
            ));
        }
        used.web |= entry.web;
        used.audio |= entry.audio;
        used.venus |= entry.render == Some(Backend::Venus);
    }
    // The program of a new package is not known yet. It can have an entry from an earlier install, or
    // be no application. The installer checks the catalog again before it moves the image.
    if used.programs.is_empty() && entries.len() >= MAX_ENTRIES {
        return Err(String::from("LINUX.CFG has no room for another container"));
    }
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
    let taken = |label: &str| entries.iter().any(|e| e.label == label);
    let base = installed.label.clone();
    let mut n = 2;
    while taken(&installed.label) {
        let suffix = format!(" {n}");
        let head: String = base.chars().take(MAX_LABEL_CHARS - suffix.len()).collect();
        installed.label = format!("{}{suffix}", head.trim_end());
        n += 1;
    }
    let label = installed.label.clone();
    add_entry(entries, installed);
    InstalledEntry::Added(label)
}

pub fn parse(data: &[u8]) -> Result<Vec<Entry>, &'static str> {
    if data.len() > MAX_BYTES {
        return Err("Linux catalog too large");
    }
    let mut entries: Vec<Entry> = Vec::new();
    let mut uses_group_home = false;
    let mut keep_memory = true;
    for line in core::str::from_utf8(data)
        .map_err(|_| "invalid Linux catalog encoding")?
        .lines()
    {
        let line = line.trim();
        if line == GROUP_HOME_LINE {
            uses_group_home = true;
        }
        if line == NO_MEMORY_LINE {
            keep_memory = false;
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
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
        let mut mounts: Vec<ContainerMount> = Vec::new();
        let mut share_group: Option<String> = None;
        let mut home = None;
        let mut home_dir: Option<String> = None;
        let mut collects = false;
        let mut extra = None;
        let mut vr_grant = None;
        let mut memory = None;
        let mut vcpus = None;
        let mut render = None;
        let mut nvenc = false;
        let mut vrbus = false;
        let mut openvr = None;
        for parameter in parameters {
            let decimal = |value: &str| {
                if !value.bytes().all(|c| c.is_ascii_digit()) {
                    return Err("invalid application parameter");
                }
                value
                    .parse::<u16>()
                    .map_err(|_| "invalid application parameter")
            };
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
                    if mounts.len() >= MAX_CONTAINER_MOUNTS {
                        return Err("too many container mounts");
                    }
                    let (alias, rhs) = value.split_once('=').ok_or("invalid container mount")?;
                    let (host_path, mode_s) =
                        rhs.rsplit_once(':').ok_or("missing container mount mode")?;
                    let mode = MountMode::parse(mode_s).ok_or("invalid container mount mode")?;
                    let cm = ContainerMount {
                        alias: String::from(alias),
                        host_path: String::from(host_path),
                        mode,
                    };
                    cm.validate()?;
                    if mounts.iter().any(|prev| prev.alias == cm.alias) {
                        return Err("duplicate container mount alias");
                    }
                    mounts.push(cm);
                }
                Some(("share", value)) if share_group.is_none() => {
                    if !valid_share_group(value) {
                        return Err("invalid container share group");
                    }
                    share_group = Some(String::from(value));
                }
                None if parameter == "nvenc" && !nvenc => nvenc = true,
                None if parameter == "vrbus" && !vrbus => vrbus = true,
                Some(("home", value)) if home.is_none() && home_dir.is_none() => {
                    if let Some(dir) = value.strip_prefix("dir:") {
                        validate_home_dir(dir)?;
                        home_dir = Some(String::from(dir));
                    } else {
                        let id =
                            crate::block_volume::Id::parse(value).ok_or("invalid Linux home ID")?;
                        if entries.iter().any(|entry| {
                            entry.home == Some(id)
                                && (entry.image != image || entry.program != program)
                        }) {
                            return Err("home already belongs to another installation");
                        }
                        home = Some(id);
                    }
                }
                Some(("writes", "collected")) if !collects => collects = true,
                Some(("ports", value)) if extra.is_none() => {
                    let (first, last) = value.split_once('-').ok_or("missing port range")?;
                    extra = Some(
                        Ports::new(decimal(first)?, decimal(last)?)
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
                            let ports = Ports::new(decimal(first)?, decimal(last)?)
                                .ok_or("invalid VR UDP port range")?;
                            (tcp_s, Some(ports))
                        }
                        None => (rest, None),
                    };
                    let tcp_port = decimal(tcp_str)?;
                    vr_grant = Some(
                        VrPeerGrant::new(peer, tcp_port, udp_ports)
                            .ok_or("invalid VR peer grant")?,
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
                    let mib = decimal(value)? as usize;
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
                    let count = decimal(value)? as usize;
                    if !(1..=crate::mp_table::MAX_VM_VCPUS).contains(&count) {
                        return Err("invalid guest vCPU count");
                    }
                    vcpus = Some(count);
                }
                _ => return Err("unknown or repeated Linux application option"),
            }
        }
        if extra.is_some() && !web {
            return Err("additional ports require a network grant");
        }
        if nvenc && render != Some(Backend::Venus) {
            return Err("nvenc requires render=venus");
        }
        if vrbus && (!nvenc || render != Some(Backend::Venus)) {
            return Err("vrbus requires render=venus and nvenc");
        }
        if vrbus && vr_grant.is_some() {
            return Err("vrbus cannot be combined with legacy vr peer grant");
        }
        if vr_grant.is_some() && !nvenc && render != Some(Backend::DirectGpu) {
            return Err("VR peer grant requires nvenc or render=direct");
        }
        if openvr.is_some() && !vrbus && vr_grant.is_none() {
            return Err("openvr requires vrbus or a VR peer grant");
        }
        let label = label.trim();
        if !identifier(image)
            || !identifier(program)
            || label.is_empty()
            || label.chars().count() > MAX_LABEL_CHARS
            || label.chars().any(char::is_control)
        {
            return Err("invalid Linux entry");
        }
        if entries.len() == MAX_ENTRIES {
            return Err("too many Linux entries");
        }
        if entries.iter().any(|e| {
            e.label == label
                || (e.image == image
                    && e.program == program
                    && e.render == render
                    && e.vrbus == vrbus
                    && e.openvr == openvr)
        }) {
            return Err("duplicate Linux entry");
        }
        let mut entry = Entry {
            image: image.into(),
            program: program.into(),
            label: label.into(),
            home,
            home_dir,
            collects,
            web,
            audio,
            vfs_ro,
            allow_grants,
            clipboard_policy: clipboard_policy.unwrap_or(ClipboardPolicy::Manual),
            mounts,
            share_group,
            render,
            nvenc,
            vrbus,
            openvr,
            extra,
            vr_grant,
            memory_mib: memory.unwrap_or(0),
            vcpus: vcpus.unwrap_or(0),
            keep_memory: core::mem::replace(&mut keep_memory, true),
            wine_launch: None,
        };
        if core::mem::take(&mut uses_group_home) {
            if entry.has_persistent_home() {
                return Err("a row after #group-home cannot have its own home");
            }
            let home = group_home(&entries, &entry).ok_or("no home before #group-home")?;
            entry.home_dir = Some(home.clone());
        }
        // The applications of a share group use one home. Each other home has one application.
        if entries.iter().any(|e| {
            entry.home_dir.is_some()
                && e.home_dir == entry.home_dir
                && (e.image != entry.image
                    || (e.program != entry.program
                        && (e.share_group.is_none() || e.share_group != entry.share_group)))
        }) {
            return Err("home already belongs to another installation");
        }
        entries.push(entry);
    }
    Ok(entries)
}

fn parse_ipv4(s: &str) -> Option<[u8; 4]> {
    let mut parts = s.split('.');
    let mut out = [0u8; 4];
    for octet in &mut out {
        let part = parts.next()?;
        if part.is_empty() || !part.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        *octet = part.parse::<u8>().ok()?;
    }
    parts.next().is_none().then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_is_opt_in_and_works_with_unified_headset_routing() {
        let entries = parse(b"disk a+audio A\ndisk b+web B\ndisk c+audio+render=venus+nvenc+vrbus C").unwrap();
        assert!(entries[0].audio && !entries[0].web);
        assert!(entries[0].script().contains("(test -f /mnt/etc/cran-audio-v1 || test -f /mnt/etc/cran-vr-audio) || exit 78\nexport CRANOS_AUDIO=1"));
        assert!(!entries[1].script().contains("CRANOS_AUDIO"));
        assert!(entries[2].audio && entries[2].vrbus);
        assert!(parse(b"disk a+audio+audio A").is_err());
    }

    #[test]
    fn a_second_install_changes_no_entry_and_builds_the_support_in_use() {
        for (catalog, web, audio, venus) in [
            ("pkg_shop shop Mine", false, false, false),
            (
                "pkg_shop shop+web+grants=off+mount=docs=/vol0/docs:ro+ports=27015-27050+ram=4096 Mine",
                true,
                false,
                false,
            ),
            ("pkg_shop shop+audio+vfs=ro+home=dir:/vol0/cranos/homes/pkg_shop Mine", false, true, false),
            ("pkg_shop shop+home=00112233445566778899aabbccddeeff Mine", false, false, false),
            ("pkg_shop shop CPU\npkg_shop shop+render=venus GPU", false, false, true),
            // The needs of another image do not count.
            ("pkg_shop shop Mine\nvr game+web+audio+render=venus+nvenc+vrbus Game", false, false, false),
        ] {
            let mut entries = parse(catalog.as_bytes()).unwrap();
            let before = entries.clone();
            let used = ImageUse { programs: alloc::vec!["shop".into()], web, audio, venus };
            assert_eq!(plan_install(&entries, "pkg_shop", None), Ok(used), "{catalog}");
            let new = parse(b"pkg_shop shop+web+audio+render=venus+clip=auto Shop").unwrap().remove(0);
            assert_eq!(
                register_install(&mut entries, new),
                InstalledEntry::Kept(before[0].label.clone())
            );
            assert_eq!(entries, before, "an install must not add access: {catalog}");
            assert!(format_catalog(&entries).is_ok());
        }
    }

    #[test]
    fn an_install_that_would_break_an_entry_stops_before_the_build() {
        for catalog in [
            "pkg_shop shop+render=venus+nvenc A",
            "pkg_shop shop+render=venus+nvenc+vrbus+openvr=steamvr A",
            "pkg_shop shop+render=venus+nvenc+vrbus+openvr=steamvr A\n\
             pkg_shop shop+render=venus+nvenc+vrbus+openvr=opencomposite B",
            "pkg_shop shop+web+render=venus+nvenc+vr=192.168.1.42:9950 A",
            "pkg_shop shop+web+render=direct+vr=192.168.1.42:9950 A",
            "pkg_shop shop+render=cpu A",
        ] {
            let entries = parse(catalog.as_bytes()).unwrap();
            assert!(plan_install(&entries, "pkg_shop", None).is_err(), "{catalog}");
            assert!(plan_install(&entries, "pkg_other", None).is_ok(), "{catalog}");
            // An application that joins a container brings the settings of the container.
            assert!(plan_install(&[], "pkg_shop", Some(&entries[0])).is_err(), "{catalog}");
        }
        let full: String = (0..MAX_ENTRIES).map(|n| format!("pkg_{n} app App {n}\n")).collect();
        let entries = parse(full.as_bytes()).unwrap();
        assert!(plan_install(&entries, "pkg_new", None).is_err());
        assert!(plan_install(&entries, "pkg_0", None).is_ok());

        // A repeated install finds its entry. A new application does not fit and must stop before the move.
        assert!(plan_install(&entries, "pkg_0", Some(&entries[0])).is_ok());
        let mut next = entries.clone();
        assert_eq!(register_install(&mut next, entries[0].clone()), InstalledEntry::Kept("App 0".into()));
        assert!(format_catalog(&next).is_ok());
        let new = parse(b"pkg_0 other Other").unwrap().remove(0);
        assert_eq!(register_install(&mut next, new), InstalledEntry::Added("Other".into()));
        assert!(format_catalog(&next).is_err());
    }

    #[test]
    fn an_image_keeps_every_program_and_the_support_that_each_one_needs() {
        let entries = parse(b"pkg_shop shop A\npkg_shop editor+audio B\npkg_shop shop+render=venus C\nvr game D").unwrap();
        let mut used = ImageUse {
            programs: alloc::vec!["shop".into(), "editor".into()],
            web: false,
            audio: true,
            venus: true,
        };
        assert_eq!(plan_install(&entries, "pkg_shop", None), Ok(used.clone()));
        let added = parse(b"pkg_shop app+web New").unwrap().remove(0);
        used.web = true;
        assert_eq!(plan_install(&entries, "pkg_shop", Some(&added)), Ok(used));
    }

    #[test]
    fn each_package_has_its_own_valid_image_name() {
        assert_eq!(package_image("firefox"), "pkg_firefox");
        assert_eq!(package_image("7zip-gui"), "pkg_7zip-gui");
        assert_eq!(package_image("gtk+3.0@x_z"), "pkg2_gtk_p3_d0_ax__z");
        // An older install of "pkg+lib" is pkg_pkg_lib. No package takes that image over.
        assert_eq!(package_image("pkg+lib"), "pkg2_pkg_plib");
        let packages = ["a_b", "a.b", "a+b", "a@b", "a-b", "ab", "a_.b", "a._b", "a_db", "a__b", "a_pb"];
        for (n, package) in packages.iter().enumerate() {
            assert!(plan_install(&[], &package_image(package), None).is_ok());
            assert!(packages[..n].iter().all(|p| package_image(p) != package_image(package)));
            assert!(is_package_image(&package_image(package)));
        }
        assert!(plan_install(&[], &package_image(&"x".repeat(44)), None).is_ok());
        assert!(plan_install(&[], &package_image(&"x".repeat(45)), None).is_err());
    }

    #[test]
    fn a_package_cannot_add_rights_through_its_names() {
        for program in ["", "shop+vfs=ro", "shop Shop\nshop", "../shop", "shop\n"] {
            assert!(package_app("shop", program, "Shop").is_err(), "{program:?}");
        }
        let label = |text: &str| package_app("shop", "shop-app", text).unwrap().1;
        assert_eq!(label(" My Shop "), "My Shop");
        assert_eq!(label("Shop\npkg_shop shop+vfs=ro Other"), "Shoppkg_shop shop+vfs=ro Other");
        assert_eq!(label("\n\t "), "shop");
        assert_eq!(label(&"x".repeat(500)).chars().count(), MAX_LABEL_CHARS);
        let row = format!("pkg_shop shop-app {}", label("+vfs=ro +web"));
        let entry = parse(row.as_bytes()).unwrap().remove(0);
        assert_eq!((entry.program(), entry.vfs_ro, entry.web), ("shop-app", false, false));
    }

    #[test]
    fn an_install_folder_is_known_by_its_name() {
        for id in [0, 7, u64::MAX] {
            assert!(is_install_folder(&install_folder(id)));
        }
        for name in ["job-", "job-1", "pkg_shop.img", "job-000000000000000g", "xjob-0000000000000000"] {
            assert!(!is_install_folder(name), "{name}");
        }
    }

    #[test]
    fn a_new_package_gets_a_free_label() {
        let mut entries = parse(b"shared firefox+web Firefox\nother b Firefox 2").unwrap();
        let new = parse(b"pkg_firefox firefox+web Firefox").unwrap().remove(0);
        assert_eq!(register_install(&mut entries, new), InstalledEntry::Added("Firefox 3".into()));
        assert_eq!(entries.len(), 3);
        assert!(format_catalog(&entries).is_ok());

        let long = "\u{e9}".repeat(MAX_LABEL_CHARS);
        let row = |image: &str| parse(format!("{image} app {long}").as_bytes()).unwrap().remove(0);
        let mut entries = alloc::vec![row("pkg_a")];
        register_install(&mut entries, row("pkg_b"));
        assert_eq!(entries[1].label.chars().count(), MAX_LABEL_CHARS);
        assert!(entries[1].label.ends_with(" 2"));
        assert!(format_catalog(&entries).is_ok());
    }

    #[test]
    fn launch_selects_the_installed_image_without_importing_workspace_files() {
        let entries =
            parse(b"# two clients\r\ndesktop web+web Web browser\ndesktop reader Documents\n")
                .unwrap();
        assert!(entries[0].web);
        assert!(!entries[1].web);
        assert_eq!(entries[0].label, "Web browser");
        assert_eq!(entries[0].disk(), "vol0:/cranos/desktop.img");
        assert_eq!(entries[0].disk(), entries[1].disk());
        assert_eq!(
            entries[1].script(),
            format!("#!/usr/bin/bash\nexport CRANOS_XRGB=1\n{DEVPTS_SETUP}exec bash /mnt/launch.sh reader\n")
        );
        assert_ne!(entries[0].script(), entries[1].script());
    }

    #[test]
    fn render_backend_requires_a_single_explicit_grant() {
        let entries = parse(b"d a+render=gpu A\nd b+render=cpu B\nd c C\nd v+render=venus V").unwrap();
        assert_eq!(entries[0].render, Some(Backend::Hardware));
        assert_eq!(entries[1].render, Some(Backend::Reference));
        assert!(entries[1].script().contains("/render.sh"));
        assert!(!entries[1].script().contains("CRANOS_VENUS=1"));
        assert_eq!(entries[2].render, None);
        assert!(!entries[2].script().contains("/render.sh"));
        assert_eq!(entries[3].render, Some(Backend::Venus));
        assert!(entries[3].script().contains("CRANOS_VENUS=1"));
        assert!(entries[3].script().contains("CRANOS_WAYLAND=1"));
        assert!(entries[3].script().contains("/render.sh"));
        assert!(parse(b"d a+render=cpu+render=gpu A").is_err());
        assert!(parse(b"d a+render=venus+render=gpu A").is_err());
        assert!(parse(b"d a+render=bad A").is_err());
    }

    #[test]
    fn additional_ports_are_local_to_the_requested_client() {
        let entries =
            parse(b"disk shop+web+ports=27015-27050+ram=3072 Store\ndisk browser+web Web").unwrap();
        assert_eq!(entries[0].extra, Ports::new(27015, 27050));
        assert!(entries[0].web && entries[1].web);
        assert!(entries[1].extra.is_none());
        assert_eq!(entries[0].memory_mib, 3072);
        assert_eq!(entries[1].memory_mib, 0);
        assert_eq!(entries[1].vcpus, 0);
        let offline = parse(b"disk calc+ram=512 Calculator").unwrap();
        assert_eq!(offline[0].memory_mib, 512);
        assert!(!offline[0].web);
        assert!(!entries[0].script().contains("27015"));
    }

    #[test]
    fn homes_are_optional_and_exclusive_to_an_installation() {
        let id = "abcdef1234567890abcdef1234567890";
        let rows = format!("disk a+home={id} A\ndisk b B");
        let parsed = parse(rows.as_bytes()).unwrap();
        assert!(parsed[0].script().contains("CRANOS_HOME=1"));
        assert!(!parsed[1].script().contains("CRANOS_HOME"));
        assert!(!parsed[0].script().contains(id));
        assert!(parse(format!("{rows}\ndisk c+home={id} C").as_bytes()).is_err());
        assert!(parse(format!("disk a+home={id}+home={id} A").as_bytes()).is_err());
        assert!(parse(b"disk a+home=xxx A").is_err());
    }

    #[test]
    fn bad_rows_reject_the_entire_catalog() {
        for row in [
            "../root a A",
            "disk a;id A",
            "disk a+unknown A",
            "disk x+ram=8194 A",
            "disk x+ram=255 A",
            "disk x+ram=511 A",
            "disk x+ram=512+ram=1024 A",
            "disk x+ram= A",
            "disk x++web A",
            "disk x+ports=27015-27050 A",
            "disk x+web+ports=1023-1024 A",
            "disk x+web+ports=27050-27015 A",
            "disk x+web+ports=1024-1088 A",
            "disk x+web+ports=65535-65536 A",
            "disk x+web+ports=9- A",
            "disk x+web+ports=1024-1024+ports=1024-1024 A",
            "disk a+web+web A",
            "disk a+web Alias",
            "disk -x A",
            "disk a/A A",
            "disk a",
            "disk a Foo",
            "disk z Original",
            "x y A\tB",
            "disk vr+nvenc VR",
            "disk vr+render=venus+nvenc+nvenc VR",
            "disk vr+render=venus+vr=192.168.1.42:9950 VR",
            "disk vr+render=venus+nvenc+vr=192.168.1.42:5900 VR",
            "disk vr+render=venus+nvenc+vr=8.8.8.8:9950 VR",
        ] {
            let text = format!("disk a Original\n{row}");
            assert!(parse(text.as_bytes()).is_err(), "{row}");
        }
        assert!(parse(&[0xff]).is_err());
        assert!(parse(&[b' '; MAX_BYTES]).is_ok());
        assert!(parse(&[b' '; MAX_BYTES + 1]).is_err());
        let max_rows: String = (0..MAX_ENTRIES)
            .map(|i| format!("img{i} app{i} App {i}\n"))
            .collect();
        assert_eq!(parse(max_rows.as_bytes()).unwrap().len(), MAX_ENTRIES);
        let mut exact_max = max_rows.into_bytes();
        exact_max.resize(MAX_BYTES, b' ');
        assert_eq!(parse(&exact_max).unwrap().len(), MAX_ENTRIES);
        exact_max.push(b' ');
        assert!(parse(&exact_max).is_err());
        let over_rows: String = (0..=MAX_ENTRIES)
            .map(|i| format!("img{i} app{i} App {i}\n"))
            .collect();
        assert!(parse(over_rows.as_bytes()).is_err());
    }

    #[test]
    fn nvenc_and_scoped_vr_grants_require_venus_and_never_leak_peer_ip_into_script() {
        let entries = parse(
            b"desktop steamvr+web+render=venus+nvenc+vr=192.168.1.42:9950:9951-9966 SteamVR\n\
              desktop vr_tcp+render=venus+nvenc+vr=192.168.1.42:9950 Offline VR\n",
        )
        .unwrap();
        assert!(entries[0].nvenc && entries[0].web);
        assert_eq!(
            entries[0].vr_grant,
            VrPeerGrant::new([192, 168, 1, 42], 9950, Ports::new(9951, 9966))
        );
        assert!(entries[0].script().contains("CRANOS_NVENC=1"));
        assert!(entries[0].script().contains("CRANOS_VR_PORT=9950"));
        assert!(entries[0].script().contains("CRANOS_VR_UDP_PORTS=9951-9966"));
        assert!(!entries[0].script().contains("192.168.1.42"));

        assert!(entries[1].nvenc && !entries[1].web);
        assert_eq!(
            entries[1].vr_grant,
            VrPeerGrant::new([192, 168, 1, 42], 9950, None)
        );
        assert!(entries[1].script().contains("CRANOS_VR_PORT=9950"));
        assert!(!entries[1].script().contains("CRANOS_VR_UDP_PORTS"));
    }

    #[test]
    fn direct_gpu_and_vcpus_grants_validate_bounds_and_export_env() {
        let home = "abcdef1234567890abcdef1234567890";
        let cfg = format!(
            "vrbs steam+web+ports=27015-27050+ram=6144+vcpus=6+render=direct+home={home}+vr=192.168.1.42:9950:50000-50063 Beat Saber Direct\n\
             vrbs steam+web+ram=6144+vcpus=6+render=venus+nvenc+home={home}+vr=192.168.1.42:9950 Beat Saber Venus\n"
        );
        let entries = parse(cfg.as_bytes()).unwrap();
        assert_eq!(entries[0].render, Some(Backend::DirectGpu));
        assert_eq!(entries[0].vcpus, 6);
        assert_eq!(entries[0].home, entries[1].home);
        assert!(!entries[0].nvenc);
        assert!(entries[0].script().contains("CRANOS_DIRECT_GPU=1"));
        assert!(entries[0].script().contains("CRANOS_HOME=1"));
        assert!(entries[0].script().contains("CRANOS_VR_PORT=9950"));
        assert!(entries[0].script().contains("CRANOS_VR_UDP_PORTS=50000-50063"));
        assert!(!entries[0].script().contains("192.168.1.42"));
        assert!(!entries[0].script().contains("CRANOS_VENUS=1"));

        assert_eq!(entries[1].render, Some(Backend::Venus));
        assert_eq!(entries[1].vcpus, 6);
        assert!(entries[1].script().contains("CRANOS_VENUS=1"));
        assert!(entries[1].script().contains("CRANOS_WL_DIRECT=1"));
        assert!(entries[1].script().contains("mount -n -t devpts"));
        assert!(entries[1].script().contains("CRANOS_HOME=1"));
        assert!(!entries[1].script().contains("CRANOS_DIRECT_GPU=1"));

        // Duplicate same image+program+render must still be rejected, and another installation cannot share home.
        assert!(
            parse(
                b"vrbs steam+render=direct Direct A\nvrbs steam+render=direct Direct B\n"
            )
            .is_err()
        );
        assert!(
            parse(
                format!(
                    "vrbs steam+render=direct+home={home} Steam Direct\n\
                     vrbs other+render=venus+home={home} Other Venus\n"
                )
                .as_bytes()
            )
            .is_err()
        );

        // Same-index and sibling-renderer saved-home conflict detection (Temporary skips this check).
        let other_home = "11111111111111111111111111111111";
        let mixed = parse(
            format!(
                "vrbs steam+render=direct+home={home} Steam Direct\n\
                 vrbs steam+render=venus+nvenc+home={home} Steam Venus\n\
                 desktop chrome+home={other_home} Chrome\n\
                 desktop calc Calc\n"
            )
            .as_bytes(),
        )
        .unwrap();
        assert!(saved_home_conflict(&mixed, 0, 0));
        assert!(saved_home_conflict(&mixed, 0, 1));
        assert!(saved_home_conflict(&mixed, 1, 0));
        assert!(!saved_home_conflict(&mixed, 0, 2));
        assert!(!saved_home_conflict(&mixed, 0, 3));
        assert!(saved_home_conflict(&mixed, 3, 3));
        assert!(saved_home_conflict(&[], 0, 0));

        for bad in [
            "disk a+vcpus=0 A",
            "disk a+vcpus=9 A",
            "disk a+vcpus=2+vcpus=4 A",
            "disk a+vcpus=abc A",
            "disk a+render=direct+nvenc A",
            "disk a+render=direct+render=venus A",
            "disk a+vrbus A",
            "disk a+render=venus+vrbus A",
            "disk a+render=venus+nvenc+vrbus+vrbus A",
            "disk a+render=venus+nvenc+vrbus+vr=192.168.1.42:9950 A",
        ] {
            assert!(parse(bad.as_bytes()).is_err(), "{bad}");
        }
    }

    #[test]
    fn vrbus_exports_env_without_guest_network_or_legacy_vr_port() {
        let entries =
            parse(b"vrbs steam+render=venus+nvenc+vrbus+ram=6144+vcpus=6 Beat Saber Bare-Metal\n")
                .unwrap();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].nvenc);
        assert!(entries[0].vrbus);
        assert!(!entries[0].web);
        assert!(entries[0].vr_grant.is_none());
        let script = entries[0].script();
        assert!(script.contains("CRANOS_VENUS=1"));
        assert!(script.contains("CRANOS_NVENC=1"));
        assert!(script.contains("CRANOS_VR_BUS=1"));
        assert!(!script.contains("CRANOS_WEB=1"));
        assert!(!script.contains("CRANOS_VR_PORT="));
    }

    #[test]
    fn clipboard_policy_grant_round_trips_and_rejects_duplicates() {
        use crate::clipboard::ClipboardPolicy;
        let entries = parse(
            b"venus chrome+web+clip=auto Chrome Auto\n\
              venus calc+clip=manual Calc Manual\n\
              venus notes Notes Default\n",
        )
        .unwrap();
        assert_eq!(entries[0].clipboard_policy, ClipboardPolicy::Auto);
        assert_eq!(entries[1].clipboard_policy, ClipboardPolicy::Manual);
        assert_eq!(entries[2].clipboard_policy, ClipboardPolicy::Manual);

        let updated = entries[2].clone().with_clipboard_policy(ClipboardPolicy::Auto);
        assert_eq!(updated.clipboard_policy, ClipboardPolicy::Auto);
        let serialized = format_catalog(&[entries[0].clone(), entries[1].clone(), updated]).unwrap();
        let reparsed = parse(serialized.as_bytes()).unwrap();
        assert_eq!(reparsed[0].clipboard_policy, ClipboardPolicy::Auto);
        assert_eq!(reparsed[1].clipboard_policy, ClipboardPolicy::Manual);
        assert_eq!(reparsed[2].clipboard_policy, ClipboardPolicy::Auto);

        for bad in [
            "venus a+clip=invalid A",
            "venus a+clip=auto+clip=manual A",
            "venus a+clip= A",
        ] {
            assert!(parse(bad.as_bytes()).is_err(), "{bad}");
        }
    }

    #[test]
    fn vrbus_and_legacy_vr_coexist_on_one_image_with_shared_home_mutex() {
        let home = "abcdef1234567890abcdef1234567890";
        let cfg = format!(
            "vrbs steam+web+ram=6144+vcpus=6+render=venus+nvenc+home={home}+vr=192.168.1.42:9950 Beat Saber Legacy\n\
             vrbs steam+web+ram=6144+vcpus=6+render=venus+nvenc+home={home}+vrbus Beat Saber Bare-Metal\n"
        );
        let entries = parse(cfg.as_bytes()).unwrap();
        assert_eq!(entries.len(), 2);
        assert!(!entries[0].vrbus && entries[0].vr_grant.is_some());
        assert!(entries[1].vrbus && entries[1].vr_grant.is_none());
        assert!(saved_home_conflict(&entries, 0, 1));
        assert!(
            parse(
                b"vrbs steam+render=venus+nvenc+vrbus First\n\
                  vrbs steam+render=venus+nvenc+vrbus Second\n"
            )
            .is_err()
        );
    }

    #[test]
    fn openvr_variants_share_home_with_mutex_and_export_runtime() {
        let home = "abcdef1234567890abcdef1234567890";
        let cfg = format!(
            "vrsteam steam+web+ram=6144+vcpus=6+render=venus+nvenc+vrbus+openvr=opencomposite+home={home} Steam VR (OpenXR)\n\
             vrsteam steam+web+ram=6144+vcpus=6+render=venus+nvenc+vrbus+openvr=steamvr+home={home} Steam VR (SteamVR)\n"
        );
        let entries = parse(cfg.as_bytes()).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].openvr, Some(OpenVrRuntime::OpenComposite));
        assert_eq!(entries[1].openvr, Some(OpenVrRuntime::SteamVr));
        assert!(entries[0].script().contains("export CRANVR_OPENVR=opencomposite\n"));
        assert!(entries[1].script().contains("export CRANVR_OPENVR=steamvr\n"));
        assert!(saved_home_conflict(&entries, 0, 1));
        for bad in [
            "vrsteam steam+openvr=steamvr NoVr",
            "vrsteam steam+render=venus+nvenc+openvr=steamvr NoTransport",
            "vrsteam steam+render=venus+nvenc+vrbus+openvr=bogus Bad",
            "vrsteam steam+render=venus+nvenc+vrbus+openvr=opencomposite+openvr=steamvr Dup",
            "vrsteam steam+render=venus+nvenc+vrbus+openvr=steamvr A\nvrsteam steam+render=venus+nvenc+vrbus+openvr=steamvr B\n",
        ] {
            assert!(parse(bad.as_bytes()).is_err(), "{bad}");
        }
    }

    #[test]
    fn vfs_ro_is_opt_in_and_rejects_write_or_duplicate_grants() {
        let entries = parse(b"fm ranger+vfs=ro Ranger\nplain calc Calc\n").unwrap();
        assert!(entries[0].vfs_ro);
        assert!(!entries[1].vfs_ro);
        assert!(entries[0].script().contains("test -f /mnt/etc/cran-vfs-ro-v1 || exit 79\n"));
        assert!(entries[0].script().contains("export CRANOS_VFS_RO=1\n"));
        assert!(!entries[1].script().contains("CRANOS_VFS_RO"));
        for bad in [
            "fm ranger+vfs=rw Ranger",
            "fm ranger+vfs=ro+vfs=ro Ranger",
            "fm ranger+vfs Ranger",
        ] {
            assert!(parse(bad.as_bytes()).is_err(), "{bad}");
        }
    }

    #[test]
    fn format_catalog_round_trips_all_capabilities_and_rejects_invalid_entries() {
        let home_a = crate::block_volume::Id::parse("abcdef1234567890abcdef1234567890").unwrap();
        let home_b = crate::block_volume::Id::parse("11223344556677889900aabbccddeeff").unwrap();
        let raw = format!(
            "venus chrome+web+audio+vfs=ro+ram=2048+vcpus=4+render=venus+home={h_a} Chrome\n\
             vrsteam steam+web+ports=27015-27050+ram=6144+vcpus=6+render=venus+nvenc+vrbus+openvr=opencomposite+home={h_b} Beat Saber VR\n\
             vrsteam steam+web+ram=6144+vcpus=6+render=venus+nvenc+vrbus+openvr=steamvr+home={h_b} SteamVR\n\
             tools calc+ram=512 Calculator\n",
            h_a = home_a.to_hex(),
            h_b = home_b.to_hex(),
        );
        let parsed = parse(raw.as_bytes()).unwrap();
        let formatted = format_catalog(&parsed).unwrap();
        assert_eq!(parse(formatted.as_bytes()).unwrap(), parsed);

        // Constructing an invalid entry (vrbus without nvenc) fails closed.
        assert!(
            Entry::new(
                "vr".into(),
                "steam".into(),
                "Bad VR".into(),
                true,
                false,
                false,
                None,
                Some(Backend::Venus),
                false,
                true,
                Some(OpenVrRuntime::OpenComposite),
                None,
                None,
                4096,
                4,
            )
            .is_err()
        );
        // Duplicate home across distinct installations fails in format_catalog.
        let mut conflict = parsed.clone();
        conflict[3].home = Some(home_a);
        assert!(format_catalog(&conflict).is_err());
    }

    #[test]
    fn a_share_group_writes_its_home_in_one_row() {
        let rows = "a one+share=work+home=dir:/vol0/homes/a A\n#group-home\na two+share=work B\nb two+share=work C\na three D\n";
        let mut entries = parse(rows.as_bytes()).unwrap();
        let homes = |entries: &[Entry]| entries.iter().map(|e| e.home_dir.clone()).collect::<Vec<_>>();
        let a = Some(String::from("/vol0/homes/a"));
        assert_eq!(homes(&entries), [a.clone(), a.clone(), None, None]);
        assert_eq!(format_catalog(&entries).unwrap(), rows);
        // A row without the line keeps its temporary home, as in the file of an older version.
        let old = rows.replace("#group-home\n", "");
        let entries_of_old = parse(old.as_bytes()).unwrap();
        assert_eq!(homes(&entries_of_old), [a.clone(), None, None, None]);
        assert_eq!(format_catalog(&entries_of_old).unwrap(), old);

        // Each row can change the home of its group.
        for (index, home) in [(1, Some("/vol0/homes/new")), (0, None), (0, Some("/vol0/homes/a"))] {
            let changed = entries[index].clone().with_home_dir(home.map(String::from)).unwrap();
            replace_entry(&mut entries, index, changed);
            let home = home.map(String::from);
            // The group has no common home after the second change.
            let other = if index == 0 && home.is_some() { None } else { home.clone() };
            assert_eq!(homes(&entries), [home, other, None, None]);
            assert_eq!(parse(format_catalog(&entries).unwrap().as_bytes()).unwrap(), entries);
        }
        let mut entries = parse(rows.as_bytes()).unwrap();
        // The other rows keep the home when the first row goes away.
        let mut rest = entries.clone();
        rest.remove(0);
        assert_eq!(homes(&parse(format_catalog(&rest).unwrap().as_bytes()).unwrap()), [a, None, None]);
        // An application that leaves the group cannot take the home with it.
        let alone = entries[1].clone().with_policy(true, Vec::new(), None).unwrap();
        replace_entry(&mut entries, 1, alone);
        assert!(format_catalog(&entries).is_err());

        for conflict in [
            "#group-home\na two+share=work B\n",
            "a one+share=work+home=dir:/h/a A\n#group-home\na two+share=play B\n",
            "a one+share=work+home=dir:/h/a A\n#group-home\na two+share=work+home=dir:/h/b B\n",
            "a one+home=dir:/h/a A\na two+home=dir:/h/a B\n",
            "a one+share=work+home=dir:/h/a A\na two+share=play+home=dir:/h/a B\n",
            "a one+share=work+home=dir:/h/a A\nb one+share=work+home=dir:/h/a B\n",
            "a one+home=dir:/h/a A\na two+share=work+home=dir:/h/a B\n",
        ] {
            assert!(parse(conflict.as_bytes()).is_err(), "{conflict}");
        }
        // A row with another home keeps it.
        let own = parse(b"a one+share=work+home=dir:/vol0/homes/a A\na two+share=work+home=dir:/vol0/homes/b B\n").unwrap();
        assert_eq!(own[1].home_dir.as_deref(), Some("/vol0/homes/b"));
        assert_eq!(parse(format_catalog(&own).unwrap().as_bytes()).unwrap(), own);
    }

    #[test]
    fn the_switch_for_the_memory_is_a_line_that_an_older_version_skips() {
        let rows = "pkg_notes notes Notes\n#keep-memory=off\npkg_mail mail+share=work+home=dir:/vol0/homes/a Mail\n\
                    #keep-memory=off\n#group-home\npkg_mail news+share=work News\npkg_gimp gimp GIMP\n";
        let entries = parse(rows.as_bytes()).unwrap();
        assert_eq!(keeps(&entries), [true, false, false, true]);
        assert_eq!(entries[2].home_dir, entries[1].home_dir);
        assert_eq!(format_catalog(&entries).unwrap(), rows);

        // An older version reads each row without an option that it does not know.
        let old: String = rows.lines().filter(|l| !l.starts_with("#keep")).map(|l| format!("{l}\n")).collect();
        assert_eq!(keeps(&parse(old.as_bytes()).unwrap()), [true; 4]);
        assert!(!format_entry(&entries[1]).contains("memory"));
    }

    fn keeps(entries: &[Entry]) -> Vec<bool> {
        entries.iter().map(|e| e.keep_memory).collect()
    }

    #[test]
    fn the_switch_for_the_memory_belongs_to_the_container() {
        let rows = "a one+share=work One\na two+share=work Two\na three Three\nb one+share=work Other image\n";
        let mut entries = parse(rows.as_bytes()).unwrap();
        let mut change = |index: usize, group: Option<&str>, keep: bool| {
            let row = entries[index].clone().with_policy(true, Vec::new(), group.map(String::from)).unwrap();
            replace_entry(&mut entries, index, row.with_keep_memory(keep));
            assert_eq!(parse(format_catalog(&entries).unwrap().as_bytes()).unwrap(), entries);
            keeps(&entries)
        };
        assert_eq!(change(1, Some("work"), false), [false, false, true, true]);
        // A program that comes into the container takes its switch. One that leaves it keeps its own.
        assert_eq!(change(2, Some("work"), true), [false, false, false, true]);
        assert_eq!(change(2, None, true), [false, false, true, true]);
        assert_eq!(change(0, Some("work"), true), [true, true, true, true]);
        assert_eq!(change(2, None, false), [true, true, false, true]);

        // The same holds for a new program.
        let new = |keep: bool| parse(b"a four+share=work Four\n").unwrap().remove(0).with_keep_memory(keep);
        let mut on = entries.clone();
        register_install(&mut on, new(true));
        assert_eq!(keeps(&on), [true, true, false, true, true]);
        add_entry(&mut entries, new(false));
        assert_eq!(keeps(&entries), [false, false, false, true, false]);
        entries.pop();
        add_entry(&mut entries, new(true));
        assert_eq!(keeps(&entries), [false, false, false, true, false]);
    }

    #[test]
    fn container_mounts_grants_and_share_policy_round_trip_and_validate() {
        let raw = b"vrsteam steam+web+mount=steamwin=/ntfs2/steamwin:cow+mount=media=/ntfs2/Media:ro+share=desktop+grants=off+ram=6144+vcpus=6 Steam VR\n";
        let entries = parse(raw).unwrap();
        assert_eq!(entries.len(), 1);
        assert!(!entries[0].allow_grants);
        assert_eq!(entries[0].share_group.as_deref(), Some("desktop"));
        assert_eq!(entries[0].mounts.len(), 2);
        assert_eq!(entries[0].mounts[0].alias, "steamwin");
        assert_eq!(entries[0].mounts[0].host_path, "/ntfs2/steamwin");
        assert_eq!(entries[0].mounts[0].mode, MountMode::CopyOnWrite);
        let script = entries[0].script_with_open_file(Some("/grants/7/Big Movie.mp4"));
        assert!(script.contains("export CRANOS_GRANTS=0\n"));
        assert!(script.contains("export CRANOS_MOUNTS=steamwin:cow,media:ro\n"));
        assert!(script.contains("export CRANOS_SHARE_GROUP=desktop\n"));
        assert!(script.contains("export CRANOS_OPEN_FILE='/grants/7/Big Movie.mp4'\n"));
        let formatted = format_catalog(&entries).unwrap();
        assert_eq!(parse(formatted.as_bytes()).unwrap(), entries);

        for bad in [
            "a b+mount=bad=/esp0/WIFI.DAT:ro Secret",
            "a b+mount=dup=/ntfs2/a:ro+mount=dup=/ntfs2/b:ro Dup",
            "a b+mount=../esc=/ntfs2/a:ro BadAlias",
            "a b+mount=ok=/ntfs2/../Windows:ro Traversal",
            "a b+share=BAD_UPPER BadShare",
            "a b+grants=bogus BadGrant",
        ] {
            assert!(parse(bad.as_bytes()).is_err(), "{bad}");
        }

        // Dynamic auto RAM and vCPU sizing is the default and round-trips cleanly.
        let auto_raw = b"venus chrome+web+render=venus+ram=auto+vcpus=auto Chrome Auto\n";
        let auto_entries = parse(auto_raw).unwrap();
        assert_eq!(auto_entries[0].memory_mib, 0);
        assert_eq!(auto_entries[0].vcpus, 0);
        let auto_fmt = format_catalog(&auto_entries).unwrap();
        assert!(!auto_fmt.contains("+ram="));
        assert!(!auto_fmt.contains("+vcpus="));
        assert_eq!(parse(auto_fmt.as_bytes()).unwrap(), auto_entries);
    }

    #[test]
    fn native_directory_home_round_trips_and_enforces_exclusivity() {
        let raw = b"venus chrome+web+render=venus+home=dir:/vol0/cranos/homes/chrome+mount=steamwin=/ntfs2/steamwin:rw Chrome Dir\n\
                    venus chrome+web+render=cpu+home=dir:/vol0/cranos/homes/chrome Chrome Dir CPU\n\
                    venus calc+home=dir:/ntfs2/cranos/homes/calc Calc Dir\n";
        let entries = parse(raw).unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].home, None);
        assert_eq!(entries[0].home_dir.as_deref(), Some("/vol0/cranos/homes/chrome"));
        assert!(entries[0].has_persistent_home());
        assert_eq!(entries[0].mounts[0].mode, MountMode::ReadWrite);
        assert!(entries.iter().all(Entry::writes_to_folders));
        let inside = parse(b"venus a A\nvenus b+mount=steam=/ntfs2/steam:ro B\nvenus c+mount=steam=/ntfs2/steam:rw C\n").unwrap();
        assert_eq!(inside.iter().map(Entry::writes_to_folders).collect::<Vec<_>>(), [false, false, true]);
        let script = entries[0].script();
        assert!(script.contains("export CRANOS_DIR_HOME=1\n"));
        assert!(!script.contains("export CRANOS_HOME=1\n"));
        assert!(script.contains("export CRANOS_MOUNTS=steamwin:rw\n"));
        assert!(saved_home_conflict(&entries, 0, 1));
        assert!(!saved_home_conflict(&entries, 0, 2));
        let formatted = format_catalog(&entries).unwrap();
        assert!(formatted.contains("+home=dir:/vol0/cranos/homes/chrome"));
        assert_eq!(parse(formatted.as_bytes()).unwrap(), entries);

        for bad in [
            "a b+home=dir:/vol0 RootDir",
            "a b+home=dir:/esp0/homes/a EspDir",
            "a b+home=dir:/ram/tmp RamDir",
            "a b+home=dir:/vol0/../etc TraversalDir",
            "a b+home=dir:/vol0/h/a+home=0123456789abcdef0123456789abcdef BothHomes",
        ] {
            assert!(parse(bad.as_bytes()).is_err(), "{bad}");
        }
    }
}
