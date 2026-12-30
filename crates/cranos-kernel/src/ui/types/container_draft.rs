use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::ui_discovered_label_capacity;
use cranos_runtime::ui_apps_drvhost_hotpath::write_discovered_label_into;

/// Editable draft for configuring an existing or newly discovered Linux container entry.
#[derive(Clone, Debug)]
pub struct ContainerEditorDraft {
    pub index: Option<usize>,
    pub image: String,
    pub program: String,
    pub label: String,
    pub memory_mib: usize,
    pub vcpus: usize,
    pub render: Option<cranos_runtime::render::Backend>,
    pub web: bool,
    pub audio: bool,
    pub vfs_ro: bool,
    pub allow_grants: bool,
    pub clipboard_policy: cranos_runtime::clipboard::ClipboardPolicy,
    pub mounts: Vec<cranos_runtime::vfs_bridge::ContainerMount>,
    pub share_group: Option<String>,
    pub nvenc: bool,
    pub vrbus: bool,
    pub openvr: Option<cranos_runtime::linux_app::OpenVrRuntime>,
    pub home: Option<cranos_runtime::block_volume::Id>,
    pub home_dir: Option<String>,
    pub extra: Option<cranos_runtime::guest_net::Ports>,
    pub vr_grant: Option<cranos_runtime::guest_net::VrPeerGrant>,
    pub keep_memory: bool,
}

impl ContainerEditorDraft {
    pub fn from_entry(index: usize, entry: &cranos_runtime::linux_app::Entry) -> Self {
        Self {
            index: Some(index),
            image: String::from(entry.image()),
            program: String::from(entry.program()),
            label: entry.label.clone(),
            memory_mib: entry.memory_mib,
            vcpus: entry.vcpus,
            render: entry.render,
            web: entry.web,
            audio: entry.audio,
            vfs_ro: entry.vfs_ro,
            allow_grants: entry.allow_grants,
            clipboard_policy: entry.clipboard_policy,
            mounts: entry.mounts.clone(),
            share_group: entry.share_group.clone(),
            nvenc: entry.nvenc,
            vrbus: entry.vrbus,
            openvr: entry.openvr,
            home: entry.home,
            home_dir: entry.home_dir.clone(),
            extra: entry.extra,
            vr_grant: entry.vr_grant,
            keep_memory: entry.keep_memory,
        }
    }

    pub fn new_discovered(
        image: String,
        program: String,
        has_venus: bool,
        has_audio: bool,
        has_vfs_ro: bool,
    ) -> Self {
        let mut label =
            String::with_capacity(ui_discovered_label_capacity(program.len(), image.len()));
        write_discovered_label_into(&mut label, &program, &image);
        let home_dir = cranos_runtime::home_volume::plan_ui_home_volumes(
            &crate::system_config::home_volume_candidates(),
        )
        .default_ext4_home_dir(&program);
        Self {
            index: None,
            image,
            program,
            label,
            memory_mib: 0,
            vcpus: 0,
            render: if has_venus {
                Some(cranos_runtime::render::Backend::Venus)
            } else {
                None
            },
            web: true,
            audio: has_audio,
            vfs_ro: has_vfs_ro,
            allow_grants: true,
            clipboard_policy: cranos_runtime::clipboard::ClipboardPolicy::Manual,
            mounts: Vec::new(),
            share_group: None,
            nvenc: false,
            vrbus: false,
            openvr: None,
            home: None,
            home_dir,
            extra: None,
            vr_grant: None,
            keep_memory: true,
        }
    }

    #[expect(clippy::wrong_self_convention)]
    pub fn into_entry(&self) -> Result<cranos_runtime::linux_app::Entry, &'static str> {
        cranos_runtime::linux_app::Entry::new(
            self.image.clone(),
            self.program.clone(),
            self.label.clone(),
            self.web,
            self.audio,
            self.vfs_ro,
            self.home,
            self.render,
            self.nvenc,
            self.vrbus,
            self.openvr,
            self.extra,
            self.vr_grant,
            self.memory_mib,
            self.vcpus,
        )?
        .with_policy(
            self.allow_grants,
            self.mounts.clone(),
            self.share_group.clone(),
        )?
        .with_clipboard_policy(self.clipboard_policy)
        .with_keep_memory(self.keep_memory)
        .with_home_dir(self.home_dir.clone())
    }
}
