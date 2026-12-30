use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{UiFingerprint, UiFingerprintHasher};

use super::super::types::ContainerEditorDraft;

pub(in crate::ui) fn fp_storage(st: &crate::system_config::StorageSnapshot) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(st.disks.len());
    for d in &st.disks {
        h.write_usize(d.disk_idx);
        h.write_str(&d.model);
        h.write_u64(u64::from(d.nsid));
        h.write_usize(d.sector_size);
        h.write_u64(d.size_mib);
        h.write_bytes(&[d.pci_loc.0, d.pci_loc.1, d.pci_loc.2]);
    }
    h.write_usize(st.volumes.len());
    for v in &st.volumes {
        h.write_str(&v.id_hex);
        h.write_str(v.kind);
        h.write_usize(v.disk_idx);
        h.write_opt_usize(v.gpt_part);
        h.write_opt_str(v.file_path.as_deref());
        h.write_str(&v.location);
        h.write_str(&v.short_name);
        h.write_u64(v.size_mib);
        h.write_bool(v.duplicate);
        h.write_usize(v.bound_apps.len());
        for app in &v.bound_apps {
            h.write_str(app);
        }
    }
    h.write_usize(st.discovered_images.len());
    for img in &st.discovered_images {
        h.write_str(&img.image);
        h.write_str(&img.path);
        h.write_u64(img.size_mib);
        h.write_bool(img.has_home);
        h.write_bool(img.has_audio);
        h.write_bool(img.has_vfs_ro);
        h.write_bool(img.has_venus_core);
        h.write_bool(img.has_vr_audio);
        h.write_usize(img.programs.len());
        for p in &img.programs {
            h.write_str(p);
        }
    }
    h.write_usize(st.writable_volumes.len());
    for w in &st.writable_volumes {
        h.write_str(&w.mount);
        h.write_str(&w.label);
        h.write_usize(w.disk_idx);
        h.write_usize(w.part_num);
        h.write_u64(w.free_bytes);
        h.write_u64(w.total_bytes);
        h.write_bool(w.is_esp);
    }
    h.write_opt_u64(st.esp_free_mib);
    h.write_opt_u64(st.esp_total_mib);
    h.write_opt_str(st.captures_root.as_deref());
    h.write_usize(st.shares.len());
    for sh in &st.shares {
        h.write_str(&sh.host_path);
        h.write_str(&sh.alias);
        h.write_u64(sh.mode as u64);
    }
    h.finish()
}

pub(in crate::ui) fn fp_container_editor(d: &ContainerEditorDraft) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_opt_usize(d.index);
    h.write_str(&d.image);
    h.write_str(&d.program);
    h.write_str(&d.label);
    h.write_usize(d.memory_mib);
    h.write_usize(d.vcpus);
    h.write_opt_u64(d.render.map(|r| r as u64));
    h.write_bool(d.web);
    h.write_bool(d.audio);
    h.write_bool(d.vfs_ro);
    h.write_bool(d.allow_grants);
    h.write_u64(d.clipboard_policy as u64);
    h.write_usize(d.mounts.len());
    for m in &d.mounts {
        h.write_str(&m.host_path);
        h.write_str(&m.alias);
        h.write_u64(m.mode as u64);
    }
    h.write_opt_str(d.share_group.as_deref());
    h.write_bool(d.nvenc);
    h.write_bool(d.vrbus);
    h.write_opt_u64(d.openvr.map(|r| r as u64));
    match d.home {
        Some(id) => {
            h.write_u64(1);
            let hex = id.to_hex_buf();
            h.write_bytes(&hex);
        }
        None => h.write_u64(0),
    }
    h.write_opt_str(d.home_dir.as_deref());
    h.write_bool(d.extra.is_some());
    h.write_bool(d.vr_grant.is_some());
    h.write_bool(d.keep_memory);
    h.finish()
}
