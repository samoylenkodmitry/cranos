use alloc::string::String;

use cranos_runtime::guest_kernel;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_mib_limit_err;

use super::super::super::services::{GRAPHICS_KERNEL_PATH, GUEST_TOOLS};
use super::super::installed_leases::{OpenHandoff, Session};

pub(super) struct GuestSizing {
    pub(super) is_gpu_heavy: bool,
    pub(super) guest_kernel: &'static str,
    pub(super) prior: (usize, u8),
    pub(super) common: bool,
    pub(super) guest_mem_mib: usize,
    pub(super) requested_vcpus: u8,
    pub(super) clone_mem: Option<cranos_runtime::linux_base::CloneMemoryLimit>,
    pub(super) disk_mib: usize,
    pub(super) is_zygote: bool,
    pub(super) is_group: bool,
    pub(super) saves: bool,
    pub(super) allow_app_snap: bool,
}

pub(super) fn resolve_open_path_arg<'a>(
    initial_grant_path: &'a Option<String>,
    handoff: &'a Option<&OpenHandoff>,
) -> Option<&'a str> {
    match (initial_grant_path, handoff) {
        (Some(p), _) => Some(p.as_str()),
        (None, Some(OpenHandoff::CopiedFile(rel, _))) => Some(rel.as_str()),
        (None, Some(OpenHandoff::Link(address))) => Some(address.as_str()),
        _ => None,
    }
}

pub(super) fn compute_guest_sizing(
    target: &cranos_runtime::linux_app::Entry,
    id: cranos_runtime::surface::Binding,
    handoff: Option<&OpenHandoff>,
    session: Session,
    is_gpu_heavy: bool,
    uses_own_kernel: bool,
) -> Result<GuestSizing, String> {
    let (_, arena_cap) = crate::mem::model_arena_cap_range();
    let avail_aps = crate::smp::guest_aps();
    let desired_vcpus = if target.vcpus == 0 && target.vrbus {
        // VR game containers (Wine + DXVK + OpenXR + NVENC) benefit directly from full SMP
        // concurrency (clamped to MAX_VM_VCPUS = 8 by auto_guest_resources).
        cranos_runtime::mp_table::MAX_VM_VCPUS as u8
    } else {
        target.vcpus as u8
    };
    let sized = cranos_runtime::frame_pool::auto_guest_resources(
        arena_cap,
        avail_aps,
        is_gpu_heavy,
        target.memory_mib,
        desired_vcpus,
    );
    let guest_kernel = if uses_own_kernel {
        guest_kernel::OWN
    } else {
        GRAPHICS_KERNEL_PATH
    };
    let prior = (sized.virtual_ram_mib, sized.vcpus);
    let layout = crate::tools::template_size();
    // Every new clone has the CPU topology and physical address map of the same system.
    let common = guest_kernel == guest_kernel::OWN && !GUEST_TOOLS.is_empty() && layout.1 >= 2;
    let (guest_mem_mib, requested_vcpus) = if common { layout } else { prior };
    let clone_mem = common.then(|| {
        cranos_runtime::linux_base::resolve_clone_memory_limit(target.memory_mib, guest_mem_mib)
    });
    let disk_mib = if let Some(OpenHandoff::CopiedFile(_, bytes)) = handoff {
        if bytes.len() > cranos_runtime::intent::MAX_INTENT_FILE_BYTES {
            return Err(format_mib_limit_err(
                "open file exceeds ",
                cranos_runtime::intent::MAX_INTENT_FILE_BYTES >> 20,
                " MiB container handoff limit",
            ));
        }
        (bytes.len() >> 20).saturating_add(4).clamp(8, 72)
    } else {
        8
    };
    let is_zygote = target.program() == "zygote";
    let is_group = is_zygote && crate::zygote_bridge::has_own_programs(id);
    let saves = !is_zygote || is_group;
    // Mount grants can change between launches. A Temporary start of a program with a saved home never
    // replaces the saved state and leaves no copy. The memory of a program with the switch off never
    // becomes a copy. A copy of one processor has no table of the programs of a group.
    let allow_app_snap = matches!(session, Session::Saved | Session::NextTemporary)
        && target.mounts.is_empty()
        && target.keep_memory
        && (!is_zygote || is_group && requested_vcpus >= 2);
    Ok(GuestSizing {
        is_gpu_heavy,
        guest_kernel,
        prior,
        common,
        guest_mem_mib,
        requested_vcpus,
        clone_mem,
        disk_mib,
        is_zygote,
        is_group,
        saves,
        allow_app_snap,
    })
}
