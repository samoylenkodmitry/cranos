use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_joined_3;

use super::super::linux_launch::run_installed_with_handoff;

/// Boots a warm Shared Container Host VM for `share_group` running `/mnt/cranos_zygote`
/// so apps configured with `+share=<group>` spawn via Linux CoW `fork()` in `<50 ms`.
pub async fn run_zygote_group_vm(
    group: &str,
    image: &str,
    use_venus: bool,
    use_web: bool,
    id: cranos_runtime::surface::Binding,
) -> Result<(), String> {
    let entry = cranos_runtime::linux_app::Entry::new(
        String::from(image),
        String::from("zygote"),
        format_joined_3("Shared: ", group, ""),
        use_web,
        false,
        false,
        None,
        if use_venus {
            Some(cranos_runtime::render::Backend::Venus)
        } else {
            None
        },
        false,
        false,
        None,
        None,
        None,
        0, // dynamic auto RAM
        0, // dynamic auto vCPUs
    )
    .and_then(|e| e.with_policy(true, Vec::new(), Some(String::from(group))))
    .map_err(String::from)?;
    let host_caps = cranos_runtime::zygote::ZygoteHostCaps::from_entry(&entry);
    let _guard =
        crate::zygote_bridge::register_group_vm(group, image, id, host_caps, false, false)?;
    run_installed_with_handoff(&entry, id, None).await
}
