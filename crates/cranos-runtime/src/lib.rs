#![no_std]
extern crate alloc;
pub mod acpi_events;
pub mod acpi_fields;
pub mod acpi_sleep;
pub mod ap_service;
pub mod app_catalog_policy;
pub mod app_config_bridge_hotpath;
pub mod app_model;
pub mod app_watchdog_policy;
pub mod application;
pub mod audio;
pub mod audio_router;
pub mod backdrop_effect;
pub mod bar1_console;
pub mod battery;
pub mod battery_power_policy;
pub mod block_volume;
pub mod bluetooth_device_policy;
pub mod boot_budget;
pub mod boot_driver_guard;
pub mod boot_profile;
pub mod brightness;
pub mod build_graph;
pub mod builder;
pub mod builder_volumes;
pub mod capability_broker;
pub mod capture_pipeline;
pub mod capture_storage;
pub mod card_link;
pub mod card_queue;
pub mod cargo_graph;
pub mod cargo_pipeline;
pub mod clipboard;
pub mod clock_rate;
pub mod close_wait;
pub mod color_management_policy;
pub mod compiler_differential;
pub mod compose_shell_files_hotpath;
pub mod compositor;
pub mod config_backup_policy;
pub mod container_mount_policy;
pub mod container_net_firewall;
pub mod container_shaders;
pub mod controller_input_policy;
pub mod core_idle;
pub mod cow_in_flight;
pub mod cow_snapshot_pool;
pub mod cpu_topology_policy;
pub mod crandesk_wire;
pub mod cranos_abi;
pub mod cranscript;
pub mod ddc_bootstrap;
pub mod desktop_host_openai_hotpath;
pub mod desktop_look;
pub mod desktop_services_hotpath;
pub mod dev_acceptance;
pub mod dev_loop;
pub mod disk_look;
pub mod disk_space;
pub mod display_text_policy;
pub mod display_topology;
pub mod dnd_transfer_policy;
pub mod dock;
pub mod document;
pub mod driver_sdk;
pub mod driver_service;
pub mod elf;
pub mod elf_archive;
pub mod elf_link;
pub mod elf_loader_policy;
pub mod ended_program;
pub mod energy;
pub mod entropy;
pub mod expert_cache;
pub mod fb_kvm_stream_hotpath;
pub mod file_ops;
pub mod files;
pub mod flight_recorder;
pub mod focus_contract;
pub mod frame_pacer;
pub mod frame_pool;
pub mod fs_hotpath;
pub mod futex;
pub mod generated_app;
pub mod global_timer_owner;
pub mod gpu_audio_session_hotpath;
#[forbid(unsafe_code)]
pub mod gpu_driver_sdk;
pub mod gpu_fault_recovery;
pub mod gpu_hal_arch;
pub mod gpu_protocol;
pub mod gpu_queue_arbiter;
pub mod gpu_service;
pub mod gpu_startup_policy;
pub mod gpu_vas;
pub mod gpu_vas_domain;
pub mod guest;
pub mod guest_acpi;
pub mod guest_apics;
pub mod guest_bell;
pub mod guest_eth;
pub mod guest_kernel;
pub mod guest_keyboard;
pub mod guest_mem;
pub mod guest_memory;
pub mod guest_memory_wait;
pub mod guest_net;
pub mod guest_request;
pub mod guest_room;
pub mod guest_start;
pub mod guest_talk;
pub mod guest_tcp;
pub mod guest_tools;
pub mod guest_user;
pub mod hda_xhci_hotpath;
pub mod health;
pub mod hid_mouse;
pub mod home_mark;
pub mod home_volume;
pub mod host_desktop;
pub mod host_nvenc;
pub mod hotkeys;
pub mod http_wire;
pub mod idle;
pub mod image_lease;
pub mod input_device_policy;
pub mod installer;
pub mod intent;
pub mod interactive;
pub mod io_qos_scheduler;
pub mod ioapic;
pub mod iommu_domain;
pub mod kept_close;
pub mod kept_memory;
pub mod kernel_60hz_livewin_gpu_hotpath;
pub mod kernel_60hz_pass3_compose_vr_livewin_hotpath;
pub mod kernel_60hz_pass4_ui_clone_hotpath;
pub mod kernel_adb_ui_openai_snap_hotpath;
pub mod kernel_app_reg_launch_zim_dev_hotpath;
pub mod kernel_apps_bridge_hotpath;
pub mod kernel_audio_acpi_native_hotpath;
pub mod kernel_aux_hotpath;
pub mod kernel_boot_s3_search_hotpath;
pub mod kernel_bridge_winagent_net_hotpath;
pub mod kernel_cfg_winbase_hotpath;
pub mod kernel_client_tasks_tray_hotpath;
pub mod kernel_comp_fb_nvgpu_vr_hotpath;
pub mod kernel_compose_vfs_nvqwen_hotpath;
pub mod kernel_compose_vr_livewin_wgpu_pass2_hotpath;
pub mod kernel_core_loop_hotpath;
pub mod kernel_core_npt_fat32_hotpath;
pub mod kernel_cranpose_clip_search_hotpath;
pub mod kernel_desk_winhost_llmsess_hotpath;
pub mod kernel_desktop_reg_wififw_hotpath;
pub mod kernel_dock_native_vr_storage_pass2_hotpath;
pub mod kernel_driver_build_intents_hotpath;
pub mod kernel_fb_comp_vram_dbridge_hotpath;
pub mod kernel_fs_xhci_wgpu_dflash_pass2_hotpath;
pub mod kernel_gpu_vulkan_livewin_hotpath;
pub mod kernel_gpubridge_shell_files_drv_bld_hotpath;
pub mod kernel_guest;
pub mod kernel_hda_i2c_pci_boot_hotpath;
pub mod kernel_hw_nv3d_netcli_hda_hotpath;
pub mod kernel_io_drivers_hotpath;
pub mod kernel_io_fs_xhci_ax200_hotpath;
pub mod kernel_io_pass2_fs_hda_uefi_hotpath;
pub mod kernel_iommu_s3_handoff_hotpath;
pub mod kernel_json_worker_fileops_vr_tasks_hotpath;
pub mod kernel_lib_npt_pass2_hotpath;
pub mod kernel_lib_spine_hotpath;
pub mod kernel_llm_loader_audio_idt_hotpath;
pub mod kernel_mmio_snap_tls_hotpath;
pub mod kernel_naga_net_input_pal_hotpath;
pub mod kernel_net_process_hotpath;
pub mod kernel_nvexec_net_fat32_vfs_hotpath;
pub mod kernel_pass3_build_drv_vr_dock_audio_hotpath;
pub mod kernel_pass3_drv_script_tools_cfg_hotpath;
pub mod kernel_pass3_net_snap_nvexec_ext4_hotpath;
pub mod kernel_pass3_svm_uefi_hw_hotpath;
pub mod kernel_pass3_vfs_npt_fs_hotpath;
pub mod kernel_pass4_reg_inst_zim_host_hotpath;
pub mod kernel_policy_endpoints_hotpath;
pub mod kernel_policy_sdk_arbiter_hotpath;
pub mod kernel_policy_tail_hotpath;
pub mod kernel_prep_bulk_worker_tls_hotpath;
pub mod kernel_queues_rpc_svc_hotpath;
pub mod kernel_services_hotpath;
pub mod kernel_session_docs_hotpath;
pub mod kernel_storage_nvme_zim_elf_hotpath;
pub mod kernel_submod_snap_mmio_blk_hotpath;
pub mod kernel_subsys_iommu_zygote_vr_hotpath;
pub mod kernel_svm_smp_uefi_hotpath;
pub mod kernel_svm_uefi_mmio_pass2_hotpath;
pub mod kernel_svmuefi_syscfg_policies_hotpath;
pub mod kernel_system_ui_vr_host_hotpath;
pub mod kernel_sysui_fs_intents_hotpath;
pub mod kernel_tail_13mod_hotpath;
pub mod kernel_tail_apps_pol_hotpath;
pub mod kernel_tools_cranscript_snaphost_hotpath;
pub mod kernel_tools_devloop_zim_hotpath;
pub mod kernel_ui_compose_shell_files_hotpath;
pub mod kernel_ui_registry_launcher_hotpath;
pub mod kernel_ui_sys_appviews_crandesk_hotpath;
pub mod kernel_vr_drv_build_desk_hotpath;
pub mod kernel_wifi_pci_naga_tls_hotpath;
pub mod kernel_wregs_gsp_nvbg_vrb_hotpath;
pub mod kernel_zim_config_hotpath;
pub mod keyboard;
pub mod lan_discovery_policy;
pub mod last_save;
pub mod ld_userdrv_zygote_hotpath;
pub mod lifecycle;
pub mod linux_app;
pub mod linux_base;
pub mod live_surface_batch;
pub mod llm_agent_sandbox;
pub mod llm_runtime_policy;
pub mod llm_worker;
pub mod lock;
pub mod maintenance_sched_policy;
#[cfg(all(
    any(
        target_os = "zkvm",
        all(target_os = "hermit", target_vendor = "cranos")
    ),
    feature = "math-shims"
))]
mod math;
pub mod measured_boot_policy;
pub mod media_codec_arbiter;
pub mod media_session_policy;
pub mod memory_check;
pub mod memory_pressure_policy;
pub mod model_arena_reclaim;
pub mod model_load;
pub mod mp_table;
pub mod native_llvm_shader_provenance;
pub mod net_driver_sdk;
pub mod net_iface;
pub mod net_irq;
pub mod net_route_policy;
pub mod net_tasks;
pub mod notices;
pub mod notification_dnd_policy;
pub mod npt_plan;
pub mod nvenc_bridge;
pub mod nvgpu_host_hotpath;
pub mod nvme_health_policy;
pub mod nvme_recovery;
pub mod old_memory;
pub mod openai_sse;
pub mod opened_files;
pub mod package_update_policy;
pub mod packed_chunk;
pub mod page_change;
pub mod page_copies;
pub mod pci_passthrough;
pub mod perf_profiler_policy;
pub mod personal_volume;
pub mod pit;
pub mod pkg_shared_homes;
pub mod power_policy;
pub mod prepare;
pub mod print_spool_policy;
pub mod proc_macro_sandbox;
pub mod process;
pub mod program_note;
pub mod program_types;
pub mod pv_vulkan_vsock;
pub mod quad_compositor;
pub mod read_blocks;
pub mod read_later;
pub mod registry;
pub mod remote_access_policy;
pub mod render;
pub mod resource_quota;
pub mod ring3_services;
pub mod ring3_shader_compiler;
pub mod ring3_vmm;
pub mod s3_device_policy;
pub mod saved_apps;
pub mod scheduler;
pub mod screen_share_portal;
pub mod sealed;
pub mod secret_vault_policy;
pub mod serial_fifo;
pub mod service;
pub mod service_ipc;
pub mod service_ipc_client;
pub mod service_log;
pub mod service_supervisor;
pub mod session_end;
pub mod session_idle_policy;
pub mod shader_handles;
pub mod shader_pack_store;
pub mod silence;
pub mod sleeping_linux;
pub mod snapshot_retention_policy;
pub mod snapshot_store_init;
pub mod sntp;
pub mod source_store;
pub mod sparse_ram_disk;
pub mod start_reads;
pub mod start_record;
pub mod stbridge_vfs_iommu_hotpath;
pub mod stick;
pub mod sticks;
pub mod storage_cache;
pub mod storage_driver_sdk;
pub mod storage_fs_hotpath;
pub mod storage_rpc;
pub mod storage_service;
pub mod storage_vfs_hotpath;
pub mod store_keys;
pub mod surface;
pub mod svm_msrpm;
pub mod svm_xstate;
pub mod system_config;
pub mod system_tray;
pub mod tasks;
pub mod tcp;
pub mod text_edit;
pub mod time_sync_policy;
pub mod time_zone;
pub mod tool_completion;
pub mod tool_json_hotpath;
pub mod toolchain;
#[forbid(unsafe_code)]
pub mod toolchain_bootstrap;
pub mod tools_script_mload_hotpath;
pub mod touchpad;
pub mod trash_retention_policy;
pub mod uefi_mmio;
pub mod ui_apps_drvhost_hotpath;
pub mod ui_frame_hotpath;
pub mod unified_vfs;
pub mod unix_clock;
pub mod unsaved_files;
pub mod update_acceptance;
pub mod url_scheme_router;
pub mod usb_adb;
pub mod usb_device_policy;
pub mod usb_generic;
pub mod usb_hub;
pub mod usb_ipv6;
pub mod usb_ncm;
pub mod usb_serial;
pub mod usb_storage;
pub mod usb_uvc;
pub mod user_message;
pub mod vcpu_sched;
pub mod venus_bridge;
pub mod vfs_bridge;
pub mod video_meter;
pub mod virtio_balloon;
pub mod virtio_blk;
pub mod virtual_e1000;
pub mod virtual_nvme;
pub mod virtual_pci;
pub mod virtual_xhci;
pub mod vlapic;
pub mod vm_snapshot;
pub mod vmm_guest_profiles;
pub mod volume_health_policy;
pub mod volume_identity;
pub mod volume_path;
pub mod vr_bus;
pub mod vr_host_hotpath;
pub mod vr_livewin_gpucomp_hotpath;
pub mod vr_presentation;
pub mod vr_spatial_workspace;
pub mod vr_stream_policy;
pub mod vram_layout;
pub mod vtx_ap_handback_wait_hiber_gate;
pub mod vtx_async_wl_warm_vk_idle_ap_gate;
pub mod vtx_autonomous_loop_updates_tray;
pub mod vtx_bootstrap_driver_sandbox;
pub mod vtx_cpuid;
pub mod vtx_devices;
pub mod vtx_direct_blk_eject_glx_gpuidle_gate;
pub mod vtx_ept;
pub mod vtx_fs_pool;
pub mod vtx_gpu_shared_arbiter_capture;
pub mod vtx_gpu_snap;
pub mod vtx_halted_sleep_start_pages_gate;
pub mod vtx_host_services;
pub mod vtx_idle_power_warm_display_gate;
pub mod vtx_input;
pub mod vtx_ipc_build_budget;
pub mod vtx_linux_zygote;
pub mod vtx_live_sleep_zerocopy_autoprep_gate;
pub mod vtx_media_balloon;
pub mod vtx_mmio;
pub mod vtx_multidisplay_vfs_bootgate;
pub mod vtx_multiwindow_clipboard_intent_audio;
pub mod vtx_net_fb;
pub mod vtx_ovmf_platform;
pub mod vtx_ovmf_zygote;
pub mod vtx_pci_smp_linux;
pub mod vtx_rcu_wait_cache_wake_gate;
pub mod vtx_readahead_hint_driver_warmup_gate;
pub mod vtx_smp;
pub mod vtx_smp_huge;
pub mod vtx_snd_mp;
pub mod vtx_uefi_ovmf;
pub mod vtx_venus_v2_nested;
pub mod vtx_virtio;
pub mod vtx_virtio_dual_os;
pub mod vtx_vkinit_cmdline_id_multiprotocol_gate;
pub mod vtx_vr_zygote_dual_workload;
pub mod vtx_vtd_pci_lifecycle;
pub mod vtx_zygote;
pub mod vulkan;
#[forbid(unsafe_code)]
pub mod warm_handoff;
pub mod warm_handoff_quiesce;
pub mod wgpu_batch;
pub mod wgsl_pipeline;
pub mod wifi;
pub mod win_agent_proto;
pub mod win_lifecycle;
pub mod win_platform;
pub mod win_snapshot;
pub mod window_protocol_v2;
pub mod windows_container;
pub mod windows_disk;
pub mod work_state;
pub mod worker;
pub mod workspace_window_policy;
pub mod write_queue;
pub mod xapian_hwid_hotpath;
pub mod xhci_init;
pub mod xhci_quirks;
pub mod zim_core;
pub mod zone_search;
pub mod zygote;

/// The caller must deliver the completed effects even when continuation is impossible.
pub fn continuation_fits(capacity: usize, used: usize, result: usize) -> bool {
    const REPLY_RESERVE: usize = 48;
    capacity
        .checked_sub(used)
        .and_then(|n| n.checked_sub(result))
        .is_some_and(|n| n >= REPLY_RESERVE)
}

/// Firmware preload takes precedence. Refuse stale paths, ambiguous names and
/// truncated config files rather than silently loading another model.
#[derive(Debug, PartialEq, Eq)]
pub enum BootModel {
    Manual,
    Preloaded,
    Discovered(usize),
}

pub fn boot_model(
    preloaded: bool,
    config: Option<&[u8]>,
    paths: impl Iterator<Item = impl AsRef<str>>,
) -> Result<BootModel, &'static str> {
    match boot_profile::resolve_boot_config(preloaded, config, paths)? {
        boot_profile::BootModelPlan::Manual => Ok(BootModel::Manual),
        boot_profile::BootModelPlan::Preloaded(_) => Ok(BootModel::Preloaded),
        boot_profile::BootModelPlan::Discovered { index, .. } => Ok(BootModel::Discovered(index)),
    }
}

/// Place both F16 banks after the GGUF and below a running guest's reservation.
/// The range is in bytes relative to the page-aligned model arena.
/// When weights occupy the arena, start on a 2 MiB boundary so an IOMMU
/// [`iommu_domain::ReadWindow`] over weights never shares a 2 MiB page with dense KV.
pub fn dense_kv_range(
    weights: usize,
    elements: usize,
    capacity: usize,
    guest_bytes: usize,
) -> Option<core::ops::Range<usize>> {
    let align = if weights > 0 {
        iommu_domain::PAGE_SIZE_2M
    } else {
        4096
    };
    let start = weights.checked_next_multiple_of(align)?;
    let bytes = elements.checked_mul(core::mem::size_of::<u16>())?;
    let end = start.checked_add(bytes)?;
    (bytes > 0 && bytes <= isize::MAX as usize && end <= capacity.checked_sub(guest_bytes)?)
        .then_some(start..end)
}

/// The BSP polls a suspended job once per desktop iteration. A checkpoint
/// always returns Pending exactly once, including when polled immediately.
pub async fn checkpoint() {
    let mut suspended = false;
    core::future::poll_fn(move |cx| {
        if suspended {
            core::task::Poll::Ready(())
        } else {
            suspended = true;
            cx.waker().wake_by_ref();
            core::task::Poll::Pending
        }
    })
    .await
}

/// For synchronous callers of the same guest engine. Each Pending is a point
/// where the guest has already restored the host's CPU state.
pub fn drive<T>(
    job: impl core::future::Future<Output = T>,
    mut service: impl FnMut() -> Result<(), T>,
) -> T {
    let mut job = core::pin::pin!(job);
    let mut cx = core::task::Context::from_waker(core::task::Waker::noop());
    loop {
        if let core::task::Poll::Ready(result) = job.as_mut().poll(&mut cx) {
            return result;
        }
        if let Err(cancelled) = service() {
            return cancelled;
        }
    }
}
