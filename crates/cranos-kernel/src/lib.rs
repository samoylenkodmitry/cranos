#![no_main]

extern crate alloc;

mod acpi;
mod adb;
mod ahci;
mod app_catalog_policy;
mod app_installer;
mod app_registry;
mod app_views;
mod app_watchdog_policy;
mod app_window;
mod applications;
mod audio;
mod audio_router_status;
mod battery;
mod battery_power_policy;
mod blk_channel;
mod block;
mod bluetooth_device_policy;
mod boot_budget;
mod boot_driver_guard;
mod boot_slots;
mod boot_trace;
mod brightness;
mod build_graph;
mod build_job;
mod build_service;
mod builder_volumes;
mod buttons;
mod capability_broker;
mod capture_pipeline;
mod card_test;
mod chunk_reader;
mod chunk_writer;
mod clipboard;
mod color_management_policy;
mod compiled_shaders;
mod compiler_differential;
mod compose_rt;
mod config_backup_policy;
mod container_mount_policy;
mod container_net_firewall;
mod controller_input_policy;
mod core_tls;
mod cow_snapshot_pool;
mod cpu;
mod cpu_topology_policy;
mod crandesk_app;
mod crangram_app;
mod cranpose_host;
mod cranpose_platform;
pub mod cranpose_services_host;
mod cranscript;
mod cranvr_ui;
mod crash_log;
mod ddc_bootstrap;
#[cfg(feature = "desktop-demo")]
mod demo_host;
mod desktop;
mod desktop_apps;
mod desktop_bridge;
mod dev_acceptance;
mod dev_loop;
mod disk_look;
mod disk_space;
mod display_text_policy;
mod display_topology;
mod dnd_transfer_policy;
mod dock_ui;
mod documents;
mod driver_host;
mod driver_service;
mod elf_loader;
mod elf_loader_policy;
mod elf_store;
pub mod embedded_apps;
mod ended_programs;
mod exfat;
mod ext4;
mod fat32;
mod fb;
mod fields;
mod file_claim;
mod file_ops;
mod files_ui;
mod flight_recorder;
mod forensics;
mod frame_pacer;
mod gdt;
mod gpu_bridge;
mod gpu_compositor;
mod gpu_driver_sdk;
mod gpu_fault_recovery;
mod gpu_hal;
mod gpu_queue_arbiter;
mod gpu_status;
mod gpu_vas_host;
mod gsp_autostart;
mod guest_clock;
mod guest_requests;
mod guest_room;
mod guest_volume;
mod hda;
mod home_mark;
mod hw_watchdog;
mod hwids;
mod i2c_hid;
mod idt;
mod input;
mod input_device_policy;
mod intents;
mod interactive;
mod io_qos_scheduler;
mod iommu;
mod iso9660;
mod kept_cards;
mod keyboard;
mod kvm;
mod lan_discovery_policy;
mod last_save;
mod launcher;
mod links;
mod live_window;
mod llm_agent_sandbox;
mod llm_runtime_policy;
mod llm_session;
mod llm_worker;
mod local_time;
mod lock_screen;
mod maintenance_sched_policy;
mod measured_boot_policy;
mod media_codec_arbiter;
mod media_session_policy;
mod mem;
mod memory_check;
mod memory_pressure_policy;
mod model_loader;
mod model_stream;
mod native;
mod net;
mod net_driver_sdk;
mod net_route_policy;
mod net_tasks;
mod notices;
mod notification_dnd_policy;
mod npt;
mod ntfs;
mod nvgpu;
mod nvgpu_3d;
mod nvgpu_card;
mod nvgpu_dflash2;
mod nvgpu_exec;
mod nvgpu_llm;
mod nvgpu_qwen4;
mod nvgpu_qwen4_cache;
mod nvgpu_ui;
pub(crate) use cranos_nv::{
    kernels as nvgpu_kernels, qwen4_b_kernels as nvgpu_qwen4_b_kernels,
    qwen4_v2_kernels as nvgpu_qwen4_v2_kernels, shaders_3d as nvgpu_3d_shaders,
    ui_kernels as nvgpu_ui_kernels,
};
mod nvme;
mod nvme_health_policy;
mod old_memory;
mod open_wait;
mod openai;
mod opened_files;
mod own_core;
mod package_update_policy;
mod pal;
mod pass_time;
mod pci;
mod pci_passthrough;
mod perf_profiler_policy;
mod persist;
mod power;
mod prepare;
mod print_spool_policy;
mod private_volume;
mod proc_macro_sandbox;
mod process;
mod program_icons;
mod ps2;
mod read_later;
mod remote_access_policy;
mod remote_window;
#[cfg(feature = "wgpu-custom")]
mod render_bench;
mod resource_quota;
mod ring0;
mod ring3_core_services;
mod ring3_ui_host;
mod ring3_vmm;
mod s3_device_policy;
mod s3_sleep;
mod sandbox;
mod screen_share_portal;
mod search_index;
mod secret_vault_policy;
mod serial;
mod service_supervisor;
mod services;
mod session_end;
mod session_idle_policy;
mod shader_compiler_ring3;
mod shader_pack_store;
mod shell_ui;
mod smp;
mod smp_selftest;
mod snapshot_retention_policy;
mod spare_work;
mod start_reads;
mod startup;
mod sticks;
mod storage_bridge;
mod storage_driver_sdk;
mod store_key;
mod svm;
mod svm_mmio;
mod svm_smp;
mod svm_uefi;
mod sync;
mod system_config;
mod system_tray;
mod system_ui;
mod tasks;
mod time_sync_policy;
mod tls;
mod toolchain;
mod toolchain_bootstrap;
mod tools;
mod tools_look;
mod trash_retention_policy;
mod triage_look;
mod ui;
mod ui_kit;
mod unsaved_files;
mod url_scheme_router;
mod usb_device_policy;
mod usb_serial;
mod vfs_ro;
mod virtio_gpu;
mod vm_snapshot_host;
mod vm_snapshot_store;
mod vmm_profiles;
mod volume_health_status;
mod vr_bench;
mod vr_captures;
mod vr_games;
mod vr_host;
mod vr_menu;
mod vr_runtime;
mod vr_spatial_workspace;
mod vr_stream_policy;
mod vram_arbiter;
mod vtx;
mod vulkan_host;
pub mod warm_handoff;
mod warm_handoff_quiesce;
mod web;
#[cfg(feature = "wgpu-custom")]
mod wgpu_custom;
#[cfg(feature = "wgpu-custom")]
mod wgpu_host;
mod wifi;
mod win_agent_host;
mod work_state;
mod worker;
mod workspace_window_policy;
mod xapian;
mod xhci;
mod zim;
mod zygote_bridge;

use core::arch::asm;

use cranos_boot_info::{BOOT_INFO_MAGIC, BootInfo};

use crate::cranpose_host::CranposeHost;

pub(crate) const VERSION: &str = concat!(
    env!("CARGO_PKG_VERSION_MAJOR"),
    ".",
    env!("CARGO_PKG_VERSION_MINOR")
);
pub(crate) const RELEASE: &str = concat!(
    "CranOS v",
    env!("CARGO_PKG_VERSION_MAJOR"),
    ".",
    env!("CARGO_PKG_VERSION_MINOR")
);

/// Generic entrypoint allowing an external Cranpose application crate to boot
/// directly on bare-metal CranOS without linking into the desktop shell crate.
pub struct ExternalApp {
    pub name: &'static str,
    pub fonts: &'static [&'static [u8]],
    pub shader_pack: Option<&'static [u8]>,
    pub prefer_gpu: bool,
    pub content: fn(),
}

/// Boots the CranOS bare-metal kernel, optionally running `external_app` fullscreen
/// through Cranpose's native `AppShell` (`CranposeWgpuHost` on supported GPU, or CPU `CranposeHost`).
pub fn boot(boot_info_ptr: u64, external_app: Option<ExternalApp>) -> ! {
    kernel_main(
        boot_info_ptr,
        external_app,
        boot_trace::Trace::new(0, 0, 0),
        false,
        None,
    )
}

/// Entry from the standard loader. Legacy launchers still use `boot`.
pub fn boot_desktop(
    boot_info_ptr: u64,
    tag: u64,
    loader: u64,
    exit: u64,
    roots: Option<[u8; 8]>,
) -> ! {
    kernel_main(
        boot_info_ptr,
        None,
        boot_trace::Trace::new(tag, loader, exit),
        tag == cranos_boot_info::timing::TIMING_V2,
        roots,
    )
}

mod desktop_host;
mod desktop_llm;
mod desktop_loop;
mod desktop_nav;
mod desktop_selftest;
use desktop_host::*;
use desktop_llm::*;

fn kernel_main(
    boot_info_ptr: u64,
    external_app: Option<ExternalApp>,
    mut trace: boot_trace::Trace,
    has_update: bool,
    roots: Option<[u8; 8]>,
) -> ! {
    gdt::init();
    core_tls::init_bsp();
    idt::init();

    serial::init();
    kprintln!("\n======================================================");
    kprintln!("  {RELEASE} — Bare-Metal Desktop, RTX 2070 LLM+UI & Kiwix");
    kprintln!("======================================================");

    let boot_info = unsafe { &*(boot_info_ptr as *const BootInfo) };
    if boot_info.magic != BOOT_INFO_MAGIC {
        kprintln!("FATAL: invalid BootInfo magic: {:#x}", boot_info.magic);
        loop {
            unsafe { asm!("cli; hlt") };
        }
    }

    warm_handoff::snapshot_boot_info(boot_info_ptr, has_update);

    if has_update {
        // SAFETY: the loader gives this page to the kernel, and nobody reads it yet.
        store_key::take(unsafe {
            &mut (*(boot_info_ptr as *mut cranos_boot_info::slots::BootInfoV2)).board_key
        });
    }

    // Old loaders only provide the BootInfo prefix. The V2 entry tag
    // explicitly grants access to the initialized tail in the same page.
    let extended = has_update
        .then(|| unsafe { &*(boot_info_ptr as *const cranos_boot_info::slots::BootInfoV2) });
    trace.set_loader_timing(extended.and_then(|b| b.loader_timing.get()));
    trace.firmware_exit = extended.and_then(|b| b.firmware_exit.get());
    let update = extended.map(|b| b.update);
    boot_slots::init(boot_info.active_slot, boot_info.watchdog_secs, extended);
    pal::seed_random(
        extended
            .and_then(|b| b.firmware_random.bytes())
            .map_or(&[], |bytes| &bytes[..]),
    );
    let trial_watchdog_secs =
        cranos_boot_info::watchdog::decode_trial_watchdog_word(boot_info.trial_watchdog_tagged);
    let initial_watchdog_secs = cranos_boot_info::watchdog::WatchdogPolicy::new(
        boot_info.watchdog_secs,
        trial_watchdog_secs,
        update.is_some_and(|u| u.trial_boot != 0),
    )
    .effective_secs();
    kprintln!(
        "[boot] Active slot={} watchdog={}s",
        boot_slots::active_slot_label(),
        initial_watchdog_secs
    );
    fb::register_diag_fb(&boot_info.fb);
    fb::diag_strip(1, 0x0038_BDF8, 6);

    cpu::enable_simd_on_current_core();
    idt::init_simd();
    cpu::enable_nxe_on_current_core();
    cpu::configure_pat_wc();
    let feats = cpu::detect_features();
    let (tsc_hz, tsc_source) = cpu::calibrate_tsc();
    trace.mark("cpu");
    let mem_stats = mem::init(boot_info);
    trace.mark("memory");
    fb::diag_strip(2, 0x0038_BDF8, 6);

    *KERNEL_MAIN_AFTER_STD.lock() = Some(KernelMainAfterStd {
        boot_info_ptr,
        external_app,
        trace,
        has_update,
        roots,
        feats,
        tsc_hz,
        tsc_source,
        mem_stats,
        trial_watchdog_secs,
    });
    pal::enter_std_runtime(kernel_main_after_std_trampoline)
}

pub(crate) struct KernelMainAfterStd {
    pub(crate) boot_info_ptr: u64,
    pub(crate) external_app: Option<ExternalApp>,
    pub(crate) trace: boot_trace::Trace,
    pub(crate) has_update: bool,
    pub(crate) roots: Option<[u8; 8]>,
    pub(crate) feats: cpu::CpuFeatures,
    pub(crate) tsc_hz: u64,
    pub(crate) tsc_source: &'static str,
    pub(crate) mem_stats: mem::MemoryStats,
    pub(crate) trial_watchdog_secs: u32,
}

static KERNEL_MAIN_AFTER_STD: sync::SpinMutex<Option<KernelMainAfterStd>> =
    sync::SpinMutex::new(None);

fn kernel_main_after_std_trampoline() -> ! {
    let ctx = KERNEL_MAIN_AFTER_STD
        .lock()
        .take()
        .expect("kernel_main_after_std invoked once");
    desktop_loop::run(ctx)
}
