use alloc::string::String;

use cranos_runtime::guest_kernel;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_storage_service_cmdline_into;

use super::super::guest_run::{RunGuestExtras, run_guest_sliced_ex};
use super::super::hw::{write_linux_e820, write_mp_tables_to_guest};
use super::super::hypercalls::MAX_INITRD_BYTES;
use super::super::services::{read_guest_kernel, read_vm_boot_asset};
use super::super::vm_exec::GuestLaunch;
use super::boot_params::{BOOT_PARAMS_GPA, CMDLINE_GPA, LOAD_GPA, ParsedBzImage};
use crate::ring0;
use crate::storage_bridge::{Service, main_service, stick_service};

const STORAGE_GUEST_INITRD_PATH: &str = "vol0:/cranos/initrd-storage.cpio";
const STORAGE_GUEST_INITRD_ESP_PATH: &str = "/EFI/cranos/STORAGE.CPO";
const STICK_GUEST_MIB: usize = 256;

struct StorageSessionGuard(&'static Service, u64);

impl Drop for StorageSessionGuard {
    fn drop(&mut self) {
        self.0.end(self.1);
    }
}

/// The disks that a storage guest gets.
#[derive(Clone, Copy)]
pub enum StorageGuest {
    /// All disks inside the computer.
    Computer,
    /// The USB disk with this number and nothing else. See [`crate::sticks`].
    Stick { place: usize, number: usize },
}

/// Cooperatively boots the isolated single-owner multi-FS `storage-service` micro-VM on the
/// shared AP vCPU pool, leasing physical partitions exclusively and serving POSIX `VFS2` RPCs.
pub async fn run_storage_service_vm(guest: StorageGuest) -> Result<(), String> {
    if !crate::smp::lapic_timer_ready() {
        return Err(String::from(
            "storage-service requires host LAPIC preemption timer",
        ));
    }
    let (bzimage, k_cached) = read_guest_kernel(guest_kernel::OWN).await?;
    let own = read_vm_boot_asset(STORAGE_GUEST_INITRD_PATH, MAX_INITRD_BYTES).await;
    let (path, (initrd, i_cached)) = match own {
        Ok(found) => (STORAGE_GUEST_INITRD_PATH, found),
        Err(_) => (
            STORAGE_GUEST_INITRD_ESP_PATH,
            read_vm_boot_asset(STORAGE_GUEST_INITRD_ESP_PATH, MAX_INITRD_BYTES).await?,
        ),
    };
    let parsed = ParsedBzImage::parse(
        &bzimage,
        "invalid storage-service bzImage",
        "truncated storage-service bzImage payload",
    )?;

    // Demand paging backs only the used part of the memory. The guest of a stick gets a smaller cache,
    // because it holds the files of one slow disk.
    let (service, (generation, slots), mem_mib) = match guest {
        StorageGuest::Computer => (
            main_service(),
            crate::storage_bridge::begin_service_session().await?,
            1024usize,
        ),
        StorageGuest::Stick { place, number } => (
            stick_service(place),
            crate::storage_bridge::begin_stick_session(place, number),
            STICK_GUEST_MIB,
        ),
    };
    let _session_guard = StorageSessionGuard(service, generation);
    if slots.is_empty() {
        return Err(match guest {
            StorageGuest::Computer => {
                String::from("no eligible physical partitions for storage-service")
            }
            StorageGuest::Stick { .. } => String::from("The USB stick is not there any more."),
        });
    }
    let Some(slot_idx) = crate::svm_smp::try_acquire_smp_app_slot() else {
        return Err(String::from("all SMP pool slots are busy"));
    };
    let digest = cranos_boot_info::digest::sha256(&initrd);
    let [a, b, c, d, ..] = digest;
    crate::kprintln!("[storage-service] uses {path} with the sum {a:02x}{b:02x}{c:02x}{d:02x}");
    let vcpu_count = 2usize;
    let reservation = crate::svm_smp::SmpVcpuReservation::new_pooled(slot_idx, vcpu_count);
    let leaf1 = ring0::cpuid_read(1, 0);
    let mp_tables =
        cranos_runtime::mp_table::build_mp_tables(vcpu_count, leaf1.0, leaf1.3 | (1 << 9))?;
    crate::cpu::final_rate().await;

    let mut raw_cmdline = String::with_capacity(256);
    write_storage_service_cmdline_into(
        &mut raw_cmdline,
        crate::cpu::tsc_hz() / 1000,
        slots.iter().map(|s| s.mmio_base),
    );
    let command_line = guest_kernel::command_line(guest_kernel::OWN, &raw_cmdline)?;
    crate::kprintln!(
        "[storage-service] launching gen={} parts={} k_cached={} i_cached={} pool_slot={}",
        generation,
        slots.len(),
        k_cached,
        i_cached,
        slot_idx,
    );

    let ram_bytes = (mem_mib << 20) as u64;
    let initrd_cap = ram_bytes.min(if parsed.initrd_addr_max != 0 {
        parsed.initrd_addr_max + 1
    } else {
        0x37FF_FFFF
    });
    let initrd_gpa = initrd_cap.saturating_sub(initrd.len() as u64) & !0xFFFu64;
    let initrd_premap =
        (initrd_gpa > LOAD_GPA + parsed.payload.len() as u64).then_some((initrd_gpa, initrd.len()));
    let cmd = command_line.as_bytes();

    let res = unsafe {
        run_guest_sliced_ex(
            GuestLaunch {
                mem_mib,
                load_gpa: LOAD_GPA,
                entry_gpa: LOAD_GPA + 0x200,
                initial_rdi: 0,
                initial_rsi: BOOT_PARAMS_GPA,
                initial_rsp: 0x0009_0000,
                linux_gdt: true,
                image: parsed.payload,
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: u32::MAX,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: Some((reservation, None)),
                venus_lease: None,
                local_venus: None,
            },
            |mem| {
                let _ = mem.zero_range(BOOT_PARAMS_GPA, 4096);
                let _ = mem.write_bytes(BOOT_PARAMS_GPA + 0x1F1, parsed.hdr_slice);
                let _ = mem.write_u8(BOOT_PARAMS_GPA + 0x210, 0xFF);
                let lf = mem.read_u8(BOOT_PARAMS_GPA + 0x211).unwrap_or(0);
                let _ = mem.write_u8(BOOT_PARAMS_GPA + 0x211, lf | 0x80);
                let _ = mem.write_u16(BOOT_PARAMS_GPA + 0x224, 0xFE00);
                let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x228, CMDLINE_GPA as u32);
                if let Some((gpa, _)) = initrd_premap {
                    let _ = mem.write_bytes(gpa, &initrd);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x218, gpa as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x21C, initrd.len() as u32);
                    let _ = mem.write_u32(BOOT_PARAMS_GPA + 0x0C0, (gpa >> 32) as u32);
                    let _ =
                        mem.write_u32(BOOT_PARAMS_GPA + 0x0C4, (initrd.len() as u64 >> 32) as u32);
                }
                write_mp_tables_to_guest(mem, &mp_tables);
                write_linux_e820(mem, BOOT_PARAMS_GPA, false);
                let clen = cmd.len().min(1023);
                let _ = mem.write_bytes(CMDLINE_GPA, &cmd[..clen]);
                let _ = mem.write_u8(CMDLINE_GPA + clen as u64, 0);
            },
            |_| {},
            true,
            None,
            RunGuestExtras {
                asked_ns: 0,
                demand_premap: initrd_premap,
                storage_service: Some((service, slots)),
                snapshot_capture: None,
                smp_snapshot_capture: None,
                snapshot_restore: None,
                ..Default::default()
            },
        )
        .await?
    };
    let tail_s = res.serial_out.len().saturating_sub(1024);
    crate::kprintln!(
        "[storage-service] exited gen={} exit={:#x} serial='{}'",
        generation,
        res.exit_code,
        String::from_utf8_lossy(&res.serial_out[tail_s..]).trim_end(),
    );
    Ok(())
}
