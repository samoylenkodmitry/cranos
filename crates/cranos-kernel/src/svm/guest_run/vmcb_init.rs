use alloc::string::String;
use alloc::sync::Arc;

use crate::mem;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest::Window;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::GuestRamLayout;

use super::super::hw::*;
use super::super::hypercalls::*;

pub(super) struct VmcbInitArgs<'a> {
    pub(super) pages: &'static SvmProbePages,
    pub(super) ram_size: usize,
    pub(super) ram_layout: GuestRamLayout,
    pub(super) sparse_vm_id: Option<SparseVmId>,
    pub(super) load_gpa: u64,
    pub(super) entry_gpa: u64,
    pub(super) initial_rdi: u64,
    pub(super) initial_rsi: u64,
    pub(super) initial_rsp: u64,
    pub(super) linux_gdt: bool,
    pub(super) image: &'a [u8],
    pub(super) demand_premap: Option<(u64, usize)>,
    pub(super) cooperative: bool,
    pub(super) window: Option<Window>,
    pub(super) gpu_service_ctrl: bool,
    pub(super) direct_gpu: bool,
    pub(super) has_smp_vcpus: bool,
    pub(super) has_pci_rt: bool,
    pub(super) exact_bar1_overlap: Option<cranos_runtime::bar1_console::Bar1ConsoleOverlap>,
    pub(super) display_outer_gen: Option<u64>,
    pub(super) bar1_spec: Option<(u64, u64, u64)>,
}

pub(super) struct VmcbInitState {
    pub(super) now_tsc: u64,
    pub(super) npt_root_pa: u64,
    pub(super) regs: GuestRegs,
    pub(super) fx: XsaveState,
    pub(super) xcr0: u64,
    pub(super) uart: Uart16550,
    pub(super) apic_base: u64,
    pub(super) pic_imr: u8,
    pub(super) pic_vec_base: u8,
    pub(super) pic_icw_step: u8,
    pub(super) pic_has_icw4: bool,
    pub(super) pit: cranos_runtime::pit::Timer,
}

pub(super) fn init_vmcb_and_guest_memory(
    args: VmcbInitArgs<'_>,
    mem_table: &GuestMemTable,
    dynamic_npt: &mut Option<crate::npt::NptTable>,
    mmio_bus: &mut crate::svm_mmio::MmioBus<'_>,
    snapshot_restore: Option<&(
        Arc<crate::vm_snapshot_host::LiveVmSnapshot>,
        cranos_runtime::vm_snapshot::SnapshotCookie,
    )>,
    setup_hook: impl FnOnce(&GuestMemTable),
) -> Result<VmcbInitState, String> {
    let pages = args.pages;
    let mut restored_regs = GuestRegs {
        rdi: args.initial_rdi,
        rsi: args.initial_rsi,
        ..Default::default()
    };
    let mut restored_fx = XsaveState::reset_default();
    let mut restored_xcr0 = 1u64;
    let mut restored_uart = Uart16550::for_window(args.window);
    let mut restored_apic_base = 0xFEE0_0900u64;
    let mut restored_pic_imr = 0xFFu8;
    let mut restored_pic_vec_base = 0u8;
    let mut restored_pic_icw_step = 0u8;
    let mut restored_pic_has_icw4 = false;
    let mut restored_pit = cranos_runtime::pit::Timer::new(crate::cpu::tsc_hz());

    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let npt_root_pa = unsafe {
        core::ptr::write_bytes(pages.hsave_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.vmcb_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.host_vmcb_pa as *mut u8, 0, 4096);
        // Intercept all legacy x86 I/O ports (0x0000..=0xFFFF) and all host MSRs except
        // VMLOAD/VMSAVE + VMCB.G_PAT isolated MSRs and read-only IA32_TSC.
        core::ptr::write_bytes(pages.iopm_pa as *mut u8, 0xFF, 12288);
        let msrpm = &mut *(pages.msrpm_pa as *mut [u8; cranos_runtime::svm_msrpm::MSRPM_BYTES]);
        cranos_runtime::svm_msrpm::init_guest_msrpm(msrpm);
        let npt_root_pa = if let Some(ref npt) = *dynamic_npt {
            npt.root_pa()
        } else {
            let phys_base = mem_table.linear_base().expect("contiguous guest RAM");
            map_npt_2mib(pages, phys_base, args.ram_size);
            pages.npt_pml4_pa
        };

        let v = pages.vmcb_pa;
        // Intercept #DF (vector 8) before any unhandled fault can escalate to physical shutdown.
        wr_u32(v, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
        // INTR (0) | NMI (1) | CPUID (18) | HLT (24) | IOIO (27) | MSR (28) | SHUTDOWN (31).
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC1,
            (1 << 0) | (1 << 1) | (1 << 18) | (1 << 24) | (1 << 27) | (1 << 28) | (1 << 31),
        );
        let host_xsave = probe_host_xsave_avx();
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC2,
            (1 << 0)
                | (1 << 1)
                | if host_xsave.is_some() {
                    INTERCEPT_XSETBV
                } else {
                    0
                },
        ); // VMRUN | VMMCALL [| XSETBV]
        if (args.cooperative || args.has_pci_rt) && crate::smp::lapic_timer_ready() {
            wr_u32(v, VMCB_INT_CTL, V_INTR_MASKING);
        }
        wr_u64(v, VMCB_IOPM_BASE_PA, pages.iopm_pa);
        wr_u64(v, VMCB_MSRPM_BASE_PA, pages.msrpm_pa);
        wr_u32(v, VMCB_GUEST_ASID, 1);
        wr_u8(v, VMCB_TLB_CONTROL, 1);
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, npt_root_pa);

        if !args.has_smp_vcpus
            && let Some((snap, cookie)) = snapshot_restore
        {
            let vc = snap
                .manifest
                .vcpus
                .first()
                .ok_or_else(|| String::from("snapshot has no vCPU state"))?;
            crate::vm_snapshot_host::restore_vcpu_to_vmcb_full(
                v,
                vc,
                &mut restored_regs,
                &mut restored_fx,
                &mut restored_xcr0,
            );
            let dev = snap.manifest.device;
            restored_pic_imr = dev.pic_master_imr;
            restored_pic_vec_base = dev.pic_master_vec;
            if let Some(ref p) = snap.manifest.platform {
                restored_pic_icw_step = p.pic_icw_step;
                restored_pic_has_icw4 = p.pic_has_icw4;
                restored_uart.restore_state(dev.uart_ier, dev.uart_lcr, p.uart_mcr, p.uart_scr);
                restored_apic_base = p.lapic.apic_base;
                mmio_bus.restore_lapic(&p.lapic);
                mmio_bus.restore_virtio(&p.virtio_devs);
                restored_pit.restore_state(p.pit_access, p.pit_periodic, p.pit_period, now_tsc);
                // Keep guest TSC monotonic and continuous across capture -> restore (even after reboot).
                crate::guest_clock::resume(v, p.capture_tsc, snap.manifest.tsc_hz, now_tsc);
                if let Some(npt) = dynamic_npt.as_mut() {
                    crate::vm_snapshot_host::inject_cookie(
                        npt,
                        mem_table,
                        args.sparse_vm_id,
                        p.cookie_gpa,
                        snap.cookie_version(),
                        cookie,
                        || wr_u8(v, VMCB_TLB_CONTROL, 1),
                    )?;
                }
            } else {
                restored_uart.restore_state(dev.uart_ier, dev.uart_lcr, 0, 0);
            }
        } else if snapshot_restore.is_none() {
            // Guest GDT at GPA 0x1800, 4-level identity page tables at 0x2000..0x7FFF.
            let _ = mem_table.write_u64(0x1800, 0);
            let (cs_sel, ds_sel, gdt_lim) = if args.linux_gdt {
                let _ = mem_table.write_u64(0x1808, 0);
                let _ = mem_table.write_u64(0x1810, 0x00AF_9A00_0000_FFFF); // 0x10: Linux __KERNEL_CS
                let _ = mem_table.write_u64(0x1818, 0x00CF_9200_0000_FFFF); // 0x18: Linux __KERNEL_DS
                (0x10u16, 0x18u16, 0x1Fu32)
            } else {
                let _ = mem_table.write_u64(0x1808, 0x00AF_9A00_0000_FFFF); // 0x08: 64-bit code
                let _ = mem_table.write_u64(0x1810, 0x00CF_9200_0000_FFFF); // 0x10: 64-bit data
                (0x08u16, 0x10u16, 0x17u32)
            };
            let _ = mem_table.write_u64(0x2000, 0x3000 | 0x03);
            let chunks = ((args.ram_layout.low_bytes() as usize) >> 21).min(MAX_NPT_PD_PAGES * 512);
            let pds = chunks.div_ceil(512);
            for pd_i in 0..pds {
                let pd_gpa = 0x4000u64 + (pd_i as u64) * 0x1000;
                let _ = mem_table.write_u64(0x3000 + (pd_i as u64) * 8, pd_gpa | 0x03);
            }
            for i in 0..chunks {
                let pd_off = 0x4000u64 + ((i / 512) as u64) * 0x1000 + ((i % 512) as u64) * 8;
                let _ = mem_table.write_u64(pd_off, ((i as u64) << 21) | 0x83);
            }

            if let Some(npt) = dynamic_npt.as_mut() {
                npt.ensure_ram_range_mapped_with(args.load_gpa, args.image.len(), || {
                    args.sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                })?;
                if let Some((pre_gpa, pre_len)) = args.demand_premap {
                    npt.ensure_ram_range_mapped_with(pre_gpa, pre_len, || {
                        args.sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                    })?;
                }
            }
            if !mem_table.write_bytes(args.load_gpa, args.image) {
                return Err(String::from("failed to copy 64-bit guest image into RAM"));
            }
            setup_hook(mem_table);
            if (args.gpu_service_ctrl || args.direct_gpu)
                && args.exact_bar1_overlap
                    == Some(cranos_runtime::bar1_console::Bar1ConsoleOverlap::BaseAligned)
                && let Some(generation) = args.display_outer_gen
                && let Some(bar1_spec) = args.bar1_spec
            {
                configure_gpu_service_screen_info(
                    mem_table,
                    args.initial_rsi,
                    generation,
                    bar1_spec,
                );
            }

            write_seg(v, SAVE_ES, ds_sel, 0x0093, 0xFFFF_FFFF, 0);
            write_seg(v, SAVE_CS, cs_sel, 0x029B, 0xFFFF_FFFF, 0);
            write_seg(v, SAVE_SS, ds_sel, 0x0093, 0xFFFF_FFFF, 0);
            write_seg(v, SAVE_DS, ds_sel, 0x0093, 0xFFFF_FFFF, 0);
            write_seg(v, SAVE_GDTR, 0, 0, gdt_lim, 0x1800);
            write_seg(v, SAVE_IDTR, 0, 0, 0, 0);
            wr_u8(v, SAVE_CPL, 0);
            wr_u64(v, SAVE_EFER, EFER_SVME | EFER_NXE | EFER_LMA | EFER_LME);
            wr_u64(v, SAVE_CR4, (1 << 10) | (1 << 9) | (1 << 5) | (1 << 4)); // OSXMMEXCPT | OSFXSR | PAE | PSE
            wr_u64(v, SAVE_CR3, 0x2000);
            wr_u64(v, SAVE_CR0, (1 << 31) | (1 << 4) | 1); // PG | ET | PE
            wr_u64(v, SAVE_DR7, 0x0400);
            wr_u64(v, SAVE_DR6, 0xFFFF_0FF0);
            wr_u64(v, SAVE_RFLAGS, 0x0002);
            wr_u64(v, SAVE_RIP, args.entry_gpa);
            wr_u64(v, SAVE_RSP, args.initial_rsp);
            wr_u64(v, SAVE_RAX, 0);
            wr_u64(v, SAVE_G_PAT, 0x0007_0406_0007_0406);
        }
        npt_root_pa
    };

    Ok(VmcbInitState {
        now_tsc,
        npt_root_pa,
        regs: restored_regs,
        fx: restored_fx,
        xcr0: restored_xcr0,
        uart: restored_uart,
        apic_base: restored_apic_base,
        pic_imr: restored_pic_imr,
        pic_vec_base: restored_pic_vec_base,
        pic_icw_step: restored_pic_icw_step,
        pic_has_icw4: restored_pic_has_icw4,
        pit: restored_pit,
    })
}
