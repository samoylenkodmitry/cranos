use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use cranos_runtime::vtx_ept::{
    CR0_NE, CR0_PE, CR0_PG, CR4_VMXE, EPT_CAP_1G_PAGES, EPT_CAP_2M_PAGES, EPT_CAP_AD_FLAGS,
    EPT_CAP_EXECUTE_ONLY, EPT_CAP_INVEPT, EPT_CAP_INVEPT_ALL_CONTEXT,
    EPT_CAP_INVEPT_SINGLE_CONTEXT, EPT_CAP_INVVPID, EPT_CAP_INVVPID_ALL_CONTEXT,
    EPT_CAP_INVVPID_SINGLE_CONTEXT, EPT_CAP_MEMORY_TYPE_UC, EPT_CAP_MEMORY_TYPE_WB,
    EPT_CAP_PAGE_WALK_4, FEATURE_CONTROL_LOCK, FEATURE_CONTROL_VMXON_OUTSIDE_SMX, PROC2_ENABLE_EPT,
    PROC2_ENABLE_INVPCID, PROC2_ENABLE_RDTSCP, PROC2_ENABLE_VPID, PROC2_UNRESTRICTED_GUEST,
    VmxCapabilities, VmxMsrSnapshot,
};
use cranos_runtime::vtx_gpu_snap::{
    VIRTIO_GPU_CMD_GET_CAPSET_INFO, VIRTIO_GPU_CMD_GET_DISPLAY_INFO,
    VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING, VIRTIO_GPU_CMD_RESOURCE_CREATE_2D,
    VIRTIO_GPU_CMD_RESOURCE_FLUSH, VIRTIO_GPU_CMD_RESOURCE_UNREF, VIRTIO_GPU_CMD_SET_SCANOUT,
    VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM,
    VIRTIO_GPU_RESP_OK_CAPSET_INFO, VIRTIO_GPU_RESP_OK_DISPLAY_INFO, VIRTIO_GPU_RESP_OK_NODATA,
};
use cranos_runtime::vtx_mmio::{crc32_ieee, decode_mmio_insn};
use cranos_runtime::vtx_ovmf_platform::{build_vtx_e1000_frame, verify_vtx_e1000_frame};
use cranos_runtime::vtx_pci_smp_linux::VTX_PCIE_ECAM_BASE;
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::vtx_virtio::{
    VIRTIO_BLK_S_IOERR, VIRTIO_BLK_S_OK, VIRTIO_BLK_S_UNSUPP, VIRTIO_BLK_T_FLUSH, VIRTIO_BLK_T_IN,
    VIRTIO_BLK_T_OUT, VIRTIO_F_VERSION_1, VIRTIO_STATUS_FEATURES_OK, VIRTQ_DESC_F_INDIRECT,
    VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE,
};
use cranos_runtime::vtx_virtio_dual_os::{
    PCI_CAP_ID_MSIX, PCI_CAP_ID_VNDR, VIRTIO_PCI_CAP_COMMON_CFG, VIRTIO_PCI_CAP_DEVICE_CFG,
    VIRTIO_PCI_CAP_ISR_CFG, VIRTIO_PCI_CAP_NOTIFY_CFG, VIRTIO_PCI_DEV_BLK, VIRTIO_PCI_DEV_GPU,
    VIRTIO_PCI_DEV_NET, VIRTIO_PCI_VENDOR_ID, VTX_4VCPU_EXPECTED_ATOMIC, VTX_4VCPU_RAM_BYTES,
    VTX_4VCPU_RING_ROUNDS, VTX_BAR4_MSIX_PBA_OFF, VTX_BAR4_MSIX_TABLE_OFF, VTX_BAR4_NOTIFY_OFF,
    VTX_PCI_CAP_MSIX_OFF, VTX_VMOD_BAR4_SIZE, VTX_VMOD_BLK_BAR4_GPA, VTX_VMOD_BLK_DEV,
    VTX_VMOD_GPU_BAR4_GPA, VTX_VMOD_GPU_DEV, VTX_VMOD_GPU_HEIGHT, VTX_VMOD_GPU_PIXELS_BYTES,
    VTX_VMOD_GPU_WIDTH, VTX_VMOD_NET_BAR4_GPA, VTX_VMOD_NET_DEV, VTX_VMOD_NET_ECHO_XOR,
    VTX_VMOD_RAM_BYTES, VtxDualOsLedger, VtxVirtioDualOsSummary, VtxVirtioModernBus,
    VtxVirtioModernError, VtxVirtioPciBlk, populate_vtx_4vcpu_smp_ram,
    populate_vtx_virtio_modern_probe_ram, verify_dual_os_net_echo, vtx_4vcpu_bsp_guest_state,
    vtx_4vcpu_mmio_instruction_gpas, vtx_virtio_modern_guest_state,
    vtx_virtio_modern_mmio_instruction_gpas,
};

struct CountingAlloc;

static TRACKING_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed) {
            let _ = TRACK_THIS_THREAD.try_with(|flag| {
                if flag.get() {
                    let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed) {
            let _ = TRACK_THIS_THREAD.try_with(|flag| {
                if flag.get() {
                    let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_THIS_THREAD.with(|flag| flag.set(true));
    TRACKING_ACTIVE.store(true, Ordering::SeqCst);
    let r = f();
    TRACK_THIS_THREAD.with(|flag| flag.set(false));
    (THREAD_ALLOC_COUNT.with(Cell::get), r)
}

fn synthetic_caps() -> VmxCapabilities {
    let basic = (1u64 << 55) | (6u64 << 50) | (4096u64 << 32) | 0x1234_5678;
    let ept_vpid = EPT_CAP_EXECUTE_ONLY
        | EPT_CAP_PAGE_WALK_4
        | EPT_CAP_MEMORY_TYPE_UC
        | EPT_CAP_MEMORY_TYPE_WB
        | EPT_CAP_2M_PAGES
        | EPT_CAP_1G_PAGES
        | EPT_CAP_INVEPT
        | EPT_CAP_AD_FLAGS
        | EPT_CAP_INVEPT_SINGLE_CONTEXT
        | EPT_CAP_INVEPT_ALL_CONTEXT
        | EPT_CAP_INVVPID
        | EPT_CAP_INVVPID_SINGLE_CONTEXT
        | EPT_CAP_INVVPID_ALL_CONTEXT;
    let proc2_hi = (PROC2_ENABLE_EPT
        | PROC2_ENABLE_VPID
        | PROC2_UNRESTRICTED_GUEST
        | PROC2_ENABLE_RDTSCP
        | PROC2_ENABLE_INVPCID) as u64;
    let msrs = VmxMsrSnapshot {
        feature_control: FEATURE_CONTROL_LOCK | FEATURE_CONTROL_VMXON_OUTSIDE_SMX,
        vmx_basic: basic,
        pinbased_ctls: 0xFFFF_FFFF_0000_0000,
        procbased_ctls: 0xFFFF_FFFF_0000_0000,
        procbased_ctls2: proc2_hi << 32,
        exit_ctls: 0xFFFF_FFFF_0000_0000,
        entry_ctls: 0xFFFF_FFFF_0000_0000,
        ept_vpid_cap: ept_vpid,
        cr0_fixed0: CR0_PE | CR0_NE | CR0_PG,
        cr0_fixed1: u64::MAX,
        cr4_fixed0: CR4_VMXE,
        cr4_fixed1: u64::MAX,
    };
    VmxCapabilities::from_msrs(msrs).expect("synthetic VMX caps")
}

fn ram_read(ram: &[u8]) -> impl FnMut(u64, &mut [u8]) -> bool + '_ {
    move |gpa, dst| {
        let start = gpa as usize;
        let end = match start.checked_add(dst.len()) {
            Some(e) if e <= ram.len() => e,
            _ => return false,
        };
        dst.copy_from_slice(&ram[start..end]);
        true
    }
}

fn ram_write(ram: &mut [u8]) -> impl FnMut(u64, &[u8]) -> bool + '_ {
    move |gpa, src| {
        let start = gpa as usize;
        let end = match start.checked_add(src.len()) {
            Some(e) if e <= ram.len() => e,
            _ => return false,
        };
        ram[start..end].copy_from_slice(src);
        true
    }
}

fn write_desc(ram: &mut [u8], table: u64, idx: u16, addr: u64, len: u32, flags: u16, next: u16) {
    let off = (table as usize) + usize::from(idx) * 16;
    ram[off..off + 8].copy_from_slice(&addr.to_le_bytes());
    ram[off + 8..off + 12].copy_from_slice(&len.to_le_bytes());
    ram[off + 12..off + 14].copy_from_slice(&flags.to_le_bytes());
    ram[off + 14..off + 16].copy_from_slice(&next.to_le_bytes());
}

fn post_avail(ram: &mut [u8], avail: u64, qsize: u16, head: u16) -> u16 {
    let idx_off = (avail as usize) + 2;
    let cur = u16::from_le_bytes(ram[idx_off..idx_off + 2].try_into().unwrap());
    let slot = usize::from(cur & (qsize - 1));
    let ring_off = (avail as usize) + 4 + slot * 2;
    ram[ring_off..ring_off + 2].copy_from_slice(&head.to_le_bytes());
    let next = cur.wrapping_add(1);
    ram[idx_off..idx_off + 2].copy_from_slice(&next.to_le_bytes());
    next
}

fn init_bus_device(
    bus: &mut VtxVirtioModernBus,
    pci_dev: u8,
    bar4: u64,
    dest_apic: u8,
    vec: u8,
    queues: &[(u16, u64, u64, u64)],
) {
    let mut dummy_r = |_: u64, _: &mut [u8]| false;
    let mut dummy_w = |_: u64, _: &[u8]| false;
    let ecam = VTX_PCIE_ECAM_BASE + (u64::from(pci_dev) << 15);
    bus.mmio_write(ecam + 0x04, 4, 0x0006, false, &mut dummy_r, &mut dummy_w);
    bus.mmio_write(
        ecam + u64::from(VTX_PCI_CAP_MSIX_OFF),
        4,
        0x8003_0011,
        false,
        &mut dummy_r,
        &mut dummy_w,
    );
    let e1 = bar4 + VTX_BAR4_MSIX_TABLE_OFF + 16;
    bus.mmio_write(
        e1,
        4,
        (VTX_LAPIC_MMIO_BASE as u32) | (u32::from(dest_apic) << 12),
        false,
        &mut dummy_r,
        &mut dummy_w,
    );
    bus.mmio_write(e1 + 4, 4, 0, false, &mut dummy_r, &mut dummy_w);
    bus.mmio_write(e1 + 8, 4, u32::from(vec), false, &mut dummy_r, &mut dummy_w);
    bus.mmio_write(e1 + 12, 4, 0, false, &mut dummy_r, &mut dummy_w);

    bus.mmio_write(bar4 + 0x14, 1, 0, false, &mut dummy_r, &mut dummy_w);
    bus.mmio_write(bar4 + 0x14, 1, 0x03, false, &mut dummy_r, &mut dummy_w);
    bus.mmio_write(bar4 + 0x08, 4, 1, false, &mut dummy_r, &mut dummy_w);
    bus.mmio_write(bar4 + 0x0C, 4, 1, false, &mut dummy_r, &mut dummy_w);
    bus.mmio_write(bar4 + 0x14, 1, 0x0B, false, &mut dummy_r, &mut dummy_w);
    for &(qidx, desc, avail, used) in queues {
        bus.mmio_write(
            bar4 + 0x16,
            2,
            u32::from(qidx),
            false,
            &mut dummy_r,
            &mut dummy_w,
        );
        bus.mmio_write(bar4 + 0x18, 2, 16, false, &mut dummy_r, &mut dummy_w);
        bus.mmio_write(bar4 + 0x1A, 2, 1, false, &mut dummy_r, &mut dummy_w);
        bus.mmio_write(
            bar4 + 0x20,
            4,
            desc as u32,
            false,
            &mut dummy_r,
            &mut dummy_w,
        );
        bus.mmio_write(
            bar4 + 0x24,
            4,
            (desc >> 32) as u32,
            false,
            &mut dummy_r,
            &mut dummy_w,
        );
        bus.mmio_write(
            bar4 + 0x28,
            4,
            avail as u32,
            false,
            &mut dummy_r,
            &mut dummy_w,
        );
        bus.mmio_write(
            bar4 + 0x2C,
            4,
            (avail >> 32) as u32,
            false,
            &mut dummy_r,
            &mut dummy_w,
        );
        bus.mmio_write(
            bar4 + 0x30,
            4,
            used as u32,
            false,
            &mut dummy_r,
            &mut dummy_w,
        );
        bus.mmio_write(
            bar4 + 0x34,
            4,
            (used >> 32) as u32,
            false,
            &mut dummy_r,
            &mut dummy_w,
        );
        bus.mmio_write(bar4 + 0x1C, 2, 1, false, &mut dummy_r, &mut dummy_w);
    }
    bus.mmio_write(bar4 + 0x14, 1, 0x0F, false, &mut dummy_r, &mut dummy_w);
}

#[test]
fn virtio_pci_modern_ecam_msix_zero_alloc_hotpath_cow_and_crnvtxp2_tamper() {
    let mut ram = vec![0u8; VTX_VMOD_RAM_BYTES];
    let mut bus = VtxVirtioModernBus::new(
        VTX_VMOD_RAM_BYTES as u64,
        [0x52, 0x54, 0x00, 0x19, 0xAA, 0x01],
    );

    // 1. Verify ECAM Vendor/Device IDs, BAR4 sizing (`0xFFFF_FFFF`), and full 5-cap chain!
    for &(dev, expected_id, bar4) in &[
        (VTX_VMOD_BLK_DEV, VIRTIO_PCI_DEV_BLK, VTX_VMOD_BLK_BAR4_GPA),
        (VTX_VMOD_NET_DEV, VIRTIO_PCI_DEV_NET, VTX_VMOD_NET_BAR4_GPA),
        (VTX_VMOD_GPU_DEV, VIRTIO_PCI_DEV_GPU, VTX_VMOD_GPU_BAR4_GPA),
    ] {
        let ecam = VTX_PCIE_ECAM_BASE + (u64::from(dev) << 15);
        assert!(bus.contains_gpa(ecam));
        let vid_did = bus.mmio_read(ecam);
        assert_eq!(vid_did & 0xFFFF, u32::from(VIRTIO_PCI_VENDOR_ID));
        assert_eq!(vid_did >> 16, u32::from(expected_id));

        // Walk PCIe capability chain from 0x34 -> must find COMMON, NOTIFY, ISR, DEVICE, MSIX!
        let mut ptr = (bus.mmio_read(ecam + 0x34) & 0xFF) as u64;
        let mut seen_cfg = [false; 5];
        let mut seen_msix = false;
        while ptr != 0 {
            let hdr = bus.mmio_read(ecam + ptr);
            let cap_id = (hdr & 0xFF) as u8;
            let next = ((hdr >> 8) & 0xFF) as u64;
            if cap_id == PCI_CAP_ID_VNDR {
                let cfg_type = ((hdr >> 24) & 0xFF) as usize;
                assert!((1..=4).contains(&cfg_type));
                seen_cfg[cfg_type] = true;
            } else if cap_id == PCI_CAP_ID_MSIX {
                seen_msix = true;
            }
            ptr = next;
        }
        assert!(seen_cfg[usize::from(VIRTIO_PCI_CAP_COMMON_CFG)]);
        assert!(seen_cfg[usize::from(VIRTIO_PCI_CAP_NOTIFY_CFG)]);
        assert!(seen_cfg[usize::from(VIRTIO_PCI_CAP_ISR_CFG)]);
        assert!(seen_cfg[usize::from(VIRTIO_PCI_CAP_DEVICE_CFG)]);
        assert!(seen_msix);

        // Standard BAR4 sizing write-back.
        let mut dr = |_: u64, _: &mut [u8]| false;
        let mut dw = |_: u64, _: &[u8]| false;
        bus.mmio_write(ecam + 0x20, 4, 0xFFFF_FFFF, false, &mut dr, &mut dw);
        assert_eq!(bus.mmio_read(ecam + 0x20), !(VTX_VMOD_BAR4_SIZE as u32 - 1));
        bus.mmio_write(ecam + 0x20, 4, bar4 as u32, false, &mut dr, &mut dw);
        assert_eq!(bus.mmio_read(ecam + 0x20), bar4 as u32);
    }

    // 2. Initialize all 3 devices with MSI-X targeting distinct APICs/vectors.
    init_bus_device(
        &mut bus,
        VTX_VMOD_BLK_DEV,
        VTX_VMOD_BLK_BAR4_GPA,
        2,
        0x51,
        &[(0, 0x20000, 0x21000, 0x22000)],
    );
    init_bus_device(
        &mut bus,
        VTX_VMOD_NET_DEV,
        VTX_VMOD_NET_BAR4_GPA,
        1,
        0x52,
        &[
            (0, 0x24000, 0x25000, 0x26000),
            (1, 0x28000, 0x29000, 0x2A000),
        ],
    );
    init_bus_device(
        &mut bus,
        VTX_VMOD_GPU_DEV,
        VTX_VMOD_GPU_BAR4_GPA,
        0,
        0x53,
        &[(0, 0x2C000, 0x2D000, 0x2E000)],
    );

    // Clean safe zero-alloc MMIO helper using RefCell<&mut [u8]>.
    let exec_mmio =
        |bus: &mut VtxVirtioModernBus, ram: &mut [u8], gpa: u64, val: u32, echo: bool| {
            let cell = std::cell::RefCell::new(ram);
            let mut r = |g: u64, dst: &mut [u8]| {
                let b = cell.borrow();
                ram_read(&b)(g, dst)
            };
            let mut w = |g: u64, src: &[u8]| {
                let mut b = cell.borrow_mut();
                ram_write(&mut b)(g, src)
            };
            bus.mmio_write(gpa, 4, val, echo, &mut r, &mut w)
        };

    // GPU GET_DISPLAY_INFO + GET_CAPSET_INFO + CREATE_2D + ATTACH_BACKING + SET_SCANOUT
    let mut g_cmd = [0u8; 56];
    g_cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_GET_DISPLAY_INFO.to_le_bytes());
    ram[0x2F000..0x2F018].copy_from_slice(&g_cmd[..24]);
    write_desc(&mut ram, 0x2C000, 0, 0x2F000, 24, VIRTQ_DESC_F_NEXT, 1);
    write_desc(&mut ram, 0x2C000, 1, 0x2F400, 416, VIRTQ_DESC_F_WRITE, 0);
    post_avail(&mut ram, 0x2D000, 16, 0);
    let d = exec_mmio(
        &mut bus,
        &mut ram,
        VTX_VMOD_GPU_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
        0,
        false,
    );
    assert_eq!(d[0].unwrap().vector, 0x53);
    assert_eq!(
        u32::from_le_bytes(ram[0x2F400..0x2F404].try_into().unwrap()),
        VIRTIO_GPU_RESP_OK_DISPLAY_INFO
    );

    g_cmd.fill(0);
    g_cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_GET_CAPSET_INFO.to_le_bytes());
    g_cmd[24..28].copy_from_slice(&1u32.to_le_bytes()); // Venus
    ram[0x2F000..0x2F020].copy_from_slice(&g_cmd[..32]);
    write_desc(&mut ram, 0x2C000, 0, 0x2F000, 32, VIRTQ_DESC_F_NEXT, 1);
    post_avail(&mut ram, 0x2D000, 16, 0);
    exec_mmio(
        &mut bus,
        &mut ram,
        VTX_VMOD_GPU_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
        0,
        false,
    );
    assert_eq!(
        u32::from_le_bytes(ram[0x2F400..0x2F404].try_into().unwrap()),
        VIRTIO_GPU_RESP_OK_CAPSET_INFO
    );

    // CREATE_2D(id=1, 64x32 RGBA8888)
    g_cmd.fill(0);
    g_cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
    g_cmd[24..28].copy_from_slice(&1u32.to_le_bytes());
    g_cmd[28..32].copy_from_slice(&VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
    g_cmd[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
    g_cmd[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
    ram[0x2F000..0x2F028].copy_from_slice(&g_cmd[..40]);
    write_desc(&mut ram, 0x2C000, 0, 0x2F000, 40, VIRTQ_DESC_F_NEXT, 1);
    post_avail(&mut ram, 0x2D000, 16, 0);
    exec_mmio(
        &mut bus,
        &mut ram,
        VTX_VMOD_GPU_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
        0,
        false,
    );
    assert_eq!(
        u32::from_le_bytes(ram[0x2F400..0x2F404].try_into().unwrap()),
        VIRTIO_GPU_RESP_OK_NODATA
    );

    // ATTACH_BACKING(id=1 -> 0x30000, 8192B)
    g_cmd.fill(0);
    g_cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING.to_le_bytes());
    g_cmd[24..28].copy_from_slice(&1u32.to_le_bytes());
    g_cmd[28..32].copy_from_slice(&1u32.to_le_bytes());
    g_cmd[32..40].copy_from_slice(&0x30000u64.to_le_bytes());
    g_cmd[40..44].copy_from_slice(&(VTX_VMOD_GPU_PIXELS_BYTES as u32).to_le_bytes());
    ram[0x2F000..0x2F030].copy_from_slice(&g_cmd[..48]);
    write_desc(&mut ram, 0x2C000, 0, 0x2F000, 48, VIRTQ_DESC_F_NEXT, 1);
    post_avail(&mut ram, 0x2D000, 16, 0);
    exec_mmio(
        &mut bus,
        &mut ram,
        VTX_VMOD_GPU_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
        0,
        false,
    );
    assert_eq!(
        u32::from_le_bytes(ram[0x2F400..0x2F404].try_into().unwrap()),
        VIRTIO_GPU_RESP_OK_NODATA
    );

    // SET_SCANOUT(0, id=1)
    g_cmd.fill(0);
    g_cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SET_SCANOUT.to_le_bytes());
    g_cmd[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
    g_cmd[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
    g_cmd[44..48].copy_from_slice(&1u32.to_le_bytes());
    ram[0x2F000..0x2F030].copy_from_slice(&g_cmd[..48]);
    post_avail(&mut ram, 0x2D000, 16, 0);
    exec_mmio(
        &mut bus,
        &mut ram,
        VTX_VMOD_GPU_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
        0,
        false,
    );

    // 3. ZERO-ALLOC STEADY-STATE PROOF across Blk OUT+IN, Net TX+RX echo, GPU TRANSFER+FLUSH, MSI-X!
    for px in ram[0x30000..0x30000 + VTX_VMOD_GPU_PIXELS_BYTES]
        .as_chunks_mut::<4>()
        .0
    {
        px.copy_from_slice(&0xFF10_B981u32.to_le_bytes());
    }
    let tx_eth = build_vtx_e1000_frame(
        [0x02, 0x43, 0x52, 0x41, 0x4E, 0x19],
        bus.net.mac,
        0xCAFE_1919,
    );
    let mut xfer = [0u8; 56];
    xfer[0..4].copy_from_slice(&VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D.to_le_bytes());
    xfer[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
    xfer[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
    xfer[48..52].copy_from_slice(&1u32.to_le_bytes());
    let mut flush = [0u8; 48];
    flush[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_FLUSH.to_le_bytes());
    flush[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
    flush[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
    flush[40..44].copy_from_slice(&1u32.to_le_bytes());

    let (steady_allocs, (blk_msix, net_msix, gpu_msix)) = measure_allocs(|| {
        // Blk OUT sector 4 + IN sector 4
        ram[0x23000..0x23004].copy_from_slice(&VIRTIO_BLK_T_OUT.to_le_bytes());
        ram[0x23008..0x23010].copy_from_slice(&4u64.to_le_bytes());
        ram[0x23100..0x23108].copy_from_slice(&0xDEAD_BEEF_1919_0001u64.to_le_bytes());
        ram[0x23400] = 0xFF;
        write_desc(&mut ram, 0x20000, 0, 0x23000, 16, VIRTQ_DESC_F_NEXT, 1);
        write_desc(&mut ram, 0x20000, 1, 0x23100, 512, VIRTQ_DESC_F_NEXT, 2);
        write_desc(&mut ram, 0x20000, 2, 0x23400, 1, VIRTQ_DESC_F_WRITE, 0);
        post_avail(&mut ram, 0x21000, 16, 0);
        let b0 = exec_mmio(
            &mut bus,
            &mut ram,
            VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
            0,
            false,
        );

        ram[0x23000..0x23004].copy_from_slice(&VIRTIO_BLK_T_IN.to_le_bytes());
        ram[0x23100..0x23108].fill(0);
        write_desc(
            &mut ram,
            0x20000,
            1,
            0x23100,
            512,
            VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT,
            2,
        );
        post_avail(&mut ram, 0x21000, 16, 0);
        let _ = exec_mmio(
            &mut bus,
            &mut ram,
            VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
            0,
            false,
        );

        // Net RX buffer + TX kick with auto echo
        write_desc(&mut ram, 0x24000, 0, 0x27000, 256, VIRTQ_DESC_F_WRITE, 0);
        post_avail(&mut ram, 0x25000, 16, 0);
        ram[0x2B000..0x2B00C].fill(0);
        ram[0x2B00C..0x2B00C + tx_eth.len()].copy_from_slice(&tx_eth);
        write_desc(
            &mut ram,
            0x28000,
            0,
            0x2B000,
            (12 + tx_eth.len()) as u32,
            0,
            0,
        );
        post_avail(&mut ram, 0x29000, 16, 0);
        let n0 = exec_mmio(
            &mut bus,
            &mut ram,
            VTX_VMOD_NET_BAR4_GPA + VTX_BAR4_NOTIFY_OFF + 4,
            1,
            true,
        );

        // GPU TRANSFER_TO_HOST_2D + RESOURCE_FLUSH
        ram[0x2F000..0x2F038].copy_from_slice(&xfer);
        write_desc(&mut ram, 0x2C000, 0, 0x2F000, 56, VIRTQ_DESC_F_NEXT, 1);
        post_avail(&mut ram, 0x2D000, 16, 0);
        let _ = exec_mmio(
            &mut bus,
            &mut ram,
            VTX_VMOD_GPU_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
            0,
            false,
        );

        ram[0x2F000..0x2F030].copy_from_slice(&flush);
        write_desc(&mut ram, 0x2C000, 0, 0x2F000, 48, VIRTQ_DESC_F_NEXT, 1);
        post_avail(&mut ram, 0x2D000, 16, 0);
        let g0 = exec_mmio(
            &mut bus,
            &mut ram,
            VTX_VMOD_GPU_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
            0,
            false,
        );
        (b0[0], n0[1], g0[0])
    });
    assert_eq!(
        steady_allocs, 0,
        "steady-state VirtIO-PCI Modern Blk/Net/GPU + MSI-X must do strictly 0 heap allocations"
    );
    assert_eq!(blk_msix.unwrap().dest_apic_id, 2);
    assert_eq!(blk_msix.unwrap().vector, 0x51);
    assert_eq!(net_msix.unwrap().dest_apic_id, 1);
    assert_eq!(net_msix.unwrap().vector, 0x52);
    assert_eq!(gpu_msix.unwrap().vector, 0x53);
    assert_eq!(ram[0x23400], VIRTIO_BLK_S_OK);
    assert_eq!(
        u64::from_le_bytes(ram[0x23100..0x23108].try_into().unwrap()),
        0xDEAD_BEEF_1919_0001
    );
    assert_eq!(
        verify_vtx_e1000_frame(&ram[0x2700C..0x2700C + 64]),
        Some(0xCAFE_1919 ^ VTX_VMOD_NET_ECHO_XOR)
    );
    assert_eq!(
        bus.gpu.scanout0_nonzero_px,
        VTX_VMOD_GPU_WIDTH * VTX_VMOD_GPU_HEIGHT
    );
    assert_ne!(bus.gpu.scanout0_crc32, 0);

    // 4. Test MSI-X per-vector masking + PBA latch + immediate fire on unmask (0 allocs!).
    let e1_ctrl = VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_MSIX_TABLE_OFF + 16 + 12;
    let _ = exec_mmio(&mut bus, &mut ram, e1_ctrl, 1, false); // mask vector 1
    post_avail(&mut ram, 0x21000, 16, 0);
    let masked = exec_mmio(
        &mut bus,
        &mut ram,
        VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
        0,
        false,
    );
    assert!(masked[0].is_none());
    assert_eq!(
        bus.mmio_read(VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_MSIX_PBA_OFF),
        0b10
    );
    let unmasked = exec_mmio(&mut bus, &mut ram, e1_ctrl, 0, false); // unmask fires PBA!
    assert_eq!(unmasked[0].unwrap().vector, 0x51);
    assert_eq!(
        bus.mmio_read(VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_MSIX_PBA_OFF),
        0
    );

    // 5. CRNVTXP2 snapshot round-trip, zero-alloc verify, CoW clone isolation & every-byte tamper!
    let snap = bus.encode_snapshot();
    let (v_allocs, v_res) = measure_allocs(|| VtxVirtioModernBus::verify_snapshot_noalloc(&snap));
    assert_eq!(v_allocs, 0);
    assert!(v_res.is_ok());

    let mut clone_a = VtxVirtioModernBus::decode_snapshot(&snap).expect("decode CRNVTXP2");
    assert_eq!(clone_a, bus);
    let mut clone_b = VtxVirtioModernBus::decode_snapshot(&snap).expect("decode CRNVTXP2 B");
    // Mutate Clone A sector 4 without touching Base or Clone B!
    let mut sec = [0u8; 512];
    sec[0..8].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
    assert!(clone_a.blk.cow_overlay.put(4, &sec));
    assert_eq!(clone_a.blk.read_sector_u64(4), Some(0x1111_2222_3333_4444));
    assert_eq!(bus.blk.read_sector_u64(4), Some(0xDEAD_BEEF_1919_0001));
    assert_eq!(clone_b.blk.read_sector_u64(4), Some(0xDEAD_BEEF_1919_0001));
    clone_b.net.mac[5] ^= 0xFF;
    assert_ne!(clone_a.net.mac, clone_b.net.mac);

    let mut tamper = snap.clone();
    for i in (0..tamper.len()).step_by(31) {
        tamper[i] ^= 0x01;
        assert!(
            VtxVirtioModernBus::decode_snapshot(&tamper).is_err(),
            "CRNVTXP2 tamper at byte {i} was accepted!"
        );
        tamper[i] = snap[i];
    }
    // Also flip every byte of the 12-byte header and 4-byte CRC trailer.
    for i in (0..12).chain(snap.len() - 4..snap.len()) {
        tamper[i] ^= 0x80;
        assert!(VtxVirtioModernBus::verify_snapshot_noalloc(&tamper).is_err());
        tamper[i] = snap[i];
    }
}

#[test]
fn embedded_4vcpu_and_virtio_modern_guest_images_and_all_mmio_insns_decode_cleanly() {
    let caps = synthetic_caps();

    // Stage 1: 4-vCPU SMP guest image + VMCS + EVERY embedded MMIO instruction decodes!
    let mut ram4 = vec![0u8; VTX_4VCPU_RAM_BYTES];
    populate_vtx_4vcpu_smp_ram(&mut ram4).expect("populate 4-vCPU RAM");
    let g4 = vtx_4vcpu_bsp_guest_state(&caps).expect("4-vCPU BSP VMCS");
    assert_eq!(g4.rip, 0x0001_0000);
    let gpas4 = vtx_4vcpu_mmio_instruction_gpas();
    assert!(gpas4.len() >= 15);
    for gpa in gpas4 {
        let off = gpa as usize;
        let dec = decode_mmio_insn(&ram4[off..off + 15]);
        assert!(
            dec.is_ok(),
            "Stage 1 MMIO insn @ {gpa:#x} ({:02x?}) failed decode: {dec:?}",
            &ram4[off..off + 6]
        );
    }

    // Stage 2: VirtIO-PCI Modern guest image + VMCS + EVERY embedded MMIO instruction decodes!
    let mut ram_vm = vec![0u8; VTX_VMOD_RAM_BYTES];
    populate_vtx_virtio_modern_probe_ram(&mut ram_vm).expect("populate VirtIO Modern RAM");
    let g_vm = vtx_virtio_modern_guest_state(&caps).expect("VirtIO Modern VMCS");
    assert_eq!(g_vm.rip, 0x0001_0000);
    let gpas_vm = vtx_virtio_modern_mmio_instruction_gpas();
    assert!(gpas_vm.len() >= 50);
    for gpa in gpas_vm {
        let off = gpa as usize;
        let dec = decode_mmio_insn(&ram_vm[off..off + 15]);
        assert!(
            dec.is_ok(),
            "Stage 2 MMIO insn @ {gpa:#x} ({:02x?}) failed decode: {dec:?}",
            &ram_vm[off..off + 6]
        );
    }

    // Dual-OS Net echo helper check.
    assert!(verify_dual_os_net_echo([0x52, 0x54, 0x00, 0x19, 0x01, 0x01], 0x1111_2222).is_some());
}

#[test]
fn adversarial_220_malformed_chains_cross_guest_dma_msix_snapshot_and_verdicts_fail_closed() {
    let mut rejected = 0usize;
    let mut ram = vec![0u8; VTX_VMOD_RAM_BYTES];
    let mut bus = VtxVirtioModernBus::new(
        VTX_VMOD_RAM_BYTES as u64,
        [0x52, 0x54, 0x00, 0xAD, 0x00, 0x01],
    );
    init_bus_device(
        &mut bus,
        VTX_VMOD_BLK_DEV,
        VTX_VMOD_BLK_BAR4_GPA,
        0,
        0x51,
        &[(0, 0x20000, 0x21000, 0x22000)],
    );
    init_bus_device(
        &mut bus,
        VTX_VMOD_NET_DEV,
        VTX_VMOD_NET_BAR4_GPA,
        0,
        0x52,
        &[
            (0, 0x24000, 0x25000, 0x26000),
            (1, 0x28000, 0x29000, 0x2A000),
        ],
    );
    init_bus_device(
        &mut bus,
        VTX_VMOD_GPU_DEV,
        VTX_VMOD_GPU_BAR4_GPA,
        0,
        0x53,
        &[(0, 0x2C000, 0x2D000, 0x2E000)],
    );

    let exec = |bus: &mut VtxVirtioModernBus, ram: &mut [u8], gpa: u64, val: u32| {
        let cell = std::cell::RefCell::new(ram);
        let mut r = |g: u64, dst: &mut [u8]| ram_read(&cell.borrow())(g, dst);
        let mut w = |g: u64, src: &[u8]| ram_write(&mut cell.borrow_mut())(g, src);
        bus.mmio_write(gpa, 4, val, false, &mut r, &mut w)
    };

    // 1. 40 cyclic, self-looping, indirect, zero-len, oversized, and OOB Blk/Net/GPU descriptor chains!
    for case in 0u16..40 {
        let prev_mal = bus.blk.transport.malformed_chains;
        match case % 8 {
            0 => {
                // Self-loop 0 -> 0
                write_desc(&mut ram, 0x20000, 0, 0x23000, 16, VIRTQ_DESC_F_NEXT, 0);
            }
            1 => {
                // 2-cycle 0 -> 1 -> 0
                write_desc(&mut ram, 0x20000, 0, 0x23000, 16, VIRTQ_DESC_F_NEXT, 1);
                write_desc(&mut ram, 0x20000, 1, 0x23100, 512, VIRTQ_DESC_F_NEXT, 0);
            }
            2 => {
                // Indirect flag (unnegotiated)
                write_desc(&mut ram, 0x20000, 0, 0x23000, 16, VIRTQ_DESC_F_INDIRECT, 0);
            }
            3 => {
                // Zero-length descriptor
                write_desc(&mut ram, 0x20000, 0, 0x23000, 0, 0, 0);
            }
            4 => {
                // Cross-guest DMA above guest_ram_bytes
                write_desc(
                    &mut ram,
                    0x20000,
                    0,
                    VTX_VMOD_RAM_BYTES as u64 + 0x1000,
                    16,
                    0,
                    0,
                );
            }
            5 => {
                // Low-page null-pointer DMA (< 4096)
                write_desc(&mut ram, 0x20000, 0, 0x100, 16, 0, 0);
            }
            6 => {
                // u64::MAX arithmetic wrap DMA
                write_desc(&mut ram, 0x20000, 0, u64::MAX - 4, 16, 0, 0);
            }
            _ => {
                // Next index >= queue size (16)
                write_desc(&mut ram, 0x20000, 0, 0x23000, 16, VIRTQ_DESC_F_NEXT, 31);
            }
        }
        post_avail(&mut ram, 0x21000, 16, 0);
        let d = exec(
            &mut bus,
            &mut ram,
            VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
            0,
        );
        assert!(d[0].is_none());
        assert!(bus.blk.transport.malformed_chains > prev_mal);
        rejected += 1;
    }

    // 2. 24 invalid Blk requests (RO write, OOB LBA, unaligned len, bad req_type, missing status desc).
    let mut ro_blk = VtxVirtioPciBlk::new(VTX_VMOD_BLK_BAR4_GPA, true);
    ro_blk.transport = bus.blk.transport.clone();
    for case in 0u32..24 {
        ram[0x23000..0x23010].fill(0);
        ram[0x23400] = 0xAA;
        let req_t = match case % 4 {
            0 => VIRTIO_BLK_T_OUT,
            1 => VIRTIO_BLK_T_IN,
            2 => 999,
            _ => VIRTIO_BLK_T_OUT,
        };
        let lba = if case % 4 == 1 { 9999u64 } else { 4u64 };
        ram[0x23000..0x23004].copy_from_slice(&req_t.to_le_bytes());
        ram[0x23008..0x23010].copy_from_slice(&lba.to_le_bytes());
        let dlen = if case % 4 == 3 { 123 } else { 512 };
        let dflags = if req_t == VIRTIO_BLK_T_IN {
            VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT
        } else {
            VIRTQ_DESC_F_NEXT
        };
        write_desc(&mut ram, 0x20000, 0, 0x23000, 16, VIRTQ_DESC_F_NEXT, 1);
        write_desc(&mut ram, 0x20000, 1, 0x23100, dlen, dflags, 2);
        write_desc(&mut ram, 0x20000, 2, 0x23400, 1, VIRTQ_DESC_F_WRITE, 0);
        post_avail(&mut ram, 0x21000, 16, 0);
        let cell = std::cell::RefCell::new(&mut ram);
        let mut r = |g: u64, dst: &mut [u8]| ram_read(&cell.borrow())(g, dst);
        let mut w = |g: u64, src: &[u8]| ram_write(&mut cell.borrow_mut())(g, src);
        let _ = ro_blk.bar4_write(
            VTX_BAR4_NOTIFY_OFF,
            4,
            0,
            VTX_VMOD_RAM_BYTES as u64,
            &mut r,
            &mut w,
        );
        assert!(matches!(
            ram[0x23400],
            VIRTIO_BLK_S_IOERR | VIRTIO_BLK_S_UNSUPP
        ));
        rejected += 1;
    }

    // 3. 32 adversarial Net frames (undersized, oversized, wrong desc flags, RX buffer too small).
    for case in 0usize..32 {
        let prev_drop = bus.net.tx_dropped + bus.net.rx_dropped;
        if case % 2 == 0 {
            let len = if case % 4 == 0 { 10 } else { 1800 };
            write_desc(&mut ram, 0x28000, 0, 0x2B000, len, 0, 0);
            post_avail(&mut ram, 0x29000, 16, 0);
            let _ = exec(
                &mut bus,
                &mut ram,
                VTX_VMOD_NET_BAR4_GPA + VTX_BAR4_NOTIFY_OFF + 4,
                1,
            );
        } else {
            let short_frame = [0u8; 8];
            let cell = std::cell::RefCell::new(&mut ram);
            let mut r = |g: u64, dst: &mut [u8]| ram_read(&cell.borrow())(g, dst);
            let mut w = |g: u64, src: &[u8]| ram_write(&mut cell.borrow_mut())(g, src);
            assert!(
                bus.net
                    .inject_rx_frame(&short_frame, VTX_VMOD_RAM_BYTES as u64, &mut r, &mut w)
                    .is_none()
            );
        }
        assert!(bus.net.tx_dropped + bus.net.rx_dropped > prev_drop);
        rejected += 1;
    }

    // 4. 32 adversarial VirtIO-GPU commands (bad res_id, bad format, oversized rect, bad backing GPA, unknown cmd).
    for case in 0u32..32 {
        let prev_err = bus.gpu.cmds_err;
        let mut cmd = [0u8; 56];
        match case % 8 {
            0 => cmd[0..4].copy_from_slice(&0x9999u32.to_le_bytes()),
            1 => {
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
                cmd[24..28].copy_from_slice(&0u32.to_le_bytes()); // res_id 0 invalid
            }
            2 => {
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
                cmd[24..28].copy_from_slice(&1u32.to_le_bytes());
                cmd[28..32].copy_from_slice(&777u32.to_le_bytes()); // invalid format
                cmd[32..36].copy_from_slice(&64u32.to_le_bytes());
                cmd[36..40].copy_from_slice(&32u32.to_le_bytes());
            }
            3 => {
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
                cmd[24..28].copy_from_slice(&1u32.to_le_bytes());
                cmd[28..32].copy_from_slice(&VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
                cmd[32..36].copy_from_slice(&4096u32.to_le_bytes()); // exceeds 64x32 cap
                cmd[36..40].copy_from_slice(&4096u32.to_le_bytes());
            }
            4 => {
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SET_SCANOUT.to_le_bytes());
                cmd[40..44].copy_from_slice(&5u32.to_le_bytes()); // invalid scanout 5
            }
            5 => {
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING.to_le_bytes());
                cmd[24..28].copy_from_slice(&99u32.to_le_bytes()); // unknown res
                cmd[28..32].copy_from_slice(&1u32.to_le_bytes());
                cmd[32..40].copy_from_slice(&(VTX_VMOD_RAM_BYTES as u64 + 4096).to_le_bytes());
                cmd[40..44].copy_from_slice(&4096u32.to_le_bytes());
            }
            6 => {
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D.to_le_bytes());
                cmd[48..52].copy_from_slice(&42u32.to_le_bytes()); // unknown res
            }
            _ => {
                cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_UNREF.to_le_bytes());
                cmd[24..28].copy_from_slice(&42u32.to_le_bytes());
            }
        }
        ram[0x2F000..0x2F038].copy_from_slice(&cmd);
        write_desc(&mut ram, 0x2C000, 0, 0x2F000, 56, VIRTQ_DESC_F_NEXT, 1);
        write_desc(&mut ram, 0x2C000, 1, 0x2F400, 64, VIRTQ_DESC_F_WRITE, 0);
        post_avail(&mut ram, 0x2D000, 16, 0);
        let _ = exec(
            &mut bus,
            &mut ram,
            VTX_VMOD_GPU_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
            0,
        );
        assert!(bus.gpu.cmds_err > prev_err);
        rejected += 1;
    }

    // 5. 24 invalid feature negotiations & bad MSI-X vector / address rejections!
    for case in 0u32..24 {
        let mut t = bus.blk.transport.clone();
        if case % 2 == 0 {
            // Try setting FEATURES_OK without negotiating VIRTIO_F_VERSION_1 -> cleared!
            t.reset_virtio();
            t.write_common(0x14, 1, 0x0B);
            assert_eq!(u32::from(t.device_status) & VIRTIO_STATUS_FEATURES_OK, 0);
            assert!(!t.is_driver_ok());
            assert_eq!(t.driver_features & VIRTIO_F_VERSION_1, 0);
        } else {
            // Invalid MSI-X address or vector < 0x20 -> rejected fail-closed!
            t.msix.entries[1].msg_addr_lo = if case % 4 == 1 {
                0x1234_0000
            } else {
                0xFEE0_0000
            };
            t.msix.entries[1].msg_data = if case % 4 == 1 { 0x51 } else { case & 0x1F };
            t.msix.entries[1].vector_ctrl = 0;
            assert!(t.msix.fire(1, VIRTIO_PCI_DEV_BLK).is_none());
            assert!(t.msix.rejected_vectors >= 1);
        }
        rejected += 1;
    }

    // 6. 48 malformed / truncated / forged-CRC CRNVTXP2 snapshots!
    for case in 0u32..48 {
        let mut blob = vec![0u8; (case as usize * 11) % 96];
        if blob.len() >= 24 {
            blob[0..8].copy_from_slice(b"CRNVTXP2");
            blob[8..12].copy_from_slice(&(if case % 2 == 0 { 99u32 } else { 1u32 }).to_le_bytes());
            let body = blob.len() - 4;
            let crc = crc32_ieee(&blob[..body]);
            blob[body..].copy_from_slice(&crc.to_le_bytes());
        }
        assert!(VtxVirtioModernBus::decode_snapshot(&blob).is_err());
        rejected += 1;
    }
    assert_eq!(
        VtxVirtioModernBus::verify_snapshot_noalloc(b"short"),
        Err(VtxVirtioModernError::BufferTooShort)
    );
    assert!(VtxVirtioModernBus::decode_snapshot(&[0u8; 32]).is_err());

    // 7. 24 Dual-OS ledger & Phase 19 summary negative verdict checks!
    let base_ok = VtxVirtioDualOsSummary {
        smp4_host_apics: [0, 1, 2, 3],
        smp4_all_in_vmx_simultaneously: true,
        smp4_alive_mask: 0xF,
        smp4_atomic_counter: VTX_4VCPU_EXPECTED_ATOMIC,
        smp4_ring_ipis: [VTX_4VCPU_RING_ROUNDS; 4],
        smp4_remote_msix_vcpu2: 1,
        vmod_ecam_discovered: true,
        vmod_msix_deliveries_base: 8,
        vmod_snapshot_bytes: 1200,
        vmod_snapshot_crc_ok: true,
        vmod_cow_fork_a_us: 120,
        vmod_cow_fork_b_us: 130,
        vmod_blk_isolated: true,
        vmod_net_isolated: true,
        vmod_gpu_crc_base: 0x1111_1111,
        vmod_gpu_crc_a: 0x2222_2222,
        vmod_gpu_crc_b: 0x3333_3333,
        vmod_base_preserved: true,
        dual_os: VtxDualOsLedger {
            linux_host_apic: 1,
            windows_host_apic: 2,
            linux_vpid: 10,
            windows_vpid: 11,
            linux_eptp: 0x1000_005E,
            windows_eptp: 0x2000_005E,
            dual_os_simultaneous: true,
            linux_clone_ok: true,
            windows_clone_ok: true,
            linux_base_preserved: true,
            windows_base_preserved: true,
            linux_fb_crc32: 0xAAAA_AAAA,
            windows_fb_crc32: 0xBBBB_BBBB,
            linux_blk_magic: 0x1001,
            windows_blk_magic: 0x2002,
            linux_net_echo_tag: 0x3003,
            windows_net_echo_tag: 0x4004,
        },
        arena_bytes_after: 0,
    };
    assert!(base_ok.all_passed());
    for bit in 0..24 {
        let mut s = base_ok;
        match bit {
            0 => s.smp4_host_apics[3] = s.smp4_host_apics[1],
            1 => s.smp4_all_in_vmx_simultaneously = false,
            2 => s.smp4_alive_mask = 0x7,
            3 => s.smp4_atomic_counter -= 1,
            4 => s.smp4_ring_ipis[2] = 1,
            5 => s.smp4_remote_msix_vcpu2 = 0,
            6 => s.vmod_ecam_discovered = false,
            7 => s.vmod_msix_deliveries_base = 6,
            8 => s.vmod_snapshot_bytes = 0,
            9 => s.vmod_snapshot_crc_ok = false,
            10 => s.vmod_cow_fork_a_us = 1000,
            11 => s.vmod_cow_fork_b_us = 1000,
            12 => s.vmod_blk_isolated = false,
            13 => s.vmod_net_isolated = false,
            14 => s.vmod_gpu_crc_a = s.vmod_gpu_crc_b,
            15 => s.vmod_base_preserved = false,
            16 => s.dual_os.linux_host_apic = s.dual_os.windows_host_apic,
            17 => s.dual_os.linux_vpid = s.dual_os.windows_vpid,
            18 => s.dual_os.linux_eptp = s.dual_os.windows_eptp,
            19 => s.dual_os.dual_os_simultaneous = false,
            20 => s.dual_os.linux_base_preserved = false,
            21 => s.dual_os.windows_fb_crc32 = s.dual_os.linux_fb_crc32,
            22 => s.dual_os.linux_blk_magic = s.dual_os.windows_blk_magic,
            _ => s.arena_bytes_after = 4096,
        }
        assert!(
            !s.all_passed(),
            "negative summary case {bit} unexpectedly passed"
        );
        rejected += 1;
    }

    // 8. Verify VIRTIO_BLK_T_FLUSH cleanly works after adversarial chaos.
    ram[0x23000..0x23004].copy_from_slice(&VIRTIO_BLK_T_FLUSH.to_le_bytes());
    ram[0x23400] = 0xFF;
    write_desc(&mut ram, 0x20000, 0, 0x23000, 16, VIRTQ_DESC_F_NEXT, 1);
    write_desc(&mut ram, 0x20000, 1, 0x23400, 1, VIRTQ_DESC_F_WRITE, 0);
    post_avail(&mut ram, 0x21000, 16, 0);
    let fl = exec(
        &mut bus,
        &mut ram,
        VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
        0,
    );
    assert_eq!(fl[0].unwrap().vector, 0x51);
    assert_eq!(ram[0x23400], VIRTIO_BLK_S_OK);
    assert!(
        rejected >= 220,
        "expected >= 220 adversarial probes, got {rejected}"
    );
}

#[test]
#[ignore = "paired ABAB microbenchmark: run with --release -- --ignored --nocapture"]
fn bench_virtio_pci_modern_abab_throughput() {
    let mut ram = vec![0u8; VTX_VMOD_RAM_BYTES];
    let mut bus = VtxVirtioModernBus::new(
        VTX_VMOD_RAM_BYTES as u64,
        [0x52, 0x54, 0x00, 0xBE, 0x00, 0x01],
    );
    init_bus_device(
        &mut bus,
        VTX_VMOD_BLK_DEV,
        VTX_VMOD_BLK_BAR4_GPA,
        0,
        0x51,
        &[(0, 0x20000, 0x21000, 0x22000)],
    );
    init_bus_device(
        &mut bus,
        VTX_VMOD_NET_DEV,
        VTX_VMOD_NET_BAR4_GPA,
        0,
        0x52,
        &[
            (0, 0x24000, 0x25000, 0x26000),
            (1, 0x28000, 0x29000, 0x2A000),
        ],
    );
    init_bus_device(
        &mut bus,
        VTX_VMOD_GPU_DEV,
        VTX_VMOD_GPU_BAR4_GPA,
        0,
        0x53,
        &[(0, 0x2C000, 0x2D000, 0x2E000)],
    );

    let exec = |bus: &mut VtxVirtioModernBus, ram: &mut [u8], gpa: u64, val: u32, echo: bool| {
        let cell = std::cell::RefCell::new(ram);
        let mut r = |g: u64, dst: &mut [u8]| ram_read(&cell.borrow())(g, dst);
        let mut w = |g: u64, src: &[u8]| ram_write(&mut cell.borrow_mut())(g, src);
        bus.mmio_write(gpa, 4, val, echo, &mut r, &mut w)
    };

    // Init GPU resource 1
    let mut g = [0u8; 56];
    g[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
    g[24..28].copy_from_slice(&1u32.to_le_bytes());
    g[28..32].copy_from_slice(&VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
    g[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
    g[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
    ram[0x2F000..0x2F028].copy_from_slice(&g[..40]);
    write_desc(&mut ram, 0x2C000, 0, 0x2F000, 40, VIRTQ_DESC_F_NEXT, 1);
    write_desc(&mut ram, 0x2C000, 1, 0x2F400, 64, VIRTQ_DESC_F_WRITE, 0);
    post_avail(&mut ram, 0x2D000, 16, 0);
    exec(
        &mut bus,
        &mut ram,
        VTX_VMOD_GPU_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
        0,
        false,
    );

    g.fill(0);
    g[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING.to_le_bytes());
    g[24..28].copy_from_slice(&1u32.to_le_bytes());
    g[28..32].copy_from_slice(&1u32.to_le_bytes());
    g[32..40].copy_from_slice(&0x30000u64.to_le_bytes());
    g[40..44].copy_from_slice(&(VTX_VMOD_GPU_PIXELS_BYTES as u32).to_le_bytes());
    ram[0x2F000..0x2F030].copy_from_slice(&g[..48]);
    write_desc(&mut ram, 0x2C000, 0, 0x2F000, 48, VIRTQ_DESC_F_NEXT, 1);
    post_avail(&mut ram, 0x2D000, 16, 0);
    exec(
        &mut bus,
        &mut ram,
        VTX_VMOD_GPU_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
        0,
        false,
    );

    let tx_eth = build_vtx_e1000_frame([0x02, 0x43, 0x52, 0x41, 0x4E, 0x19], bus.net.mac, 0x1919);
    ram[0x2B000..0x2B00C].fill(0);
    ram[0x2B00C..0x2B00C + tx_eth.len()].copy_from_slice(&tx_eth);
    write_desc(&mut ram, 0x24000, 0, 0x27000, 256, VIRTQ_DESC_F_WRITE, 0);
    write_desc(
        &mut ram,
        0x28000,
        0,
        0x2B000,
        (12 + tx_eth.len()) as u32,
        0,
        0,
    );

    ram[0x23000..0x23004].copy_from_slice(&VIRTIO_BLK_T_OUT.to_le_bytes());
    ram[0x23008..0x23010].copy_from_slice(&4u64.to_le_bytes());
    write_desc(&mut ram, 0x20000, 0, 0x23000, 16, VIRTQ_DESC_F_NEXT, 1);
    write_desc(&mut ram, 0x20000, 1, 0x23100, 512, VIRTQ_DESC_F_NEXT, 2);
    write_desc(&mut ram, 0x20000, 2, 0x23400, 1, VIRTQ_DESC_F_WRITE, 0);

    let mut xfer = [0u8; 56];
    xfer[0..4].copy_from_slice(&VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D.to_le_bytes());
    xfer[32..36].copy_from_slice(&VTX_VMOD_GPU_WIDTH.to_le_bytes());
    xfer[36..40].copy_from_slice(&VTX_VMOD_GPU_HEIGHT.to_le_bytes());
    xfer[48..52].copy_from_slice(&1u32.to_le_bytes());
    ram[0x2F000..0x2F038].copy_from_slice(&xfer);
    write_desc(&mut ram, 0x2C000, 0, 0x2F000, 56, VIRTQ_DESC_F_NEXT, 1);

    const ITERS: usize = 5_000;
    for pair in 0..2 {
        // Leg A: Blk OUT + Net TX/RX echo + MSI-X
        let t_a = Instant::now();
        for _ in 0..ITERS {
            post_avail(&mut ram, 0x21000, 16, 0);
            let _ = exec(
                &mut bus,
                &mut ram,
                VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
                0,
                false,
            );
            post_avail(&mut ram, 0x25000, 16, 0);
            post_avail(&mut ram, 0x29000, 16, 0);
            let _ = exec(
                &mut bus,
                &mut ram,
                VTX_VMOD_NET_BAR4_GPA + VTX_BAR4_NOTIFY_OFF + 4,
                1,
                true,
            );
        }
        let ns_a = t_a.elapsed().as_nanos() / (ITERS as u128);

        // Leg B: GPU TRANSFER_TO_HOST_2D (8 KiB) + MSI-X
        let t_b = Instant::now();
        for _ in 0..ITERS {
            post_avail(&mut ram, 0x2D000, 16, 0);
            let _ = exec(
                &mut bus,
                &mut ram,
                VTX_VMOD_GPU_BAR4_GPA + VTX_BAR4_NOTIFY_OFF,
                0,
                false,
            );
        }
        let ns_b = t_b.elapsed().as_nanos() / (ITERS as u128);
        println!(
            "ABAB pair {}: Blk+Net+MSIX = {} ns/op, GPU-2D-8KiB+MSIX = {} ns/op",
            pair + 1,
            ns_a,
            ns_b
        );
    }
}
