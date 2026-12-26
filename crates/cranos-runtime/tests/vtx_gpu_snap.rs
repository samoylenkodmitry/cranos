use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::vtx_gpu_snap::{
    VIRTIO_DEVICE_ID_GPU, VIRTIO_GPU_CAPSET_VENUS, VIRTIO_GPU_CAPSET_VIRGL2,
    VIRTIO_GPU_CMD_GET_CAPSET, VIRTIO_GPU_CMD_GET_CAPSET_INFO, VIRTIO_GPU_CMD_GET_DISPLAY_INFO,
    VIRTIO_GPU_CMD_MOVE_CURSOR, VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING,
    VIRTIO_GPU_CMD_RESOURCE_CREATE_2D, VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING,
    VIRTIO_GPU_CMD_RESOURCE_FLUSH, VIRTIO_GPU_CMD_RESOURCE_UNREF, VIRTIO_GPU_CMD_SET_SCANOUT,
    VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D, VIRTIO_GPU_CMD_UPDATE_CURSOR, VIRTIO_GPU_F_CONTEXT_INIT,
    VIRTIO_GPU_F_VIRGL, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
    VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID, VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID,
    VIRTIO_GPU_RESP_OK_CAPSET, VIRTIO_GPU_RESP_OK_CAPSET_INFO, VIRTIO_GPU_RESP_OK_DISPLAY_INFO,
    VIRTIO_GPU_RESP_OK_NODATA, VTX_GPU_GSI, VTX_GPU_MMIO_GPA, VTX_GPU_QUEUE_CONTROL,
    VTX_GPU_QUEUE_CURSOR, VTX_GPU_SNAPSHOT_MAGIC, VTX_GPU_SNAPSHOT_VERSION, VTX_GS_BASE_BANNER,
    VTX_GS_BASE_SENTINEL, VTX_GS_RELOAD_BANNER, VTX_GS_RELOAD_TAG, VTX_GS_VMCALL_CHECKPOINT,
    VTX_GS_VMCALL_DONE, VTX_GS_VMCALL_GPU_FRAME, VTX_PERSISTED_ZYGOTE_MAGIC,
    VTX_PERSISTED_ZYGOTE_VERSION, VtxGpuBackingEntry, VtxGpuRect, VtxGpuSnapProbeSummary,
    VtxPersistedZygote, VtxPersistedZygoteError, VtxVirtioGpu, VtxVirtioGpuSnapshot,
    VtxVirtioGpuSnapshotError, build_vtx_gpu_snap_init_elf, build_vtx_gpu_snap_initramfs,
    expected_gpu_snap_frame_crcs,
};
use cranos_runtime::vtx_net_fb::{
    VTX_FB_PROBE_HEIGHT, VTX_FB_PROBE_WIDTH, build_expected_probe_fb_surface,
};
use cranos_runtime::vtx_virtio::{
    REG_CONFIG_BASE, REG_DEVICE_FEATURES, REG_DEVICE_FEATURES_SEL, REG_DEVICE_ID,
    REG_DRIVER_FEATURES, REG_DRIVER_FEATURES_SEL, REG_INTERRUPT_ACK, REG_INTERRUPT_STATUS,
    REG_MAGIC_VALUE, REG_QUEUE_DESC_LOW, REG_QUEUE_DEVICE_LOW, REG_QUEUE_DRIVER_LOW,
    REG_QUEUE_NOTIFY, REG_QUEUE_NUM, REG_QUEUE_NUM_MAX, REG_QUEUE_READY, REG_QUEUE_SEL, REG_STATUS,
    REG_VERSION, VIRTIO_F_VERSION_1, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VERSION_MODERN,
    VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK, VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE,
};

struct CountingAlloc;

static TRACKING_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed)
            && TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false)
        {
            let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

const RAM_BYTES: usize = 64 * 1024;
const CTRL_DESC_GPA: u64 = 0x1000;
const CTRL_AVAIL_GPA: u64 = 0x1400;
const CTRL_USED_GPA: u64 = 0x1800;
const CUR_DESC_GPA: u64 = 0x2000;
const CUR_AVAIL_GPA: u64 = 0x2400;
const CUR_USED_GPA: u64 = 0x2800;
const REQ_BUF_GPA: u64 = 0x3000;
const RESP_BUF_GPA: u64 = 0x4000;
const FB_PAGE0_GPA: u64 = 0x8000;
const FB_PAGE1_GPA: u64 = 0xA000;

fn mem_read(ram: &RefCell<Vec<u8>>, gpa: u64, dst: &mut [u8]) -> bool {
    let ram = ram.borrow();
    let Ok(off) = usize::try_from(gpa) else {
        return false;
    };
    let Some(end) = off.checked_add(dst.len()) else {
        return false;
    };
    if end > ram.len() {
        return false;
    }
    dst.copy_from_slice(&ram[off..end]);
    true
}

fn mem_write(ram: &RefCell<Vec<u8>>, gpa: u64, src: &[u8]) -> bool {
    let mut ram = ram.borrow_mut();
    let Ok(off) = usize::try_from(gpa) else {
        return false;
    };
    let Some(end) = off.checked_add(src.len()) else {
        return false;
    };
    if end > ram.len() {
        return false;
    }
    ram[off..end].copy_from_slice(src);
    true
}

fn setup_ready_gpu() -> (VtxVirtioGpu, RefCell<Vec<u8>>) {
    let mut gpu = VtxVirtioGpu::new(
        VTX_GPU_MMIO_GPA,
        VTX_GPU_GSI,
        VTX_FB_PROBE_WIDTH,
        VTX_FB_PROBE_HEIGHT,
    );
    assert_eq!(gpu.mmio_read(REG_MAGIC_VALUE, 4), VIRTIO_MMIO_MAGIC);
    assert_eq!(gpu.mmio_read(REG_VERSION, 4), VIRTIO_MMIO_VERSION_MODERN);
    assert_eq!(gpu.mmio_read(REG_DEVICE_ID, 4), VIRTIO_DEVICE_ID_GPU);
    // Config: num_scanouts=1, num_capsets=2.
    assert_eq!(gpu.mmio_read(REG_CONFIG_BASE + 8, 4), 1);
    assert_eq!(gpu.mmio_read(REG_CONFIG_BASE + 12, 4), 2);

    gpu.mmio_write(REG_STATUS, 4, VIRTIO_STATUS_ACKNOWLEDGE);
    gpu.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER,
    );
    gpu.mmio_write(REG_DEVICE_FEATURES_SEL, 4, 0);
    let f0 = gpu.mmio_read(REG_DEVICE_FEATURES, 4);
    assert_eq!(
        u64::from(f0) & (VIRTIO_GPU_F_VIRGL | VIRTIO_GPU_F_CONTEXT_INIT),
        VIRTIO_GPU_F_VIRGL | VIRTIO_GPU_F_CONTEXT_INIT
    );
    gpu.mmio_write(REG_DEVICE_FEATURES_SEL, 4, 1);
    assert_eq!(
        gpu.mmio_read(REG_DEVICE_FEATURES, 4),
        (VIRTIO_F_VERSION_1 >> 32) as u32
    );
    gpu.mmio_write(REG_DRIVER_FEATURES_SEL, 4, 0);
    gpu.mmio_write(REG_DRIVER_FEATURES, 4, f0);
    gpu.mmio_write(REG_DRIVER_FEATURES_SEL, 4, 1);
    gpu.mmio_write(REG_DRIVER_FEATURES, 4, (VIRTIO_F_VERSION_1 >> 32) as u32);
    gpu.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK,
    );

    for (q, desc, avail, used) in [
        (
            VTX_GPU_QUEUE_CONTROL,
            CTRL_DESC_GPA,
            CTRL_AVAIL_GPA,
            CTRL_USED_GPA,
        ),
        (
            VTX_GPU_QUEUE_CURSOR,
            CUR_DESC_GPA,
            CUR_AVAIL_GPA,
            CUR_USED_GPA,
        ),
    ] {
        gpu.mmio_write(REG_QUEUE_SEL, 4, q);
        assert_eq!(gpu.mmio_read(REG_QUEUE_NUM_MAX, 4), 64);
        gpu.mmio_write(REG_QUEUE_NUM, 4, 16);
        gpu.mmio_write(REG_QUEUE_DESC_LOW, 4, desc as u32);
        gpu.mmio_write(REG_QUEUE_DRIVER_LOW, 4, avail as u32);
        gpu.mmio_write(REG_QUEUE_DEVICE_LOW, 4, used as u32);
        gpu.mmio_write(REG_QUEUE_READY, 4, 1);
    }

    gpu.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE
            | VIRTIO_STATUS_DRIVER
            | VIRTIO_STATUS_FEATURES_OK
            | VIRTIO_STATUS_DRIVER_OK,
    );
    (gpu, RefCell::new(vec![0u8; RAM_BYTES]))
}

fn submit_gpu_cmd(
    gpu: &mut VtxVirtioGpu,
    ram: &RefCell<Vec<u8>>,
    avail_idx: &mut u16,
    req: &[u8],
    resp_cap: u32,
) -> (u32, Vec<u8>) {
    assert!(mem_write(ram, REQ_BUF_GPA, req));
    let mut d0 = [0u8; 16];
    d0[0..8].copy_from_slice(&REQ_BUF_GPA.to_le_bytes());
    d0[8..12].copy_from_slice(&(req.len() as u32).to_le_bytes());
    d0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
    d0[14..16].copy_from_slice(&1u16.to_le_bytes());
    assert!(mem_write(ram, CTRL_DESC_GPA, &d0));

    let mut d1 = [0u8; 16];
    d1[0..8].copy_from_slice(&RESP_BUF_GPA.to_le_bytes());
    d1[8..12].copy_from_slice(&resp_cap.to_le_bytes());
    d1[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
    assert!(mem_write(ram, CTRL_DESC_GPA + 16, &d1));

    let slot = u64::from(*avail_idx % 16);
    assert!(mem_write(
        ram,
        CTRL_AVAIL_GPA + 4 + slot * 2,
        &0u16.to_le_bytes()
    ));
    *avail_idx = avail_idx.wrapping_add(1);
    assert!(mem_write(ram, CTRL_AVAIL_GPA + 2, &avail_idx.to_le_bytes()));

    let eff = gpu.mmio_write(REG_QUEUE_NOTIFY, 4, VTX_GPU_QUEUE_CONTROL);
    assert_eq!(eff.notify_queue, Some(VTX_GPU_QUEUE_CONTROL));
    let res = gpu.process_control_queue(|g, d| mem_read(ram, g, d), |g, s| mem_write(ram, g, s));
    assert_eq!(res.processed, 1);
    assert_eq!(res.malformed, 0);
    assert!(res.irq_level);
    assert_eq!(gpu.mmio_read(REG_INTERRUPT_STATUS, 4), 1);
    assert!(!gpu.mmio_write(REG_INTERRUPT_ACK, 4, 1).irq_level);

    let mut resp = vec![0u8; resp_cap as usize];
    assert!(mem_read(ram, RESP_BUF_GPA, &mut resp));
    let code = u32::from_le_bytes(resp[0..4].try_into().unwrap());
    (code, resp)
}

#[test]
fn virtio_gpu_2d_pipeline_capsets_cursor_and_zero_alloc_transfer_flush() {
    let (mut gpu, ram) = setup_ready_gpu();
    let mut avail = 0u16;

    // 1. GET_DISPLAY_INFO reports 64x32 scanout 0 enabled.
    let mut hdr = [0u8; 24];
    hdr[0..4].copy_from_slice(&VIRTIO_GPU_CMD_GET_DISPLAY_INFO.to_le_bytes());
    let (code, disp) = submit_gpu_cmd(&mut gpu, &ram, &mut avail, &hdr, 408);
    assert_eq!(code, VIRTIO_GPU_RESP_OK_DISPLAY_INFO);
    assert_eq!(
        u32::from_le_bytes(disp[32..36].try_into().unwrap()),
        VTX_FB_PROBE_WIDTH
    );
    assert_eq!(
        u32::from_le_bytes(disp[36..40].try_into().unwrap()),
        VTX_FB_PROBE_HEIGHT
    );
    assert_eq!(u32::from_le_bytes(disp[40..44].try_into().unwrap()), 1);

    // 2. GET_CAPSET_INFO + GET_CAPSET for both VirGL2 (idx 0) and Venus (idx 1).
    for (idx, exp_id, exp_ver) in [
        (0u32, VIRTIO_GPU_CAPSET_VIRGL2, 2u32),
        (1u32, VIRTIO_GPU_CAPSET_VENUS, 1u32),
    ] {
        let mut q = [0u8; 32];
        q[0..4].copy_from_slice(&VIRTIO_GPU_CMD_GET_CAPSET_INFO.to_le_bytes());
        q[24..28].copy_from_slice(&idx.to_le_bytes());
        let (c, r) = submit_gpu_cmd(&mut gpu, &ram, &mut avail, &q, 40);
        assert_eq!(c, VIRTIO_GPU_RESP_OK_CAPSET_INFO);
        assert_eq!(u32::from_le_bytes(r[24..28].try_into().unwrap()), exp_id);
        assert_eq!(u32::from_le_bytes(r[28..32].try_into().unwrap()), exp_ver);

        let mut g = [0u8; 32];
        g[0..4].copy_from_slice(&VIRTIO_GPU_CMD_GET_CAPSET.to_le_bytes());
        g[24..28].copy_from_slice(&exp_id.to_le_bytes());
        g[28..32].copy_from_slice(&exp_ver.to_le_bytes());
        let (gc, gr) = submit_gpu_cmd(&mut gpu, &ram, &mut avail, &g, 56);
        assert_eq!(gc, VIRTIO_GPU_RESP_OK_CAPSET);
        assert_eq!(u32::from_le_bytes(gr[24..28].try_into().unwrap()), exp_id);
    }

    // 3. RESOURCE_CREATE_2D + scatter-gather ATTACH_BACKING across 2 disjoint 4 KiB pages + SET_SCANOUT.
    let (fb_bytes, exp_crc, exp_nonzero) = build_expected_probe_fb_surface();
    assert!(mem_write(&ram, FB_PAGE0_GPA, &fb_bytes[..4096]));
    assert!(mem_write(&ram, FB_PAGE1_GPA, &fb_bytes[4096..8192]));

    let mut create = [0u8; 40];
    create[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
    create[24..28].copy_from_slice(&1u32.to_le_bytes());
    create[28..32].copy_from_slice(&VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM.to_le_bytes());
    create[32..36].copy_from_slice(&VTX_FB_PROBE_WIDTH.to_le_bytes());
    create[36..40].copy_from_slice(&VTX_FB_PROBE_HEIGHT.to_le_bytes());
    assert_eq!(
        submit_gpu_cmd(&mut gpu, &ram, &mut avail, &create, 24).0,
        VIRTIO_GPU_RESP_OK_NODATA
    );

    let mut attach = [0u8; 32 + 32];
    attach[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING.to_le_bytes());
    attach[24..28].copy_from_slice(&1u32.to_le_bytes());
    attach[28..32].copy_from_slice(&2u32.to_le_bytes());
    attach[32..40].copy_from_slice(&FB_PAGE0_GPA.to_le_bytes());
    attach[40..44].copy_from_slice(&4096u32.to_le_bytes());
    attach[48..56].copy_from_slice(&FB_PAGE1_GPA.to_le_bytes());
    attach[56..60].copy_from_slice(&4096u32.to_le_bytes());
    assert_eq!(
        submit_gpu_cmd(&mut gpu, &ram, &mut avail, &attach, 24).0,
        VIRTIO_GPU_RESP_OK_NODATA
    );

    let mut scanout = [0u8; 48];
    scanout[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SET_SCANOUT.to_le_bytes());
    scanout[32..36].copy_from_slice(&VTX_FB_PROBE_WIDTH.to_le_bytes());
    scanout[36..40].copy_from_slice(&VTX_FB_PROBE_HEIGHT.to_le_bytes());
    scanout[40..44].copy_from_slice(&0u32.to_le_bytes());
    scanout[44..48].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        submit_gpu_cmd(&mut gpu, &ram, &mut avail, &scanout, 24).0,
        VIRTIO_GPU_RESP_OK_NODATA
    );
    assert_eq!(gpu.scanout_resource_id(), 1);

    // 4. Prove ZERO heap allocations on steady-state TRANSFER_TO_HOST_2D + RESOURCE_FLUSH!
    let mut xfer = [0u8; 56];
    xfer[0..4].copy_from_slice(&VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D.to_le_bytes());
    xfer[32..36].copy_from_slice(&VTX_FB_PROBE_WIDTH.to_le_bytes());
    xfer[36..40].copy_from_slice(&VTX_FB_PROBE_HEIGHT.to_le_bytes());
    xfer[48..52].copy_from_slice(&1u32.to_le_bytes());

    let mut flush = [0u8; 48];
    flush[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_FLUSH.to_le_bytes());
    flush[32..36].copy_from_slice(&VTX_FB_PROBE_WIDTH.to_le_bytes());
    flush[36..40].copy_from_slice(&VTX_FB_PROBE_HEIGHT.to_le_bytes());
    flush[40..44].copy_from_slice(&1u32.to_le_bytes());

    // Queue both commands back-to-back in guest descriptors before turning on allocation tracker.
    let req2_gpa = REQ_BUF_GPA + 0x100;
    let resp2_gpa = RESP_BUF_GPA + 0x100;
    assert!(mem_write(&ram, REQ_BUF_GPA, &xfer));
    assert!(mem_write(&ram, req2_gpa, &flush));
    for (desc_i, (rq, rlen, rs)) in [
        (0u64, (REQ_BUF_GPA, 56u32, RESP_BUF_GPA)),
        (2u64, (req2_gpa, 48u32, resp2_gpa)),
    ] {
        let mut d0 = [0u8; 16];
        d0[0..8].copy_from_slice(&rq.to_le_bytes());
        d0[8..12].copy_from_slice(&rlen.to_le_bytes());
        d0[12..14].copy_from_slice(&VIRTQ_DESC_F_NEXT.to_le_bytes());
        d0[14..16].copy_from_slice(&((desc_i + 1) as u16).to_le_bytes());
        assert!(mem_write(&ram, CTRL_DESC_GPA + desc_i * 16, &d0));

        let mut d1 = [0u8; 16];
        d1[0..8].copy_from_slice(&rs.to_le_bytes());
        d1[8..12].copy_from_slice(&24u32.to_le_bytes());
        d1[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
        assert!(mem_write(&ram, CTRL_DESC_GPA + (desc_i + 1) * 16, &d1));

        let slot = u64::from(avail % 16);
        assert!(mem_write(
            &ram,
            CTRL_AVAIL_GPA + 4 + slot * 2,
            &(desc_i as u16).to_le_bytes()
        ));
        avail = avail.wrapping_add(1);
    }
    assert!(mem_write(&ram, CTRL_AVAIL_GPA + 2, &avail.to_le_bytes()));

    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_THIS_THREAD.with(|t| t.set(true));
    TRACKING_ACTIVE.store(true, Ordering::SeqCst);
    let batch =
        gpu.process_control_queue(|g, d| mem_read(&ram, g, d), |g, s| mem_write(&ram, g, s));
    TRACKING_ACTIVE.store(false, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|t| t.set(false));

    assert_eq!(THREAD_ALLOC_COUNT.with(Cell::get), 0);
    assert_eq!(batch.processed, 2);
    assert_eq!(batch.malformed, 0);
    let fl = gpu.last_flush().expect("validated flush");
    assert_eq!(fl.crc32, exp_crc);
    assert_eq!(fl.nonzero_pixels, exp_nonzero);
    assert_eq!(fl.flush_seq, 1);

    // 5. Cursor queue update + move, then DETACH_BACKING + UNREF.
    let mut cur_idx = 0u16;
    for (cmd, x, y) in [
        (VIRTIO_GPU_CMD_UPDATE_CURSOR, 12u32, 8u32),
        (VIRTIO_GPU_CMD_MOVE_CURSOR, 20u32, 16u32),
    ] {
        let mut creq = [0u8; 56];
        creq[0..4].copy_from_slice(&cmd.to_le_bytes());
        creq[28..32].copy_from_slice(&x.to_le_bytes());
        creq[32..36].copy_from_slice(&y.to_le_bytes());
        creq[40..44].copy_from_slice(&1u32.to_le_bytes());
        assert!(mem_write(&ram, REQ_BUF_GPA, &creq));
        let mut d0 = [0u8; 16];
        d0[0..8].copy_from_slice(&REQ_BUF_GPA.to_le_bytes());
        d0[8..12].copy_from_slice(&56u32.to_le_bytes());
        assert!(mem_write(&ram, CUR_DESC_GPA, &d0));
        let slot = u64::from(cur_idx % 16);
        assert!(mem_write(
            &ram,
            CUR_AVAIL_GPA + 4 + slot * 2,
            &0u16.to_le_bytes()
        ));
        cur_idx = cur_idx.wrapping_add(1);
        assert!(mem_write(&ram, CUR_AVAIL_GPA + 2, &cur_idx.to_le_bytes()));
        let cr =
            gpu.process_cursor_queue(|g, d| mem_read(&ram, g, d), |g, s| mem_write(&ram, g, s));
        assert_eq!(cr.processed, 1);
    }
    assert_eq!(gpu.stats().cursor_updates_ok, 2);

    let mut detach = [0u8; 32];
    detach[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_DETACH_BACKING.to_le_bytes());
    detach[24..28].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        submit_gpu_cmd(&mut gpu, &ram, &mut avail, &detach, 24).0,
        VIRTIO_GPU_RESP_OK_NODATA
    );
    let mut unref = [0u8; 32];
    unref[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_UNREF.to_le_bytes());
    unref[24..28].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        submit_gpu_cmd(&mut gpu, &ram, &mut avail, &unref, 24).0,
        VIRTIO_GPU_RESP_OK_NODATA
    );
    assert_eq!(gpu.scanout_resource_id(), 0);
}

#[test]
fn adversarial_128_malformed_oob_invalid_resource_and_cyclic_gpu_probes_rejected() {
    let (mut gpu, ram) = setup_ready_gpu();

    // Invalid resource IDs, formats, rects, backing entries, scanouts -> fail closed.
    assert_eq!(
        gpu.resource_create_2d(0, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM, 64, 32),
        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID
    );
    assert_eq!(
        gpu.resource_create_2d(1, 999, 64, 32),
        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER
    );
    assert_eq!(
        gpu.resource_create_2d(1, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM, 0, 32),
        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER
    );
    assert_eq!(
        gpu.resource_create_2d(1, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM, 64, 32),
        VIRTIO_GPU_RESP_OK_NODATA
    );
    assert_eq!(
        gpu.resource_create_2d(1, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM, 64, 32),
        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID
    );
    assert_eq!(
        gpu.set_scanout(
            9,
            1,
            VtxGpuRect {
                x: 0,
                y: 0,
                width: 64,
                height: 32
            }
        ),
        VIRTIO_GPU_RESP_ERR_INVALID_SCANOUT_ID
    );
    assert_eq!(
        gpu.set_scanout(
            0,
            1,
            VtxGpuRect {
                x: 1,
                y: 0,
                width: 64,
                height: 32
            }
        ),
        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER
    );
    assert_eq!(
        gpu.resource_attach_backing(
            1,
            &[VtxGpuBackingEntry {
                addr: 0,
                length: 8192
            }]
        ),
        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER
    );
    assert_eq!(
        gpu.resource_attach_backing(
            1,
            &[VtxGpuBackingEntry {
                addr: 0x8000,
                length: 128
            }]
        ),
        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER
    );
    assert_eq!(
        gpu.transfer_to_host_2d(
            1,
            VtxGpuRect {
                x: 0,
                y: 0,
                width: 64,
                height: 32
            },
            0,
            |_, _| true
        ),
        VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER // no backing attached
    );
    assert_eq!(
        gpu.resource_flush(
            99,
            VtxGpuRect {
                x: 0,
                y: 0,
                width: 8,
                height: 8
            }
        ),
        VIRTIO_GPU_RESP_ERR_INVALID_RESOURCE_ID
    );

    // 128 adversarial malformed / cyclic / OOB / indirect / truncated controlq chains.
    let mut avail = 0u16;
    for case in 0..128u32 {
        let mut head = 0u16;
        let (addr, len, flags, next) = match case % 6 {
            0 => (REQ_BUF_GPA, 32u32, VIRTQ_DESC_F_NEXT, 0u16), // self-cycle
            1 => (0xFFFF_FFFF_0000u64, 32, VIRTQ_DESC_F_WRITE, 0), // OOB GPA
            2 => (REQ_BUF_GPA, 32, VIRTQ_DESC_F_INDIRECT, 0),   // indirect
            3 => (REQ_BUF_GPA, 8, 0, 0),                        // truncated (< 24B ctrl_hdr)
            4 => (0u64, 0, 0, 0),                               // zero addr/len
            _ => {
                head = 99; // OOB head
                (REQ_BUF_GPA, 32, 0, 0)
            }
        };
        let mut desc = [0u8; 16];
        desc[0..8].copy_from_slice(&addr.to_le_bytes());
        desc[8..12].copy_from_slice(&len.to_le_bytes());
        desc[12..14].copy_from_slice(&flags.to_le_bytes());
        desc[14..16].copy_from_slice(&next.to_le_bytes());
        assert!(mem_write(&ram, CTRL_DESC_GPA, &desc));
        let slot = u64::from(avail % 16);
        assert!(mem_write(
            &ram,
            CTRL_AVAIL_GPA + 4 + slot * 2,
            &head.to_le_bytes()
        ));
        avail = avail.wrapping_add(1);
        assert!(mem_write(&ram, CTRL_AVAIL_GPA + 2, &avail.to_le_bytes()));

        let res =
            gpu.process_control_queue(|g, d| mem_read(&ram, g, d), |g, s| mem_write(&ram, g, s));
        assert_eq!(res.processed, 0);
        assert_eq!(res.malformed, 1);
    }
    assert_eq!(gpu.stats().malformed_chains, 128);
}

#[test]
fn crnvtxg1_crnvtxp1_tamper_zero_page_elision_and_initramfs_are_valid() {
    // 1. CRNVTXG1 GPU snapshot round-trip + every-byte CRC32 tamper rejection.
    let (mut gpu, _) = setup_ready_gpu();
    assert_eq!(
        gpu.resource_create_2d(1, VIRTIO_GPU_FORMAT_R8G8B8A8_UNORM, 16, 8),
        VIRTIO_GPU_RESP_OK_NODATA
    );
    assert_eq!(
        gpu.resource_attach_backing(
            1,
            &[VtxGpuBackingEntry {
                addr: 0x8000,
                length: 512
            }]
        ),
        VIRTIO_GPU_RESP_OK_NODATA
    );
    assert_eq!(
        gpu.set_scanout(
            0,
            1,
            VtxGpuRect {
                x: 0,
                y: 0,
                width: 16,
                height: 8
            }
        ),
        VIRTIO_GPU_RESP_OK_NODATA
    );
    let gsnap = gpu.capture_snapshot();
    let genc = gsnap.encode();
    assert_eq!(&genc[0..8], &VTX_GPU_SNAPSHOT_MAGIC);
    assert_eq!(
        u32::from_le_bytes(genc[8..12].try_into().unwrap()),
        VTX_GPU_SNAPSHOT_VERSION
    );
    let gdec = VtxVirtioGpuSnapshot::decode(&genc).expect("CRNVTXG1 decode");
    assert_eq!(gdec, gsnap);
    let mut restored_gpu = VtxVirtioGpu::new(0, 0, 1, 1);
    restored_gpu
        .restore_snapshot(&gdec)
        .expect("CRNVTXG1 restore");
    assert_eq!(restored_gpu.capture_snapshot(), gsnap);

    for idx in 0..genc.len() {
        let mut bad = genc.clone();
        bad[idx] ^= 0x01;
        assert!(
            VtxVirtioGpuSnapshot::decode(&bad).is_err(),
            "CRNVTXG1 flip at {idx} not rejected"
        );
    }
    assert_eq!(
        VtxVirtioGpuSnapshot::decode(&genc[..10]),
        Err(VtxVirtioGpuSnapshotError::TooShort)
    );

    // 2. CRNVTXP1 persistent cold-reload Zygote bundle: zero-page elision, LZ4 compression,
    //    exact RAM reconstruction over poisoned destination, and every-byte tamper rejection!
    let mut src_ram = vec![0u8; 256 * 1024]; // 64 pages: populate 4 compressible + 1 random-ish
    src_ram[0..4096].fill(0xAA); // page 0: highly compressible
    for i in 0..4096 {
        src_ram[10 * 4096 + i] = ((i * 7) & 0xFF) as u8; // page 10: structured
    }
    src_ram[31 * 4096..31 * 4096 + 64].copy_from_slice(&[0x5A; 64]); // page 31: sparse
    src_ram[63 * 4096..63 * 4096 + 8].copy_from_slice(&VTX_GS_BASE_SENTINEL.to_le_bytes());

    let fake_zygote = b"CRNVTXZ1_PAYLOAD_TEST";
    let (persisted, enc_stats) =
        VtxPersistedZygote::encode_from_ram(&src_ram, fake_zygote, &genc).expect("CRNVTXP1 encode");
    assert_eq!(&persisted[0..8], &VTX_PERSISTED_ZYGOTE_MAGIC);
    assert_eq!(
        u32::from_le_bytes(persisted[8..12].try_into().unwrap()),
        VTX_PERSISTED_ZYGOTE_VERSION
    );
    assert_eq!(enc_stats.total_pages, 64);
    assert_eq!(enc_stats.nonzero_pages, 4);
    assert_eq!(enc_stats.zero_pages_elided, 60);
    assert!(enc_stats.lz4_pages >= 3);
    // 256 KiB RAM with 60 zero pages + LZ4 compresses to well under 8 KiB!
    assert!(
        persisted.len() < 8 * 1024,
        "expected strong compression, got {} bytes",
        persisted.len()
    );

    // Poison destination RAM completely with 0xFF to prove zero-pages are explicitly zeroed!
    let mut dst_ram = vec![0xFFu8; src_ram.len()];
    let restored = VtxPersistedZygote::decode_and_restore_ram(&persisted, &mut dst_ram)
        .expect("CRNVTXP1 restore");
    assert_eq!(dst_ram, src_ram);
    assert_eq!(restored.zygote_blob, fake_zygote);
    assert_eq!(restored.gpu_blob, genc);
    assert_eq!(restored.stats, enc_stats);

    // Every single byte flip in CRNVTXP1 MUST be rejected fail-closed!
    for idx in 0..persisted.len() {
        let mut bad = persisted.clone();
        bad[idx] ^= 0x01;
        assert!(
            VtxPersistedZygote::decode_and_restore_ram(&bad, &mut dst_ram).is_err(),
            "CRNVTXP1 flip at {idx} not rejected"
        );
    }
    let mut wrong_ram = vec![0u8; 4096];
    assert!(matches!(
        VtxPersistedZygote::decode_and_restore_ram(&persisted, &mut wrong_ram),
        Err(VtxPersistedZygoteError::RamSizeMismatch { .. })
    ));

    // 3. Ring-3 ELF64 + CPIO initramfs & VtxGpuSnapProbeSummary validation.
    let elf = build_vtx_gpu_snap_init_elf();
    assert_eq!(&elf[0..4], b"\x7fELF");
    assert_eq!(elf[4], 2);
    assert_eq!(u16::from_le_bytes([elf[56], elf[57]]), 2);
    let vmcall_count = elf.windows(3).filter(|w| *w == [0x0F, 0x01, 0xC1]).count();
    assert_eq!(vmcall_count, 4); // GPU_FRAME(1), CHECKPOINT, GPU_FRAME(2), DONE
    for nr in [
        VTX_GS_VMCALL_GPU_FRAME,
        VTX_GS_VMCALL_CHECKPOINT,
        VTX_GS_VMCALL_DONE,
    ] {
        assert!(elf.windows(4).any(|w| w == (nr as u32).to_le_bytes()));
    }
    let cpio = build_vtx_gpu_snap_initramfs();
    assert_eq!(&cpio[0..6], b"070701");
    assert!(cpio.windows(10).any(|w| w == b"TRAILER!!!"));
    assert!(
        cpio.windows(VTX_GS_BASE_BANNER.len())
            .any(|w| w == VTX_GS_BASE_BANNER.as_bytes())
    );
    assert!(
        cpio.windows(VTX_GS_RELOAD_BANNER.len())
            .any(|w| w == VTX_GS_RELOAD_BANNER.as_bytes())
    );

    let (crc_base, crc_rel, nonzero) = expected_gpu_snap_frame_crcs();
    assert_ne!(crc_base, crc_rel);
    assert_eq!(nonzero, 64 * 32);

    let mut summary = VtxGpuSnapProbeSummary {
        checkpoint_cpl: 3,
        reload_cpl: 3,
        virtio_gpu_mmio_probed: true,
        capsets_verified: true,
        crc_base,
        crc_reloaded: crc_rel,
        gpu_flush_count: 2,
        gpu_snapshot_crc_ok: true,
        persisted_bytes: persisted.len(),
        zero_pages_elided: 20_000,
        lz4_pages: 10_000,
        arena_bytes_mid: 0,
        reload_mutated: VTX_GS_BASE_SENTINEL ^ u64::from(VTX_GS_RELOAD_TAG),
        reload_cow_pages: 48,
        reload_serial: String::from(VTX_GS_RELOAD_BANNER),
        reload_sentinel_preserved: true,
        arena_bytes_after: 0,
    };
    assert!(summary.all_passed());
    summary.arena_bytes_mid = 4096;
    assert!(!summary.all_passed());
    summary.arena_bytes_mid = 0;
    summary.crc_reloaded = summary.crc_base;
    assert!(!summary.all_passed());
}
