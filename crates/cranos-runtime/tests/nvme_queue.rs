//! Exercise the kernel queues with memory-backed rings and a deterministic clock.
use std::task::{Context, Poll, Waker};

#[path = "../../cranos-kernel/src/nvme/queue.rs"]
mod queue;
use queue::{NvmeCmd, NvmeQueue, Q_DEPTH};

mod cpu {
    pub fn now_nanos() -> u64 {
        // Every poll advances past even the longest command deadline.
        use std::sync::atomic::{AtomicU64, Ordering};
        static TIME: AtomicU64 = AtomicU64::new(0);
        TIME.fetch_add(6_000_000_000, Ordering::Relaxed)
    }
}

struct Rings {
    sq: [NvmeCmd; Q_DEPTH],
    cq: [[u32; 4]; Q_DEPTH],
    tail: u32,
    head: u32,
}

impl Rings {
    fn new() -> Self {
        Self {
            sq: [NvmeCmd::ZERO; Q_DEPTH],
            cq: [[0; 4]; Q_DEPTH],
            tail: 0,
            head: 0,
        }
    }

    fn queue(&mut self) -> NvmeQueue {
        NvmeQueue::new(
            self.sq.as_mut_ptr() as u64,
            self.cq.as_mut_ptr() as u64,
            &raw mut self.tail as u64,
            &raw mut self.head as u64,
        )
    }
}

fn read() -> NvmeCmd {
    let mut cmd = NvmeCmd::ZERO;
    cmd.cdw0 = 2;
    cmd
}

#[test]
fn late_read_cannot_satisfy_or_collide_with_the_next_command() {
    let mut rings = Rings::new();
    let mut q = rings.queue();
    assert_eq!(q.submit_and_wait(read(), 5000), Err("NVMe command timeout"));
    assert_eq!(rings.tail, 1);
    assert!(q.submit_and_wait(read(), 5000).is_err());
    assert_eq!(
        rings.tail, 1,
        "second command reached the device during outstanding DMA"
    );
    rings.cq[0] = [7, 0, 0, 0x10001];
    rings.cq[1] = [42, 0, 0, 0x10002];
    assert_eq!(q.submit_and_wait(read(), 5000), Ok(42));
    assert_eq!((rings.tail, rings.head), (2, 2));
}

#[test]
fn mismatched_and_failed_late_completions_keep_the_queue_offline() {
    for status in [0x10002, 0x30001] {
        let mut rings = Rings::new();
        let mut q = rings.queue();
        assert!(q.submit_and_wait(read(), 5000).is_err());
        rings.cq[0][3] = status;
        assert!(q.submit_and_wait(read(), 5000).is_err());
        assert_eq!(q.prepare(), Err("NVMe queue retired"));
        assert_eq!(rings.tail, 1);
    }
}

#[test]
fn a_timed_out_flush_or_write_requires_reset_even_if_it_later_completes() {
    for opcode in [0, 1] {
        let mut rings = Rings::new();
        let mut q = rings.queue();
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = opcode;
        assert_eq!(q.submit_and_wait(cmd, 5000), Err("NVMe command timeout"));
        rings.cq[0][3] = 0x10001;
        assert_eq!(q.submit_and_wait(read(), 5000), Err("NVMe queue retired"));
        assert_eq!((rings.tail, rings.head), (1, 0));
    }
}

#[test]
fn recovery_consumes_the_correct_phase_at_ring_wrap() {
    let mut rings = Rings::new();
    let mut q = rings.queue();
    for i in 0..Q_DEPTH - 1 {
        rings.cq[i][3] = 0x10000 | (i + 1) as u32;
        q.submit_and_wait(read(), 5000).unwrap();
    }
    assert!(q.submit_and_wait(read(), 5000).is_err());
    rings.cq[Q_DEPTH - 1][3] = 0x10000 | Q_DEPTH as u32;
    rings.cq[0] = [17, 0, 0, Q_DEPTH as u32 + 1];
    assert_eq!(q.submit_and_wait(read(), 5000), Ok(17));
    assert_eq!((rings.tail, rings.head), (1, 1));
}

// The cooperative path uses the same queue and DMA memory as synchronous I/O.
const BOUNCE_BYTES: usize = 128 * 1024;
#[path = "../../cranos-kernel/src/nvme/background.rs"]
mod background;
#[path = "../../cranos-kernel/src/nvme/io.rs"]
mod io;
struct NvmeController {
    io_q: NvmeQueue,
    background: background::Slot,
    bounce_phys: u64,
    prp_list_phys: u64,
    max_xfer_bytes: usize,
}
struct Namespace {
    ctrl_idx: usize,
    nsid: u32,
    sector_size: usize,
    total_sectors: u64,
}
// Only the cross-path test accesses the driver globals.
static mut NVME_CTRLS: Vec<NvmeController> = Vec::new();
static mut NVME_DISKS: Vec<Namespace> = Vec::new();

#[test]
fn cancelled_background_read_protects_dma_across_both_paths() {
    let mut rings = Rings::new();
    let mut dma = [0x5au8; BOUNCE_BYTES];
    let mut data = [0; 4096];
    let mut cx = Context::from_waker(Waker::noop());
    unsafe {
        NVME_DISKS = vec![Namespace {
            ctrl_idx: 0,
            nsid: 1,
            sector_size: 512,
            total_sectors: 8,
        }];
        NVME_CTRLS = vec![NvmeController {
            io_q: rings.queue(),
            background: background::Slot::default(),
            bounce_phys: dma.as_mut_ptr() as u64,
            prp_list_phys: 0,
            max_xfer_bytes: BOUNCE_BYTES,
        }];
    }
    {
        let mut request = std::pin::pin!(background::transfer(0, 0, &mut data, false));
        assert!(request.as_mut().poll(&mut cx).is_pending());
    }
    assert!(background::ready_before_idle());
    assert!(unsafe { (&mut *(&raw mut NVME_CTRLS))[0].prepare_sync() }.is_err());
    {
        let mut request = std::pin::pin!(background::transfer(0, 0, &mut data, true));
        assert!(matches!(
            request.as_mut().poll(&mut cx),
            Poll::Ready(Err(_))
        ));
    }
    assert_eq!(rings.tail, 1);
    assert_eq!(dma, [0x5a; BOUNCE_BYTES]);
    rings.cq[0][3] = 0x10001;
    unsafe {
        let ctrl = &mut (&mut *(&raw mut NVME_CTRLS))[0];
        ctrl.prepare_sync().unwrap();
        assert!(ctrl.io_q.submit_and_wait(read(), 5000).is_err());
    }
    {
        let mut request = std::pin::pin!(background::transfer(0, 0, &mut data, true));
        assert!(matches!(
            request.as_mut().poll(&mut cx),
            Poll::Ready(Err(_))
        ));
    }
    assert_eq!(dma, [0x5a; BOUNCE_BYTES]);
    rings.cq[1][3] = 0x10002;
    {
        let mut request = std::pin::pin!(background::transfer(0, 0, &mut data, false));
        assert!(request.as_mut().poll(&mut cx).is_pending());
        dma.fill(0x67);
        rings.cq[2][3] = 0x10003;
        assert!(background::poll());
        assert_eq!(request.as_mut().poll(&mut cx), Poll::Ready(Ok(())));
    }
    assert_eq!(data, [0x67; 4096]);
    assert_eq!((rings.tail, rings.head), (3, 3));
    {
        let mut request = std::pin::pin!(background::transfer(0, 0, &mut data, false));
        assert!(request.as_mut().poll(&mut cx).is_pending());
        rings.cq[3][3] = 0x30004;
        assert!(background::poll());
        assert_eq!(
            request.as_mut().poll(&mut cx),
            Poll::Ready(Err("NVMe command failed"))
        );
    }
    assert_eq!((rings.tail, rings.head), (4, 4));
    unsafe {
        (&mut *(&raw mut NVME_CTRLS))[0].prepare_sync().unwrap();
    }
    unsafe {
        NVME_CTRLS = Vec::new();
        NVME_DISKS = Vec::new();
    }
}

#[test]
fn aligned_reads_never_give_the_device_a_callers_buffer() {
    #[repr(align(4096))]
    struct Page([u8; 4096]);
    let mut rings = Rings::new();
    let mut target = Page([7; 4096]);
    let mut dma = Page([3; 4096]);
    let dst = target.0.as_mut_ptr() as u64;
    let mut ctrl = NvmeController {
        io_q: rings.queue(),
        background: background::Slot::default(),
        bounce_phys: dma.0.as_mut_ptr() as u64,
        prp_list_phys: 0,
        max_xfer_bytes: 4096,
    };
    assert_eq!(
        ctrl.read_bytes_phys(1, 512, 0, dst, 4096),
        Err("NVMe command timeout")
    );
    assert_eq!(rings.sq[0].prp1, ctrl.bounce_phys);
    assert_ne!(rings.sq[0].prp1, dst);
    assert!(ctrl.write_bytes_bounce(1, 512, 0, &[1; 4096]).is_err());
    assert_eq!(dma.0, [3; 4096]);
    assert_eq!(target.0, [7; 4096]);
    rings.cq[0][3] = 0x10001;
    rings.cq[1][3] = 0x10002;
    dma.0.fill(8);
    ctrl.read_bytes_phys(1, 4096, 0, dst, 4096).unwrap();
    assert_eq!(target.0, [8; 4096]);
    assert_eq!((rings.tail, rings.head), (2, 2));
}

#[test]
fn unaligned_write_preserves_both_edges_and_requires_flush_completion() {
    let mut rings = Rings::new();
    let mut dma = [0x64u8; BOUNCE_BYTES];
    let mut ctrl = NvmeController {
        io_q: rings.queue(),
        background: background::Slot::default(),
        bounce_phys: dma.as_mut_ptr() as u64,
        prp_list_phys: 0,
        max_xfer_bytes: 4096,
    };
    rings.cq[0][3] = 0x10001;
    rings.cq[1][3] = 0x10002;
    assert_eq!(
        ctrl.write_bytes_bounce(9, 512, 511, &[0x33; 2]),
        Err("NVMe command timeout")
    );
    assert_eq!(&dma[510..514], &[0x64, 0x33, 0x33, 0x64]);
    assert_eq!(
        rings.sq[..3]
            .iter()
            .map(|cmd| cmd.cdw0 & 0xff)
            .collect::<Vec<_>>(),
        [2, 1, 0]
    );
    assert_eq!(rings.sq[1].cdw12, 1);
    assert_eq!(rings.sq[2].nsid, 9);
    assert_eq!(ctrl.prepare_sync(), Err("NVMe queue retired"));
}

#[test]
fn page_list_covers_the_last_partial_page_within_the_transfer_limit() {
    let mut rings = Rings::new();
    let mut list = [0u64; BOUNCE_BYTES / 4096];
    let mut ctrl = NvmeController {
        io_q: rings.queue(),
        background: background::Slot::default(),
        bounce_phys: 0x1000,
        prp_list_phys: list.as_mut_ptr() as u64,
        max_xfer_bytes: BOUNCE_BYTES,
    };
    let cmd = ctrl.transfer_command(1, 512, 0, 9, false).unwrap();
    assert_eq!(cmd.prp2, 0x2000);
    let cmd = ctrl.transfer_command(1, 512, 1 << 32, 17, false).unwrap();
    assert_eq!((cmd.cdw10, cmd.cdw11, cmd.cdw12), (0, 1, 16));
    assert_eq!(cmd.prp2, ctrl.prp_list_phys);
    assert_eq!(&list[..3], &[0x2000, 0x3000, 0]);
    assert!(ctrl.transfer_command(1, 4096, 0, 33, false).is_err());
    assert!(ctrl.transfer_command(1, 4096, 0, 0, false).is_err());
}
