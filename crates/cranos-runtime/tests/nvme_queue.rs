//! Exercise the kernel queues with memory-backed rings and a deterministic clock.
#[path = "../../cranos-kernel/src/nvme/queue.rs"]
#[allow(dead_code)] // The controller uses the rest.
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

mod pass_time {
    pub fn disk_wait() {}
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
fn a_completion_of_another_command_keeps_the_queue_offline() {
    let mut rings = Rings::new();
    let mut q = rings.queue();
    assert!(q.submit_and_wait(read(), 5000).is_err());
    rings.cq[0][3] = 0x10002;
    assert!(q.submit_and_wait(read(), 5000).is_err());
    assert_eq!(q.prepare(), Err("NVMe queue retired"));
    assert_eq!(rings.tail, 1);
}

#[test]
fn a_late_completion_with_any_status_ends_the_dma() {
    for (opcode, status) in [(0, 0x10001), (1, 0x10001), (2, 0x30001)] {
        let mut rings = Rings::new();
        let mut q = rings.queue();
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = opcode;
        assert_eq!(q.submit_and_wait(cmd, 5000), Err("NVMe command timeout"));
        assert_eq!(q.prepare(), Err("NVMe command still outstanding"));
        rings.cq[0][3] = status;
        assert_eq!(q.prepare(), Ok(()));
        assert_eq!((rings.tail, rings.head), (1, 1));
    }
}

#[test]
fn a_reset_clears_the_rings_and_continues_the_identifiers() {
    let mut rings = Rings::new();
    let mut q = rings.queue();
    rings.cq[0][3] = 0x10001;
    q.submit_and_wait(read(), 5000).unwrap();
    assert!(q.submit_and_wait(read(), 5000).is_err());
    // The reply of the lost command arrives before the reset. Nobody reads it.
    rings.cq[1][3] = 0x10002;
    q.retire();
    q.reset();
    assert_eq!(rings.cq[0], [0; 4]);
    assert_eq!(rings.cq[1], [0; 4]);
    let cid = q.submit(read());
    assert_eq!(cid, 3);
    assert_eq!(rings.sq[0].cdw0, 2 | 3 << 16);
    rings.cq[0] = [5, 0, 0, 0x10003];
    assert_eq!(q.completion(cid), Some(Ok(5)));
    assert_eq!((rings.tail, rings.head), (1, 1));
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

#[test]
fn the_drive_can_publish_an_answer_between_two_cpu_loads() {
    for phase in [true, false] {
        let status = 7 | ((phase as u32) << 16);
        let mut entry = [0, 0, 2 << 16, status ^ (1 << 16)];
        let mut loads = Vec::new();
        let first = queue::read_completion(phase, |index| {
            let value = entry[index];
            loads.push(index);
            // The drive answers Set Features (Number of Queues) after
            // the first load. Both counts are zero-based.
            entry = [0x0001_0001, 0, 0, status];
            value
        });
        assert!(first.is_none(), "mixed an old queue count with a new phase");
        assert_eq!(loads, [3]);

        let second = queue::read_completion(phase, |index| entry[index]).unwrap();
        assert_eq!(second.result, Ok(0x0001_0001));
        assert_eq!(second.queue, 0);
        assert_eq!(second.cid, 7);
    }
}

#[test]
fn a_controller_tells_that_it_has_no_such_namespace() {
    let result = |status: u32| queue::read_completion(true, |index| [0, 0, 0, status << 17 | 1 << 16][index]).unwrap().result;
    assert_eq!(result(0), Ok(0));
    // The controller can add that the command makes no sense again.
    for status in [0x0B, 0x400B] {
        assert_eq!(result(status), Err(queue::NO_NAMESPACE));
    }
    // The same number of another group is another fault.
    for status in [0x02, 0x10B, 0x281] {
        assert_eq!(result(status), Err("NVMe command failed"));
    }
}
