extern crate alloc;

use cranos_runtime::block_volume::PhysicalExtent;
use cranos_runtime::storage_rpc::{RpcTicket, StorageRpcBroker, VfsMessage};
use cranos_runtime::storage_service::{FsKind, PartitionDesc, parts_to_bytes};
use cranos_runtime::vfs_bridge::OP_CLAIM_FILE;
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll, Waker};

macro_rules! kprintln {
    ($($text:tt)*) => { println!($($text)*) };
}
use kprintln;

#[path = "../../cranos-kernel/src/file_claim/mod.rs"]
mod file_claim;
#[allow(dead_code)]
#[path = "../../cranos-kernel/src/storage_bridge/rpc.rs"]
mod rpc;
#[path = "../../cranos-kernel/src/sync.rs"]
#[allow(dead_code)] // The kernel uses the rest.
mod sync;
use file_claim::{
    FileClaim, LATER, NEEDS_SERVICE, Opening, ReadClaim, TOO_OLD, UNSUITABLE,
    service_protects_files,
};
use storage_bridge::{LEASES, RPC, RPC_BROKER, VFS2_RPC_TIMEOUT_NS};

const START: u64 = 1 << 20;
const IMAGE: &str = "/vol0/cranos/homes/one.img";
const TAKE: (u32, &str) = (1, IMAGE);
const RELEASE: (u32, &str) = (0, IMAGE);

const OTHER_SYSTEM: &str = "CranOS cannot read this file system itself.";
const READ_ONLY: &str = "This disk is read-only now, so CranOS cannot write to the file on it.";

struct World {
    settled: bool,
    now: u64,
    answers: usize,
    requests: Vec<(u32, String)>,
}
static WORLD: Mutex<World> = Mutex::new(World {
    settled: true,
    now: 0,
    answers: usize::MAX,
    requests: Vec::new(),
});

fn world() -> MutexGuard<'static, World> {
    WORLD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn partition() -> PartitionDesc {
    PartitionDesc {
        vol_name: "vol0".into(),
        disk_idx: 0,
        part_num: 1,
        byte_start: START,
        byte_len: 1 << 30,
        sector_size: 512,
        fs_kind: FsKind::Ext4,
        is_esp: false,
        writable_backing: true,
        volume_id: Vec::new(),
    }
}

fn blocks(phys_start: u64) -> Vec<PhysicalExtent> {
    vec![PhysicalExtent {
        log_start: 0,
        phys_start,
        len: 8192,
    }]
}

mod ext4 {
    use super::{PhysicalExtent, START, blocks, world};
    type Result<T> = core::result::Result<T, &'static str>;
    pub struct OpenFile;
    pub fn locate(path: &str) -> Result<(usize, u64, String)> {
        // The path of the caller has a link in it.
        assert_eq!(path, "vol0:/homes/one.img");
        Ok((0, START, "/cranos/homes/one.img".into()))
    }
    pub fn is_settled(disk: usize, start: u64) -> Result<bool> {
        assert_eq!((disk, start), (0, START));
        Ok(world().settled)
    }
    impl OpenFile {
        pub fn open(_: &str) -> Result<Self> {
            Ok(Self)
        }
        pub fn verified_nvme_extents(
            &mut self,
            bytes: u64,
        ) -> Result<(usize, usize, Vec<PhysicalExtent>)> {
            assert_eq!(bytes, 8192);
            Ok((0, 512, blocks(START + 4096)))
        }
    }
}

mod read_later {
    pub async fn read_later<T>(mut reader: impl FnMut() -> T) -> T {
        std::future::poll_fn(|_| {
            let mut world = super::world();
            let Some(left) = world.answers.checked_sub(1) else {
                return super::Poll::Pending;
            };
            world.answers = left;
            super::Poll::Ready(())
        })
        .await;
        reader()
    }
}

mod storage_bridge {
    use super::{Poll, RpcTicket, StorageRpcBroker, VfsMessage, rpc::RpcMailbox, world};
    use crate::sync::SpinMutex;
    use cranos_runtime::storage_service::StorageLeaseTable;
    pub static LEASES: SpinMutex<StorageLeaseTable> = SpinMutex::new(StorageLeaseTable::new());
    pub static RPC_BROKER: SpinMutex<StorageRpcBroker> = SpinMutex::new(StorageRpcBroker::new());
    pub static RPC: RpcMailbox = RpcMailbox::new();
    pub const VFS2_RPC_TIMEOUT_NS: u64 = 15_000_000_000;

    fn enqueue(generation: u64, op: u16, request: VfsMessage) -> Result<RpcTicket, i16> {
        // The kernel reads this table before each request. Its lock never ends when the caller has it.
        assert!(LEASES.try_lock().is_some(), "the caller holds the table");
        let now = world().now;
        RPC_BROKER
            .lock()
            .enqueue(generation, op, request, now + VFS2_RPC_TIMEOUT_NS)
    }
    pub fn leave_message(generation: u64, op: u16, request: VfsMessage) {
        let ticket = enqueue(generation, op, request).unwrap();
        RPC_BROKER.lock().leave(ticket);
    }
    struct Waiting(RpcTicket);
    impl Drop for Waiting {
        fn drop(&mut self) {
            RPC_BROKER.lock().cancel(self.0);
        }
    }
    #[expect(clippy::too_many_arguments)]
    pub async fn execute_vfs2_rpc_async(
        vol: &str,
        rw: bool,
        op: u16,
        arg0: u64,
        arg1: u32,
        aux0: u32,
        aux1: u32,
        payload: Vec<u8>,
    ) -> Result<VfsMessage, i16> {
        let generation = LEASES
            .lock()
            .active_service_vol(vol)
            .filter(|volume| volume.1 && rw)
            .ok_or(-5i16)?
            .0;
        let ticket = enqueue(
            generation,
            op,
            VfsMessage {
                status: 0,
                arg0,
                arg1,
                aux0,
                aux1,
                payload,
            },
        )?;
        let waiting = Waiting(ticket);
        std::future::poll_fn(|_| {
            let mut broker = RPC_BROKER.lock();
            broker.advance(world().now, &RPC);
            broker
                .take_completed(waiting.0)
                .map_or(Poll::Pending, Poll::Ready)
        })
        .await
    }
}

fn serve(status: i16, payload: &[u8]) -> bool {
    RPC_BROKER.lock().advance(world().now, &RPC);
    let got = RPC.receive(|op, request| {
        let path = String::from_utf8(request.payload[..request.aux0 as usize].to_vec()).unwrap();
        world().requests.push((request.arg1, path));
        Ok::<_, ()>(op)
    });
    let Some(op) = got.unwrap() else {
        return false;
    };
    assert_eq!(op, OP_CLAIM_FILE);
    RPC.complete(Some((
        op,
        VfsMessage {
            status,
            arg0: 0,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: payload.to_vec(),
        },
    )));
    RPC_BROKER.lock().advance(world().now, &RPC);
    true
}

fn parts(phys_start: u64) -> Vec<u8> {
    parts_to_bytes(&partition(), &blocks(phys_start))
}

fn requests() -> Vec<(u32, String)> {
    while serve(0, &[]) {}
    core::mem::take(&mut world().requests)
}

fn is(expected: &[(u32, &str)]) -> bool {
    requests()
        .iter()
        .map(|(step, path)| (*step, path.as_str()))
        .eq(expected.iter().copied())
}

type Take = std::pin::Pin<Box<dyn Future<Output = Result<FileClaim, &'static str>>>>;

fn take() -> Take {
    Box::pin(FileClaim::take("vol0:/homes/one.img", 8192))
}

fn poll(take: &mut Take) -> Poll<Result<FileClaim, &'static str>> {
    take.as_mut().poll(&mut Context::from_waker(Waker::noop()))
}

fn result(take: &mut Take) -> Result<FileClaim, &'static str> {
    match poll(take) {
        Poll::Ready(result) => result,
        Poll::Pending => panic!("the claim waits"),
    }
}

fn ask(status: i16, payload: &[u8]) -> Result<FileClaim, &'static str> {
    let mut take = take();
    assert!(poll(&mut take).is_pending() && serve(status, payload));
    result(&mut take)
}

fn error(take: &mut Take) -> &'static str {
    result(take).err().expect("a claim")
}

fn boot() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    let lock = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    *LEASES.lock() = Default::default();
    // CranOS looks at the partitions after the power-on.
    assert!(LEASES.lock().register_partition(partition()));
    *RPC_BROKER.lock() = Default::default();
    RPC.start(0);
    RPC.abort(0);
    *world() = World {
        settled: true,
        now: 0,
        answers: usize::MAX,
        requests: Vec::new(),
    };
    lock
}

fn start(protects_files: bool, rw: bool) -> (u64, Opening) {
    let (generation, _) = LEASES.lock().claim_partitions_for_service(|_| true);
    RPC.start(generation);
    let volumes = vec![("vol0".into(), rw)];
    let now = world().now;
    (
        generation,
        Opening::new(
            &mut RPC_BROKER.lock(),
            generation,
            protects_files,
            volumes,
            now,
        ),
    )
}

fn mount(protects_files: bool, rw: bool) -> u64 {
    let (generation, mut opening) = start(protects_files, rw);
    while !opening.poll(&mut RPC_BROKER.lock()) {
        assert!(serve(0, &[]), "an open claim did not reach the service");
    }
    opening.finish();
    generation
}

fn unmount(generation: u64) {
    LEASES.lock().begin_unmount(generation);
    RPC.abort(generation);
    RPC_BROKER.lock().abort_generation(generation);
    LEASES.lock().release_service_generation(generation, 1);
}

fn volume() -> Option<bool> {
    LEASES.lock().active_service_vol("vol0").map(|(_, rw)| rw)
}

#[test]
fn without_the_service_cranos_reads_the_blocks_itself() {
    let _lock = boot();
    let claim = result(&mut take()).unwrap();
    assert_eq!(
        (claim.disk, claim.extents.clone()),
        (0, blocks(START + 4096))
    );
    assert_eq!(error(&mut take()), "the file is already in use");
    drop(claim);
    assert!(is(&[]) && result(&mut take()).is_ok());
}

#[test]
fn a_new_service_opens_its_volumes_after_the_open_claims() {
    let _lock = boot();
    let claim = result(&mut take()).unwrap();
    let (generation, mut opening) = start(true, true);
    assert!(!opening.poll(&mut RPC_BROKER.lock()) && volume().is_none());
    RPC_BROKER.lock().advance(0, &RPC);
    let got = RPC
        .receive(|op, request| Ok::<_, ()>((op, request.clone())))
        .unwrap()
        .unwrap();
    // The path, then the blocks that CranOS already writes.
    assert_eq!(
        got.1.payload,
        [IMAGE.as_bytes(), &parts(START + 4096)].concat()
    );
    assert_eq!(
        (got.0, got.1.arg0, got.1.arg1, got.1.aux0 as usize),
        (OP_CLAIM_FILE, 8192, 1, IMAGE.len())
    );
    assert!(!opening.poll(&mut RPC_BROKER.lock()) && volume().is_none());
    // The program ends before the answer. Its release waits behind the claim.
    drop(claim);
    RPC.complete(Some((
        OP_CLAIM_FILE,
        VfsMessage {
            status: 0,
            arg0: 0,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: vec![],
        },
    )));
    assert!(is(&[RELEASE]) && opening.poll(&mut RPC_BROKER.lock()));
    opening.finish();
    assert_eq!(volume(), Some(true));
    unmount(generation);
}

#[test]
fn a_late_volume_asks_only_for_its_own_files() {
    let _lock = boot();
    let late = PartitionDesc {
        vol_name: "vol1".into(),
        disk_idx: 1,
        ..partition()
    };
    assert!(LEASES.lock().register_partition(late));
    let claim = result(&mut take()).unwrap();
    // The disk of `vol1` gives no answer at the start of the service.
    let generation = mount(true, true);
    assert!(is(&[TAKE]) && volume() == Some(true));
    assert!(LEASES.lock().active_service_vol("vol1").is_none());

    // The disk answers. A second claim of the open file could fail and take the rights of `vol0`.
    let mut opening = Opening::new(
        &mut RPC_BROKER.lock(),
        generation,
        true,
        vec![("vol1".into(), true)],
        0,
    );
    assert!(is(&[]) && opening.poll(&mut RPC_BROKER.lock()));
    opening.finish();
    assert_eq!(
        LEASES.lock().active_service_vol("vol1"),
        Some((generation, true))
    );
    assert_eq!(volume(), Some(true));
    // The volume with the file still asks for it.
    let mut again = Opening::new(
        &mut RPC_BROKER.lock(),
        generation,
        true,
        vec![("vol0".into(), true)],
        0,
    );
    assert!(
        !again.poll(&mut RPC_BROKER.lock()) && is(&[TAKE]) && again.poll(&mut RPC_BROKER.lock())
    );
    drop(again);
    unmount(generation);

    // The service changes nothing on a volume for reading. It refuses each claim there.
    let (generation, mut opening) = start(true, false);
    assert!(is(&[]) && opening.poll(&mut RPC_BROKER.lock()));
    opening.finish();
    assert_eq!(volume(), Some(false));
    drop(claim);
    unmount(generation);
}

#[test]
fn a_volume_without_the_answer_to_an_open_claim_is_read_only() {
    let _lock = boot();
    let _claim = result(&mut take()).unwrap();
    // The service finds other blocks, or it cannot read the file.
    for status in [-5, -16, -2] {
        let (generation, mut opening) = start(true, true);
        assert!(serve(status, &[]) && opening.poll(&mut RPC_BROKER.lock()));
        opening.finish();
        assert_eq!(volume(), Some(false));
        let write = LEASES
            .lock()
            .bounds_check_io(generation, 0, 1 << 29, 4096, true);
        assert!(write.is_err(), "the service changes the volume");
        unmount(generation);
    }
    // The request waits too long, before or after the service has it.
    for received in [false, true] {
        let (generation, mut opening) = start(true, true);
        RPC_BROKER.lock().advance(world().now, &RPC);
        if received {
            RPC.receive(|_, _| Ok::<_, ()>(())).unwrap();
        }
        world().now += VFS2_RPC_TIMEOUT_NS;
        RPC_BROKER.lock().advance(world().now, &RPC);
        assert!(opening.poll(&mut RPC_BROKER.lock()));
        opening.finish();
        assert_eq!(volume(), Some(false));
        unmount(generation);
    }
    // The queue has no place.
    let mut full = StorageRpcBroker::new();
    let request = VfsMessage {
        status: 0,
        arg0: 0,
        arg1: 0,
        aux0: 0,
        aux1: 0,
        payload: vec![],
    };
    while full.enqueue(1, 1, request.clone(), 1).is_ok() {}
    let (generation, _) = LEASES.lock().claim_partitions_for_service(|_| true);
    let mut opening = Opening::new(&mut full, generation, true, vec![("vol0".into(), true)], 0);
    assert!(opening.poll(&mut full));
    opening.finish();
    assert_eq!(volume(), Some(false));
    unmount(generation);
    // The next start works again.
    mount(true, true);
    assert_eq!(volume(), Some(true));
}

#[test]
fn a_service_that_ends_early_leaves_no_answer_behind() {
    let _lock = boot();
    let _claim = result(&mut take()).unwrap();
    let (generation, opening) = start(true, true);
    opening.cancel(&mut RPC_BROKER.lock());
    unmount(generation);
    mount(true, true);
    assert_eq!(
        (volume(), RPC_BROKER.lock().completed_len()),
        (Some(true), 0)
    );
}

#[test]
fn a_journal_with_changes_needs_the_service() {
    let _lock = boot();
    world().settled = false;
    assert_eq!(error(&mut take()), NEEDS_SERVICE);
    mount(true, true);
    // The file has the blocks of the service, not the old ones on the disk.
    assert_eq!(
        ask(0, &parts(START + 65536)).unwrap().extents,
        blocks(START + 65536)
    );
    assert!(is(&[TAKE, RELEASE]));
}

#[test]
fn the_desktop_runs_while_the_service_looks_for_the_blocks() {
    let _lock = boot();
    mount(true, true);
    let mut first = take();
    assert!(poll(&mut first).is_pending());
    // A second program must not end the protection of the first one.
    assert_eq!(error(&mut take()), LATER);
    assert!(serve(0, &parts(START + 4096)));
    let claim = result(&mut first).unwrap();
    assert_eq!(error(&mut take()), "the file is already in use");
    assert!(is(&[TAKE]));
    drop(claim);
    assert!(is(&[RELEASE]));
}

#[test]
fn a_service_that_starts_during_a_slow_read_owns_the_file() {
    let _lock = boot();
    // The disk is silent at the path of the file, at the journal or at the blocks.
    for (answers, expected) in [(0, "a question"), (1, LATER), (2, LATER)] {
        world().answers = answers;
        let mut slow = take();
        assert!(poll(&mut slow).is_pending());
        let generation = mount(true, true);
        world().answers = usize::MAX;
        if expected == LATER {
            assert_eq!(error(&mut slow), LATER, "{answers}");
        } else {
            assert!(poll(&mut slow).is_pending() && serve(0, &parts(START + 65536)));
            assert_eq!(result(&mut slow).unwrap().extents, blocks(START + 65536));
        }
        unmount(generation);
    }
    assert!(result(&mut take()).is_ok());
}

#[test]
fn a_question_without_a_claim_ends_with_a_release() {
    let _lock = boot();
    mount(true, true);
    for (status, payload, expected) in [
        (-16, vec![], LATER),
        (-22, vec![], UNSUITABLE),
        (0, vec![], UNSUITABLE),
        (0, vec![1; 16], UNSUITABLE),
        (-30, vec![], READ_ONLY),
        (-2, vec![], "The storage service cannot open this file."),
        (-5, vec![], LATER),
    ] {
        assert_eq!(ask(status, &payload).err(), Some(expected));
        assert!(is(&[TAKE, RELEASE]), "{status}");
    }
    // The service gives no answer in time. It still gets the release after its late answer.
    let mut late = take();
    assert!(poll(&mut late).is_pending());
    RPC.receive(|_, _| Ok::<_, ()>(())).unwrap();
    world().now += VFS2_RPC_TIMEOUT_NS;
    assert_eq!(error(&mut late), LATER);
    assert!(is(&[]));
    RPC.complete(None);
    assert!(is(&[RELEASE]));
    // The program ends while the service still looks.
    let mut left = take();
    assert!(poll(&mut left).is_pending());
    drop(left);
    assert!(is(&[TAKE, RELEASE]));
    // The next one can ask again.
    assert!(ask(0, &parts(START + 4096)).is_ok());
}

#[test]
fn an_answer_from_before_a_restart_of_the_service_counts_no_more() {
    let _lock = boot();
    for answered in [true, false] {
        let generation = mount(true, true);
        let mut late = take();
        assert!(poll(&mut late).is_pending());
        assert!(!answered || serve(0, &parts(START + 4096)));
        unmount(generation);
        // Another program takes the file while nobody has the volume mounted.
        let claim = result(&mut take()).unwrap();
        requests();
        let generation = mount(true, true);
        assert!(is(&[TAKE]));
        assert_eq!(error(&mut late), LATER);
        // The late question belongs to the old service. The new one goes on with its protection.
        assert!(is(&[]) && LEASES.lock().has_file(IMAGE));
        drop(claim);
        assert!(is(&[RELEASE]));
        unmount(generation);
    }
}

#[test]
fn other_states_of_the_service_give_no_claim() {
    let _lock = boot();
    let generation = mount(false, true);
    assert_eq!(
        error(&mut take()),
        "STORAGE.CPO is too old for this file. Update it or eject the disks first."
    );
    LEASES.lock().begin_unmount(generation);
    assert_eq!(error(&mut take()), LATER);
    unmount(generation);
    // The service could mount the volume only for reading. Then nobody changes the file system.
    for protects_files in [false, true] {
        let generation = mount(protects_files, false);
        world().settled = true;
        assert_eq!(result(&mut take()).unwrap().extents, blocks(START + 4096));
        world().settled = false;
        assert_eq!(error(&mut take()), READ_ONLY);
        unmount(generation);
    }
}

#[test]
fn an_older_service_writes_to_no_volume_with_an_open_claim() {
    let _lock = boot();
    let _claim = result(&mut take()).unwrap();
    mount(false, true);
    assert!(is(&[]));
    assert_eq!(volume(), Some(false));
}

#[test]
fn take_from_service_claims_without_ext4_locate_and_checks_guards() {
    let _lock = boot();
    let from_svc = || -> Take {
        Box::pin(FileClaim::take_from_service(
            "vol0",
            "/cranos/snapshots.img",
            8192,
        ))
    };
    // Before storage-service mounts `vol0`, direct service claim asks for the service.
    assert_eq!(error(&mut from_svc()), NEEDS_SERVICE);

    // An old STORAGE.CPO reports !service_protects_files() and rejects take_from_service with TOO_OLD.
    let old_gen = mount(false, true);
    assert!(!service_protects_files());
    assert_eq!(error(&mut from_svc()), TOO_OLD);
    unmount(old_gen);

    // A read-only volume reports ASLEEP when Linux is asleep, or READ_ONLY otherwise.
    LEASES.lock().closed = cranos_runtime::sleeping_linux::Closed::Asleep;
    let ro_gen = mount(true, false);
    assert_eq!(
        error(&mut from_svc()),
        cranos_runtime::sleeping_linux::ASLEEP
    );
    unmount(ro_gen);
    LEASES.lock().closed = cranos_runtime::sleeping_linux::Closed::No;

    // A writable protecting service claims `/vol0/cranos/snapshots.img` without calling ext4::locate.
    let rw_gen = mount(true, true);
    assert!(service_protects_files());
    let mut pending = from_svc();
    assert!(poll(&mut pending).is_pending());
    assert!(serve(0, &parts(START + 16384)));
    let claim = result(&mut pending).unwrap();
    assert_eq!(claim.extents, blocks(START + 16384));
    assert!(is(&[(1, "/vol0/cranos/snapshots.img")]));
    drop(claim);
    assert!(is(&[(0, "/vol0/cranos/snapshots.img")]));
    unmount(rw_gen);
}

const PROGRAM: &str = "/vol0/cranos/images/one.img";
const READ: (u32, &str) = (2, PROGRAM);
const LEAVE: (u32, &str) = (3, PROGRAM);
const HOLE: u64 = u64::MAX;

type Look = std::pin::Pin<Box<dyn Future<Output = Result<Arc<ReadClaim>, &'static str>>>>;

fn look() -> Look {
    Box::pin(ReadClaim::take("vol0", PROGRAM, 16384))
}

fn step(look: &mut Look) -> Poll<Result<Arc<ReadClaim>, &'static str>> {
    look.as_mut().poll(&mut Context::from_waker(Waker::noop()))
}

fn found(look: &mut Look) -> Result<Arc<ReadClaim>, &'static str> {
    for _ in 0..4 {
        if let Poll::Ready(result) = step(look) {
            return result;
        }
    }
    panic!("the claim waits")
}

// An image with a hole of 8 KiB at the start.
fn holes() -> Vec<u8> {
    [HOLE, 8192, 65536, 8192]
        .iter()
        .flat_map(|n: &u64| n.to_le_bytes())
        .collect()
}

fn image() -> Arc<ReadClaim> {
    let mut look = look();
    assert!(step(&mut look).is_pending() && serve(0, &holes()));
    found(&mut look).unwrap()
}

// The next start of the service gives this answer for the image.
fn mount_again(protects_files: bool, status: i16, payload: &[u8]) -> u64 {
    let (generation, mut opening) = start(protects_files, true);
    while !opening.poll(&mut RPC_BROKER.lock()) {
        assert_eq!(volume(), None, "the volume opened too early");
        assert!(serve(status, payload));
    }
    opening.finish();
    generation
}

#[test]
fn two_programs_share_the_places_of_their_image() {
    let _lock = boot();
    mount(true, true);
    let (mut first, mut second) = (look(), look());
    assert!(step(&mut first).is_pending() && step(&mut second).is_pending());
    // The home of a program does not wait for its image.
    let home = ask_home_beside_image();
    assert!(serve(0, &holes()));
    let first = found(&mut first).unwrap();
    let second = found(&mut second).unwrap();
    assert!(Arc::ptr_eq(&first, &second) && first.is_safe());
    let place = PhysicalExtent {
        log_start: 8192,
        phys_start: START + 65536,
        len: 8192,
    };
    assert_eq!((first.disk, first.bytes), (0, 16384));
    assert_eq!(first.extents, [place]);
    drop(home);
    assert!(is(&[READ, TAKE, RELEASE]));
    drop(first);
    assert!(is(&[]) && second.is_safe());
    drop(second);
    assert!(is(&[LEAVE]));
    drop(image());
    assert!(is(&[READ, LEAVE]));
}

fn ask_home_beside_image() -> Take {
    let mut home = take();
    assert!(poll(&mut home).is_pending());
    home
}

#[test]
fn an_image_without_a_claim_stays_with_the_service() {
    let _lock = boot();
    // CranOS reads such a volume with its own ext4.
    assert_eq!(found(&mut look()).err(), Some(LATER));
    let generation = mount(false, true);
    assert_eq!(found(&mut look()).err(), Some(TOO_OLD));
    unmount(generation);
    let generation = mount(true, false);
    assert_eq!(found(&mut look()).err(), Some(LATER));
    unmount(generation);
    let generation = mount(true, true);
    for (status, payload, expected) in [
        (-16, vec![], LATER),
        (-22, vec![], UNSUITABLE),
        (-95, vec![], OTHER_SYSTEM),
        // The answer of an older service.
        (0, vec![], TOO_OLD),
        (0, parts(START + 4096), UNSUITABLE),
    ] {
        let mut look = look();
        assert!(step(&mut look).is_pending() && serve(status, &payload));
        assert_eq!(found(&mut look).err(), Some(expected));
        assert!(is(&[READ, LEAVE]), "{status}");
    }
    // The first program ends at once. The second one asks after it.
    let (mut left, mut next) = (look(), look());
    assert!(step(&mut left).is_pending() && step(&mut next).is_pending());
    drop(left);
    assert!(step(&mut next).is_pending());
    assert!(serve(0, &holes()) && serve(0, &[]) && serve(0, &holes()));
    assert!(
        is(&[READ, LEAVE, READ]),
        "a release after the next question"
    );
    assert!(found(&mut next).unwrap().is_safe());
    assert!(is(&[LEAVE]));
    // The service starts again during the question.
    let mut late = look();
    assert!(step(&mut late).is_pending() && serve(0, &holes()));
    unmount(generation);
    mount(true, true);
    assert_eq!(found(&mut late).err(), Some(LATER));
    assert!(!LEASES.lock().has_file(PROGRAM));
}

#[test]
fn a_restart_of_the_service_keeps_the_places_or_ends_them() {
    let _lock = boot();
    let mut generation = mount(true, true);
    let kept = image();
    requests();
    unmount(generation);
    // Nobody changes the volume between two starts of the service.
    assert!(kept.is_safe());
    generation = mount_again(true, 0, &holes());
    assert!(kept.is_safe() && is(&[READ]) && volume() == Some(true));
    unmount(generation);
    // A volume for reading needs no protection.
    generation = mount(true, false);
    assert!(kept.is_safe() && is(&[]));
    unmount(generation);
    drop(kept);

    for (protects, status, payload) in [
        (true, -22, vec![]),
        (true, 0, vec![]),
        (
            true,
            0,
            [HOLE, 16384]
                .iter()
                .flat_map(|n: &u64| n.to_le_bytes())
                .collect(),
        ),
        (false, 0, vec![]),
    ] {
        generation = mount(true, true);
        let old = image();
        requests();
        unmount(generation);
        generation = mount_again(protects, status, &payload);
        // The programs of the disk can still save their files.
        assert_eq!(volume(), Some(true), "{status}");
        assert!(!old.is_safe());
        if protects {
            assert!(is(&[READ, LEAVE]));
            // The next program asks again, and the end of the old one changes nothing for it.
            let new = image();
            drop(old);
            assert!(new.is_safe() && is(&[READ]));
            drop(new);
            assert!(is(&[LEAVE]));
        } else {
            drop(old);
            assert!(is(&[]));
        }
        unmount(generation);
    }
}
