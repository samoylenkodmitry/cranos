use cranos_runtime::gathered::*;
use cranos_runtime::home_mark::origin;
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::*;

const EDITOR: Binding = Binding { instance: 7, surface: 70 };
const MAIL: Binding = Binding { instance: 8, surface: 80 };
const HOME: &str = "/vol0/homes/editor";
const SECOND: u64 = 1_000_000_000;

fn request(op: u16, arg0: u64, aux0: u32, payload: &[u8]) -> Vec<u8> {
    let header = VfsReplyHeader { magic: VFS2_MAGIC, op, status: 0, arg0, arg1: 0o600, payload_len: payload.len(), aux0, aux1: 0 };
    [&encode_reply_header_v2(header)[..], payload].concat()
}

fn list() -> Vec<u8> {
    [
        request(OP_CREATE, 0, 0o201, b"/home/a"),
        request(OP_WRITE, 4096, 7, b"/home/atext"),
        request(OP_MKDIR, 0, 0, b"/home/d"),
        request(OP_UNLINK, 0, 0, b"/home/b"),
    ]
    .concat()
}

#[test]
fn a_list_has_the_ordinary_requests_in_their_order() {
    let requests = decode(&list()).unwrap();
    assert_eq!(requests.iter().map(Vfs2Request::opcode).collect::<Vec<_>>(), [OP_CREATE, OP_WRITE, OP_MKDIR, OP_UNLINK]);
    assert_eq!(requests[0], Vfs2Request::Create { path: "/home/a".into(), mode: 0o600, flags: 0o201 });
    let Vfs2Request::Write { path, offset, data, .. } = &requests[1] else { panic!() };
    assert_eq!((path.as_str(), *offset, data.as_slice()), ("/home/a", 4096, &b"text"[..]));
    assert_eq!(decode(&[]), Ok(vec![]));

    let whole = request(OP_GATHERED, 0, 5, &[b"/home", &list()[..]].concat());
    let (_, request) = decode_request_v2(&whole, MAX_VFS_BULK_PAYLOAD_BYTES).unwrap();
    assert_eq!(request, Vfs2Request::Gathered { path: "/home".into(), requests });
}

#[test]
fn a_wrong_list_is_refused_as_a_whole() {
    let good = list();
    for cut in [1, 20, 31, 32, 38, good.len() - 1] {
        assert_eq!(decode(&good[..cut]), Err(STATUS_EINVAL), "{cut}");
    }
    // A request that reads, that needs its answer or that holds another list.
    for op in [OP_READ, OP_RENAME, OP_FSYNC, OP_STAT, OP_GATHERED, 99] {
        assert!(decode(&[good.clone(), request(op, 0, 5, b"/homexyz")].concat()).is_err(), "{op}");
    }
    let mut long = request(OP_UNLINK, 0, 0, b"/home/b");
    long[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(decode(&long), Err(STATUS_EINVAL));
    let one = request(OP_UNLINK, 0, 0, b"/home/b");
    assert_eq!(decode(&one.repeat(MAX_REQUESTS)).unwrap().len(), MAX_REQUESTS);
    assert_eq!(decode(&one.repeat(MAX_REQUESTS + 1)), Err(STATUS_EINVAL));
}

#[test]
fn another_guest_waits_for_the_end_of_the_right() {
    let mut leases = Leases::new();
    leases.renew(EDITOR, HOME, 0, 7);
    let inside = "/vol0/homes/editor/lock";
    assert!(!leases.is_taken(EDITOR, inside, 0));
    assert!(leases.is_taken(MAIL, inside, LEASE_NS - 1));
    assert!(leases.is_taken(MAIL, "/vol0/homes", 0), "a rename of the parent folder");
    assert!(!leases.is_taken(MAIL, "/vol0/homes/editor2/lock", 0));
    assert!(!leases.is_taken(MAIL, inside, LEASE_NS));
    leases.renew(EDITOR, HOME, SECOND, 7);
    assert!(leases.is_taken(MAIL, inside, SECOND));
    leases.close(EDITOR);
    assert!(!leases.is_taken(MAIL, inside, SECOND) && leases.is_empty());
}

#[test]
fn only_changes_of_others_count() {
    let mut leases = Leases::new();
    leases.renew(EDITOR, HOME, 0, 7);
    let file = b"/vol0/homes/editor/a";
    leases.sent(origin(EDITOR), OP_UNLINK, 0, file);
    leases.sent(0, OP_STAT, 0, file);
    leases.sent(0, OP_READ, 0, file);
    leases.sent(0, OP_UNLINK, 0, b"/vol0/homes/mail/a");
    assert_eq!(leases.others(EDITOR, HOME), 7);
    leases.sent(0, OP_UNLINK, 0, file);
    assert_eq!(leases.others(EDITOR, HOME), 8);
    leases.sent(origin(MAIL), OP_WRITE, file.len() as u32, &[&file[..], b"text"].concat());
    assert_eq!(leases.others(EDITOR, HOME), 9);
    // A move into the home changes only its second path there.
    let moved = [&b"/vol0/Downloads/a"[..], file].concat();
    leases.sent(0, OP_RENAME, 17, &moved);
    assert_eq!(leases.others(EDITOR, HOME), 10);
    leases.renew(EDITOR, HOME, SECOND, 7);
    assert_eq!(leases.others(EDITOR, HOME), 10, "the count goes on after a new right");
}

#[test]
fn the_answer_has_a_status_for_each_request() {
    let answer = [0i16, STATUS_ENOSPC, 0].map(i16::to_le_bytes).concat();
    assert_eq!(statuses(&answer).collect::<Vec<_>>(), [0, STATUS_ENOSPC, 0]);
}

#[test]
fn a_row_of_the_catalog_keeps_the_option() {
    use cranos_runtime::linux_app::{format_catalog, parse};
    let text = "editor write+home=dir:/vol0/homes/editor+writes=collected Editor\nmail read Mail\n";
    let rows = parse(text.as_bytes()).unwrap();
    assert!(rows[0].collects && !rows[1].collects);
    assert!(parse(format_catalog(&rows).unwrap().as_bytes()).unwrap()[0].collects);
    assert!(parse(b"editor write+writes=later Editor\n").is_err());
}
