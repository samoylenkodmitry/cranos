use cranos_runtime::storage_cache::{
    COMES_NS, CacheLimit, CacheRequests, NEXT_PART_NS, NOTHING_TO_GIVE, PLENTY, SHORT,
};

const MIB: usize = 1 << 20;
const S: u64 = 1_000_000_000;

#[test]
fn a_small_service_gets_no_request() {
    let mut requests = CacheRequests::new();
    assert!(!requests.ask(S, NOTHING_TO_GIVE - 1, false));
    assert_eq!(requests.comes_ns(S, 100 * MIB), None);
    assert!(requests.ask(S, NOTHING_TO_GIVE, false));
}

#[test]
fn the_memory_comes_within_a_time_or_not_at_all() {
    let mut requests = CacheRequests::new();
    assert!(requests.ask(10 * S, 1024 * MIB, true));
    assert_eq!(requests.comes_ns(10 * S, 1024 * MIB), Some(COMES_NS));
    assert_eq!(requests.comes_ns(11 * S, 1024 * MIB), Some(COMES_NS - S));
    // One block of a service that works is no part of its cache.
    assert_eq!(
        requests.comes_ns(11 * S, 1022 * MIB),
        Some(COMES_NS - S)
    );
    assert_eq!(requests.comes_ns(10 * S + COMES_NS, 1024 * MIB), None);
}

#[test]
fn each_part_of_the_memory_gives_time_for_the_next_one() {
    let mut requests = CacheRequests::new();
    assert!(requests.ask(10 * S, 1024 * MIB, true));
    for (at, held) in [(12, 768), (14, 512), (16, 256)] {
        assert_eq!(requests.comes_ns(at * S, held * MIB), Some(NEXT_PART_NS));
        assert_eq!(
            requests.comes_ns((at + 1) * S, held * MIB),
            Some(NEXT_PART_NS - S)
        );
    }
    // The service keeps the rest.
    assert_eq!(requests.comes_ns(18 * S, 100 * MIB), None);
}

/// Another program reads files while the memory comes.
#[test]
fn a_service_that_grows_again_ends_the_wait() {
    let mut requests = CacheRequests::new();
    assert!(requests.ask(10 * S, 1024 * MIB, true));
    assert!(requests.comes_ns(12 * S, 768 * MIB).is_some());
    assert!(requests.comes_ns(14 * S, 1000 * MIB).is_some());
    assert_eq!(requests.comes_ns(12 * S + NEXT_PART_NS, 1000 * MIB), None);
}

/// The desktop asks in each of its turns while the memory is short.
#[test]
fn a_service_that_gives_nothing_gets_one_request_in_a_minute() {
    let mut requests = CacheRequests::new();
    let sent = (0..600u64)
        .filter(|tenth| requests.ask(S + tenth * S / 10, 300 * MIB, false))
        .count();
    assert_eq!(sent, 1);
    assert!(requests.ask(61 * S, 300 * MIB, false));
}

/// The files of the second reading came after the first request, so only a second request reaches them.
#[test]
fn a_service_that_read_new_files_gets_the_next_request_sooner() {
    let mut requests = CacheRequests::new();
    assert!(requests.ask(S, 564 * MIB, false));
    assert!(!requests.ask(3 * S, 676 * MIB, false));
    assert!(!requests.ask(7 * S, 570 * MIB, false));
    assert!(requests.ask(7 * S, 676 * MIB, false));
    assert!(!requests.ask(20 * S, 676 * MIB, false));
}

/// Another program can fill the cache again at once. The service then has as much memory as before.
#[test]
fn a_service_that_gave_memory_gets_the_next_request_sooner() {
    let mut requests = CacheRequests::new();
    assert!(requests.ask(S, 1024 * MIB, false));
    assert!(!requests.ask(4 * S, 130 * MIB, false));
    assert!(!requests.ask(5 * S, 1024 * MIB, false));
    assert!(requests.ask(6 * S, 1024 * MIB, false));
    // The memory of the first request does not count for the second one.
    assert!(!requests.ask(12 * S, 1024 * MIB, false));
}

/// The person starts a program after a request that came too early.
#[test]
fn a_need_does_not_wait_a_minute() {
    let mut requests = CacheRequests::new();
    assert!(requests.ask(S, 700 * MIB, false));
    assert!(!requests.ask(20 * S, 700 * MIB, false));
    assert!(requests.ask(20 * S, 700 * MIB, true));
    assert!(!requests.ask(21 * S, 700 * MIB, true));
    assert!(!requests.ask(30 * S, NOTHING_TO_GIVE - 1, true));
}

#[test]
fn the_cache_has_a_limit_until_much_memory_is_free() {
    let limit = CacheLimit::new();
    assert_eq!(limit.follow(1, SHORT), None);
    let (limit, has) = limit.follow(1, SHORT - 1).unwrap();
    assert!(has && limit.follow(1, 0).is_none() && limit.follow(1, PLENTY - 1).is_none());
    // The next service starts without a limit.
    assert!(limit.follow(2, PLENTY).is_none());
    assert_eq!(limit.follow(2, SHORT - 1).unwrap().1, true);
    let (limit, has) = limit.follow(1, PLENTY).unwrap();
    assert!(!has && limit == CacheLimit::new());
}
