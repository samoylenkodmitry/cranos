//! The compiled shaders of containers in the RAM, in the record for the disk and on their way to the service.
use core::num::NonZeroU64;

use cranos_runtime::container_shaders::{
    MOST_IN_ALL, MOST_IN_SET, ShaderLink, ShaderSets, StartFiles, clean_name, clean_program, parts,
};
use cranos_runtime::gpu_protocol::MAX_PAYLOAD;

fn number(n: u64) -> NonZeroU64 {
    NonZeroU64::new(n).unwrap()
}

fn answer(size: usize, part: &[u8]) -> Vec<u8> {
    [&(size as u64).to_le_bytes(), part].concat()
}

#[test]
fn a_record_keeps_the_sets_and_their_order() {
    let mut sets = ShaderSets::new();
    assert!(sets.put("a", vec![1; 10]) && sets.put("b", vec![2; 20]));
    assert!(!sets.put("a", vec![1; 10]), "the same set needs no save");
    assert!(sets.put("a", vec![3; 11]));
    assert!(!sets.put("a", Vec::new()) && !sets.put("a", vec![0; MOST_IN_SET + 1]) && !sets.put("", vec![1]));
    let mut bytes = sets.to_bytes();
    bytes.resize(4096, 0);
    let mut back = ShaderSets::from_bytes(&bytes).unwrap();
    assert_eq!(back, sets);
    assert_eq!(back.start("a").as_deref(), Some(&[3; 11][..]));
    assert_eq!(back.start("c"), None);
    for len in 0..sets.to_bytes().len() {
        assert_eq!(ShaderSets::from_bytes(&bytes[..len]), None);
    }
    assert_eq!(ShaderSets::from_bytes(&[0; 64]), None);
}

#[test]
fn the_set_with_the_longest_wait_goes_first() {
    let mut sets = ShaderSets::new();
    for name in ["a", "b"] {
        assert!(sets.put(name, vec![0; MOST_IN_ALL / 2]));
    }
    assert!(sets.start("a").is_some());
    assert!(sets.put("c", vec![0; 1]));
    assert!(sets.start("b").is_none() && sets.start("a").is_some() && sets.start("c").is_some());
}

#[test]
fn a_program_has_one_set_from_a_clean_start() {
    let (old, new) = (clean_name("image/program+venus", 1), clean_name("image/program+venus", u64::MAX));
    let other = clean_name("image/program", 1);
    assert_eq!(clean_program(&old), Some("image/program+venus"));
    assert_eq!(clean_program("image/program+venus"), None);
    let mut sets = ShaderSets::new();
    for name in [&old, &other, "image/program+venus"] {
        assert!(sets.put(name, vec![1]));
    }
    // A new version of the image replaces only the set of the old version.
    assert!(sets.put(&new, vec![2]) && !sets.put(&new, vec![2]));
    assert!(!sets.has(&old) && sets.has(&new) && sets.has(&other) && sets.has("image/program+venus"));
}

#[test]
fn a_set_from_this_power_on_is_newer_than_the_record() {
    let (mut now, mut disk) = (ShaderSets::new(), ShaderSets::new());
    now.put("a", vec![9]);
    disk.put("a", vec![1]);
    disk.put("b", vec![2]);
    now.add_older(disk);
    assert_eq!((now.start("a").as_deref(), now.start("b").as_deref()), (Some(&[9][..]), Some(&[2][..])));
    assert!(now.retain(|name| name != "b") && !now.retain(|name| name != "b"));
    assert!(now.start("b").is_none());
}

#[test]
fn the_link_takes_one_set_after_the_other() {
    let mut link = ShaderLink::default();
    assert!(link.opens(number(1)) && !link.opens(number(1)) && link.opens(number(2)));
    link.closed(number(1));
    link.closed(number(2));
    link.closed(number(2));
    let first = link.next_request(10).unwrap();
    assert_eq!(first, *[1u64.to_le_bytes(), 0u64.to_le_bytes()].concat());
    assert!(link.next_request(11).is_none(), "the service hands out one set at a time");
    assert!(link.answer(99, Some(&answer(3, b"abc")), 11).is_none(), "the answer belongs to no request");
    let rest = link.answer(10, Some(&answer(5, b"abc")), 11).unwrap();
    assert_eq!(rest, *[1u64.to_le_bytes(), 3u64.to_le_bytes()].concat());
    assert!(link.answer(11, Some(&answer(5, b"de")), 12).is_none());
    assert_eq!(link.take_ready(), Some((number(1), b"abcde".to_vec())));
    assert!(link.next_request(12).is_some() && link.is_busy());
    assert!(link.answer(12, Some(&answer(0, b"")), 13).is_none());
    assert!(link.take_ready().is_none() && !link.is_busy() && link.next_request(13).is_none());
}

#[test]
fn a_wrong_answer_ends_only_its_set() {
    let short = 4u64.to_le_bytes();
    let wrong: [Option<Vec<u8>>; 5] =
        [None, Some(vec![0; 3]), Some(answer(2, b"abc")), Some(answer(MOST_IN_SET + 1, b"a")), Some(short.to_vec())];
    for payload in wrong {
        let mut link = ShaderLink::default();
        link.closed(number(1));
        link.closed(number(2));
        assert!(link.next_request(1).is_some());
        assert!(link.answer(1, payload.as_deref(), 2).is_none());
        assert!(link.take_ready().is_none() && link.next_request(2).is_some());
    }
}

#[test]
fn a_large_set_goes_in_parts() {
    let set: Vec<u8> = (0..2 * MAX_PAYLOAD + 5).map(|at| at as u8).collect();
    let clean = |byte| (clean_name("image/program", 1), vec![byte; 3].into());
    let files = StartFiles { own: Some(set.clone().into()), clean: vec![clean(1), clean(2)] };
    let sent = |is_new| {
        let mut all = Vec::new();
        for (place, bytes) in parts(Some(number(7)), &files, is_new) {
            assert_eq!(place, *[7u64.to_le_bytes(), (all.len() as u64).to_le_bytes()].concat());
            assert!(place.len() + bytes.len() <= MAX_PAYLOAD);
            all.extend_from_slice(bytes);
        }
        all
    };
    // An empty file stands before each set of a clean start.
    let clean = [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 2, 2, 2];
    assert_eq!(sent(true), [&set[..], &clean].concat());
    assert_eq!(sent(false), clean, "the service has newer files of the container");
}

#[test]
fn a_start_gets_the_sets_of_all_its_programs() {
    let names = ["a", "b", "c"].map(|program| clean_name(program, 1));
    let mut sets = ShaderSets::new();
    sets.put("shared", vec![9; 5]);
    sets.put(&names[2], vec![3; 5]);
    sets.put(&names[0], vec![1; 5]);
    let files = sets.for_start(Some("shared"), &names);
    assert_eq!(files.own.as_deref(), Some(&[9; 5][..]));
    assert_eq!(files.clean, [(names[0].clone(), vec![1; 5].into()), (names[2].clone(), vec![3; 5].into())]);
    // A temporary start names no container, so it gets nothing of one.
    assert_eq!(sets.for_start(None, &names), StartFiles { own: None, ..files });
    assert_eq!(sets.for_start(Some("other"), &[]), StartFiles::default());
    // The own files have the first place in one message to the service.
    sets.put("shared", vec![9; MOST_IN_SET - 20]);
    let files = sets.for_start(Some("shared"), &names);
    assert_eq!((files.own.unwrap().len(), files.clean.len()), (MOST_IN_SET - 20, 1));
}
