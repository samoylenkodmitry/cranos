use super::*;

struct Guest {
    dev: Device,
    ram: Vec<u8>,
    clear: Clear,
}

const CLEAR: [u32; 15] = [
    52,
    0,
    CLEAR_TEXTURE,
    5,
    0,
    0,
    0,
    0,
    64,
    32,
    1,
    0x733811ab,
    0,
    0,
    0,
];
const READ_ALL: [u32; 12] = [0, 0, 0, 64, 32, 1, 0, 0, 5, 0, 0, 0];
const PAGES: [u32; 10] = [5, 2, 8192, 0, 4096, 0, 0, 0, 4096, 0];

fn request(op: u32, ctx: u32, args: &[u32]) -> Vec<u8> {
    [op, 1, 21, 42, ctx, 0]
        .iter()
        .chain(args)
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

impl Guest {
    fn send(&mut self, op: u32, ctx: u32, args: &[u32]) -> u32 {
        let bytes = request(op, ctx, args);
        let response = self.dev.execute(&bytes, &mut self.ram, self.clear);
        assert_eq!(&response[4..16], &bytes[4..16]);
        u32::from_le_bytes(response[..4].try_into().unwrap())
    }

    fn new() -> Self {
        let mut g = Guest {
            dev: Device::default(),
            ram: vec![0x32; 12288],
            clear: reference_clear,
        };
        assert_eq!(g.send(NEW_CONTEXT, 3, &[0; 18]), OK);
        assert_eq!(
            g.send(CREATE, 0, &[5, 2, 67, 2, 64, 32, 1, 1, 0, 0, 0, 0]),
            OK
        );
        assert_eq!(g.send(ATTACH_CONTEXT, 3, &[5, 0]), OK);
        g
    }
}

#[test]
fn sparse_high_ram_splits_fences_and_pixels_across_noncontiguous_frames() {
    use crate::guest_memory::{HIGH_RAM_GPA_BASE, LOW_RAM_MAX_BYTES};
    use crate::npt_plan::PAGE_2M;

    let mem = GuestMemTable::sparse((LOW_RAM_MAX_BYTES + 2 * PAGE_2M) as usize);
    let first = (LOW_RAM_MAX_BYTES / PAGE_2M) as usize;
    let split = HIGH_RAM_GPA_BASE + PAGE_2M;
    let mut frames = vec![0x32u8; (2 * PAGE_2M) as usize];
    let base = frames.as_mut_ptr() as u64;
    mem.set_chunk_hpa(first, base + PAGE_2M);
    let mut g = Guest::new();
    let backing = request(BACKING, 0, &[5, 1, (split - 4096) as u32, 1, 8192, 0]);
    let out = split - 12;
    // An absent second frame must leave both the reply and texture unchanged.
    let mut attach = || unsafe {
        g.dev
            .service_guest(&backing, out, &mem, g.clear, &mut |_, _| true)
    };
    assert_eq!(attach(), None);
    assert_eq!(unsafe { mem.read_u32(out) }, Some(0x32323232));
    mem.set_chunk_hpa(first + 1, base);
    assert_eq!(attach(), Some(24));
    assert_eq!(unsafe { mem.read_u32(out) }, Some(OK));
    assert_eq!(unsafe { mem.read_u64(out + 8) }, Some((42 << 32) | 21));

    assert_eq!(g.send(SUBMIT, 3, &CLEAR), OK);
    let read = request(READ, 3, &READ_ALL);
    let written = unsafe {
        g.dev
            .service_guest(&read, HIGH_RAM_GPA_BASE, &mem, g.clear, &mut |_, _| true)
    };
    assert_eq!(written, Some(24));
    assert_eq!(unsafe { mem.read_u32(HIGH_RAM_GPA_BASE) }, Some(OK));
    for page in [&frames[..4096], &frames[frames.len() - 4096..]] {
        assert!(
            page.chunks_exact(4)
                .all(|p| p == 0x733811abu32.to_le_bytes())
        );
    }
}

#[test]
fn failed_private_mapping_returns_a_fenced_error_before_any_pixels_change() {
    let mut g = Guest::new();
    assert_eq!(g.send(BACKING, 0, &PAGES), OK);
    assert_eq!(g.send(SUBMIT, 3, &CLEAR), OK);
    let mem = GuestMemTable::linear(g.ram.as_mut_ptr() as u64, g.ram.len());
    let read = request(READ, 3, &READ_ALL);
    let mut prepare = |gpa, _| gpa != 0; // Second backing page remains shared.
    let written = unsafe {
        g.dev
            .service_guest(&read, 4096, &mem, g.clear, &mut prepare)
    };
    assert_eq!(written, Some(24));
    assert_eq!(&g.ram[4096..4100], &INVALID.to_le_bytes());
    assert_eq!(&g.ram[4100..4112], &read[4..16]);
    assert!(
        g.ram[..4096]
            .iter()
            .chain(&g.ram[8192..])
            .all(|b| *b == 0x32)
    );
    assert_eq!(g.dev.stats().readbacks, 0);
    assert_eq!(g.dev.stats().errors, 1);
}

#[test]
fn fenced_readback_only_writes_attached_pages() {
    let mut g = Guest::new();
    assert_eq!(g.send(BACKING, 0, &PAGES), OK);
    assert_eq!(g.send(READ, 3, &READ_ALL), INVALID);
    assert_eq!(g.send(SUBMIT, 3, &CLEAR), OK);
    assert!(g.ram.iter().all(|b| *b == 0x32));
    assert_eq!(g.send(READ, 3, &READ_ALL), OK);
    let stats = g.dev.stats();
    assert_eq!(
        (stats.clears, stats.readbacks, stats.fences, stats.errors),
        (1, 1, 6, 1)
    );
    for (i, p) in g.ram.chunks_exact(4).enumerate() {
        if (1024..2048).contains(&i) {
            assert_eq!(p, [0x32; 4]);
        } else {
            assert_eq!(p, 0x733811abu32.to_le_bytes());
        }
    }
    assert_eq!(g.send(DETACH, 0, &[5, 0]), OK);
    assert_eq!(g.send(READ, 3, &READ_ALL), INVALID);
    assert_eq!(g.send(UNREF, 0, &[5, 0]), OK);
    assert_eq!(g.send(SUBMIT, 3, &CLEAR), RESOURCE);
}

#[test]
fn lost_context_and_failed_clear_never_publish_stale_pixels() {
    let mut g = Guest::new();
    assert_eq!(g.send(BACKING, 0, &PAGES), OK);
    assert_eq!(g.send(SUBMIT, 3, &CLEAR), OK);
    assert_eq!(g.send(SUBMIT, 4, &CLEAR), CONTEXT);
    g.clear = |_, _, _, bytes| {
        bytes[0] = 3;
        false
    };
    assert_eq!(g.send(SUBMIT, 3, &CLEAR), FAILED);
    assert_eq!(g.send(READ, 3, &READ_ALL), FAILED);
    g.clear = |_, _, _, _| panic!("retried a failed renderer");
    assert_eq!(g.send(SUBMIT, 3, &CLEAR), FAILED);
    assert_eq!(g.send(DROP_CONTEXT, 3, &[]), OK);
    let mut fresh = Guest::new();
    assert_eq!(fresh.send(DROP_CONTEXT, 3, &[]), OK);
    assert_eq!(fresh.send(SUBMIT, 3, &CLEAR), CONTEXT);
    assert!(g.ram.iter().all(|b| *b == 0x32));
}

#[test]
fn invalid_descriptors_and_unknown_commands_never_reach_the_renderer() {
    let mut g = Guest::new();
    g.clear = |_, _, _, _| panic!("unexpected submit");
    for (idx, value) in [
        (1, 9),
        (2, u32::MAX - 4095),
        (3, u32::MAX),
        (4, 0),
        (6, 12288),
    ] {
        let mut pages = PAGES;
        pages[idx] = value;
        assert_eq!(g.send(BACKING, 0, &pages), INVALID);
    }
    for (idx, value) in [(0, 48), (2, 0), (5, 1), (8, 1025), (10, 2)] {
        let mut cmd = CLEAR;
        cmd[idx] = value;
        assert_eq!(g.send(SUBMIT, 3, &cmd), INVALID);
    }
    for n in 0..CLEAR.len() {
        assert_ne!(g.send(SUBMIT, 3, &CLEAR[..n]), OK);
    }
    assert_eq!(
        g.send(CREATE, 0, &[2, 2, 67, 2, u32::MAX, 32, 1, 1, 0, 0, 0, 0]),
        INVALID
    );
    assert_eq!(g.send(BACKING, 0, &PAGES), OK);
}
