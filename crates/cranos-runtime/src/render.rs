//! Headless virtio-gpu control queue. Implement only full RGBA8 texture
//! clears and readback. No advertised OpenGL or Vulkan capability sets.
//! The backend sees dimensions and a color, never client addresses or code.
use crate::guest_mem::GuestMemTable;
use alloc::{vec, vec::Vec};

pub const MAX_BYTES: usize = 256 * 1024;
const MAX_OBJECTS: usize = 8;
const MAX_PAGES: usize = MAX_BYTES / 4096;
pub const MAX_REQUEST: usize = 32 + 16 * MAX_PAGES;
const OK: u32 = 0x1100;
const FAILED: u32 = 0x1200;
const RESOURCE: u32 = 0x1203;
const CONTEXT: u32 = 0x1204;
const INVALID: u32 = 0x1205;
const UNREF: u32 = 0x102;
const BACKING: u32 = 0x106;
const DETACH: u32 = 0x107;
const NEW_CONTEXT: u32 = 0x200;
const DROP_CONTEXT: u32 = 0x201;
const ATTACH_CONTEXT: u32 = 0x202;
const DETACH_CONTEXT: u32 = 0x203;
const CREATE: u32 = 0x204;
const READ: u32 = 0x206;
const SUBMIT: u32 = 0x207;
const CLEAR_TEXTURE: u32 = (12 << 16) | 47;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Backend {
    Reference,
    Hardware,
    Venus,
    DirectGpu,
}

#[derive(Clone, Copy, Default)]
pub struct Stats {
    pub clears: u64,
    pub readbacks: u64,
    pub fences: u64,
    pub errors: u64,
}

#[derive(Default)]
pub struct Device {
    stats: Stats,
    failed: bool,
    contexts: Vec<u32>,
    textures: Vec<Texture>,
}

struct Texture {
    id: u32,
    context: Option<u32>,
    width: u32,
    height: u32,
    pages: Vec<(u64, usize)>,
    pixels: Vec<u8>,
    valid: bool,
}

impl Texture {
    fn full_box(&self) -> [u32; 6] {
        [0, 0, 0, self.width, self.height, 1]
    }

    fn check_owner(&self, ctx: u32) -> Result<(), u32> {
        if self.context == Some(ctx) {
            Ok(())
        } else {
            Err(CONTEXT)
        }
    }
}

pub type Clear = fn(u32, u32, [u8; 4], &mut [u8]) -> bool;

pub fn reference_clear(_: u32, _: u32, color: [u8; 4], dst: &mut [u8]) -> bool {
    for pixel in dst.chunks_exact_mut(4) {
        pixel.copy_from_slice(&color);
    }
    true
}

impl Device {
    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// The caller freezes this VM until the command and any readback finish.
    /// Return a 24 byte control header even for invalid requests. Only echo
    /// a single-timeline fence, after the backend has finished.
    pub fn execute(&mut self, bytes: &[u8], ram: &mut [u8], clear: Clear) -> [u8; 24] {
        let mem = GuestMemTable::linear(ram.as_mut_ptr() as u64, ram.len());
        // The exclusive slice owns all guest bytes for this call.
        unsafe { self.execute_guest(bytes, &mem, clear, &mut |_, _| true) }
    }

    /// Execute a copied request and return the number of reply bytes written.
    /// The descriptor must hold a 24-byte header. Check the destination before
    /// executing a command that could change device state.
    ///
    /// # Safety
    /// The caller must keep the mappings stable through each transfer.
    /// A successful prepare must grant private, writable, identity-mapped
    /// RAM for the range, disjoint from the request and the device.
    pub unsafe fn service_guest(
        &mut self,
        bytes: &[u8],
        out: u64,
        mem: &GuestMemTable,
        clear: Clear,
        prepare: &mut impl FnMut(u64, usize) -> bool,
    ) -> Option<u32> {
        mem.layout().gpa_to_offset(out, 24)?;
        if !prepare(out, 24) || !mem.is_range_backed(out, 24) {
            return None;
        }
        let reply = unsafe { self.execute_guest(bytes, mem, clear, prepare) };
        // A reply may overlap texture backing. Write it after the pixels.
        unsafe { mem.write_bytes(out, &reply) }.then_some(reply.len() as u32)
    }

    unsafe fn execute_guest(
        &mut self,
        bytes: &[u8],
        mem: &GuestMemTable,
        clear: Clear,
        prepare: &mut impl FnMut(u64, usize) -> bool,
    ) -> [u8; 24] {
        let mut response = [0; 24];
        let mut code = INVALID;
        if (24..=MAX_REQUEST).contains(&bytes.len()) && bytes.len() % 4 == 0 {
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            if words[1] & 1 != 0 {
                response[4] = 1;
                response[8..16].copy_from_slice(&bytes[8..16]);
            }
            if words[1] <= 1 {
                code =
                    unsafe { self.command(words[0], words[4], &words[6..], mem, clear, prepare) }
                        .err()
                        .unwrap_or(OK);
                if code == OK {
                    self.stats.clears += u64::from(words[0] == SUBMIT);
                    self.stats.readbacks += u64::from(words[0] == READ);
                    self.stats.fences += u64::from(words[1] == 1);
                }
            }
        }
        self.stats.errors += u64::from(code != OK);
        self.failed |= code == FAILED;
        response[..4].copy_from_slice(&code.to_le_bytes());
        response
    }

    fn texture(&mut self, id: u32) -> Result<&mut Texture, u32> {
        self.textures
            .iter_mut()
            .find(|t| t.id == id)
            .ok_or(RESOURCE)
    }

    unsafe fn command(
        &mut self,
        op: u32,
        ctx: u32,
        v: &[u32],
        mem: &GuestMemTable,
        clear: Clear,
        prepare: &mut impl FnMut(u64, usize) -> bool,
    ) -> Result<(), u32> {
        // Do not retry a timed out device or return a previous frame.
        if self.failed && matches!(op, SUBMIT | READ) {
            return Err(FAILED);
        }
        match (op, v) {
            (NEW_CONTEXT, [len, 0, ..]) if v.len() == 18 && *len <= 64 => {
                if ctx == 0 || self.contexts.contains(&ctx) || self.contexts.len() >= MAX_OBJECTS {
                    return Err(CONTEXT);
                }
                self.contexts.push(ctx);
            }
            (DROP_CONTEXT, []) if self.contexts.contains(&ctx) => {
                self.contexts.retain(|id| *id != ctx);
                for t in &mut self.textures {
                    if t.context == Some(ctx) {
                        t.context = None;
                    }
                }
            }
            // PIPE_TEXTURE_2D, VIRGL_FORMAT_R8G8B8A8_UNORM, RENDER_TARGET.
            (CREATE, &[id, 2, 67, 2, width, height, 1, 1, 0, 0, 0, _]) => {
                if id == 0 || self.textures.len() >= MAX_OBJECTS || self.texture(id).is_ok() {
                    return Err(RESOURCE);
                }
                if !(16..=1024).contains(&width) || width % 16 != 0 || !(1..=1024).contains(&height)
                {
                    return Err(INVALID);
                }
                let size = (width * height * 4) as usize;
                if size > MAX_BYTES {
                    return Err(INVALID);
                }
                self.textures.push(Texture {
                    id,
                    context: None,
                    width,
                    height,
                    pages: Vec::new(),
                    pixels: vec![0; size],
                    valid: false,
                });
            }
            (UNREF, &[id, _]) => {
                self.texture(id)?;
                self.textures.retain(|t| t.id != id);
            }
            (BACKING, [id, count, entries @ ..]) => {
                let t = self.texture(*id)?;
                if !t.pages.is_empty()
                    || entries.len() % 4 != 0
                    || entries.len() / 4 != *count as usize
                {
                    return Err(INVALID);
                }
                let mut pages = Vec::new();
                let mut total = 0usize;
                let layout = mem.layout();
                for e in entries.chunks_exact(4) {
                    let gpa = e[0] as u64 | (e[1] as u64) << 32;
                    let len = e[2] as usize;
                    if !gpa.is_multiple_of(4096) || len == 0 || !len.is_multiple_of(4096) {
                        return Err(INVALID);
                    }
                    layout.gpa_to_offset(gpa, len).ok_or(INVALID)?;
                    total = total.checked_add(len).ok_or(INVALID)?;
                    // Private frames can change between attachment and readback.
                    pages.push((gpa, len));
                }
                if total != t.pixels.len().next_multiple_of(4096) {
                    return Err(INVALID);
                }
                t.pages = pages;
            }
            (DETACH, &[id, _]) => self.texture(id)?.pages.clear(),
            (ATTACH_CONTEXT, &[id, _]) if self.contexts.contains(&ctx) => {
                let t = self.texture(id)?;
                if t.context.is_some() {
                    return Err(CONTEXT);
                }
                t.context = Some(ctx);
            }
            (DETACH_CONTEXT, &[id, _]) => {
                let t = self.texture(id)?;
                t.check_owner(ctx)?;
                t.context = None;
            }
            (SUBMIT, [52, _, CLEAR_TEXTURE, id, 0, b @ .., color, 0, 0, 0]) => {
                let t = self.texture(*id)?;
                t.check_owner(ctx)?;
                if b != t.full_box() {
                    return Err(INVALID);
                }
                t.valid = false;
                if !clear(t.width, t.height, color.to_le_bytes(), &mut t.pixels) {
                    return Err(FAILED);
                }
                t.valid = true;
            }
            (READ, [b @ .., 0, 0, id, 0, 0, 0]) => {
                let t = self.texture(*id)?;
                t.check_owner(ctx)?;
                if b != t.full_box() || !t.valid || t.pages.is_empty() {
                    return Err(INVALID);
                }
                // Resolve all demand and copy-on-write faults before the first pixel.
                for &(gpa, len) in &t.pages {
                    if mem.layout().gpa_to_offset(gpa, len).is_none()
                        || !prepare(gpa, len)
                        || !mem.is_range_backed(gpa, len)
                    {
                        return Err(INVALID);
                    }
                }
                let mut bytes = &t.pixels[..];
                for &(gpa, len) in &t.pages {
                    let size = len.min(bytes.len());
                    if !unsafe { mem.write_bytes(gpa, &bytes[..size]) } {
                        return Err(INVALID);
                    }
                    bytes = &bytes[size..];
                }
            }
            _ => return Err(INVALID),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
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
}
