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
#[path = "tests/render_tests.rs"]
mod tests;
