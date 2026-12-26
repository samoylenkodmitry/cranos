//! Headless virtio-gpu control queue. Implement only full RGBA8 texture
//! clears and readback. No advertised OpenGL or Vulkan capability sets.
//! The backend sees dimensions and a color, never client addresses or code.
use crate::guest_mem::GuestMemTable;
use alloc::vec::Vec;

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
    spare_textures: Vec<Texture>,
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
    dst.as_chunks_mut::<4>().0.fill(color);
    true
}

impl Device {
    /// Pre-allocates internal object tables up to `MAX_OBJECTS` so steady-state
    /// context/texture churn stays free of table reallocations.
    pub fn reserve_objects(&mut self) {
        self.contexts
            .reserve(MAX_OBJECTS.saturating_sub(self.contexts.len()));
        self.textures
            .reserve(MAX_OBJECTS.saturating_sub(self.textures.len()));
        self.spare_textures
            .reserve(MAX_OBJECTS.saturating_sub(self.spare_textures.len()));
    }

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
        if (24..=MAX_REQUEST).contains(&bytes.len()) && bytes.len().is_multiple_of(4) {
            let mut words_buf = [0u32; MAX_REQUEST / 4];
            let words_len = bytes.len() / 4;
            for (dst, chunk) in words_buf[..words_len]
                .iter_mut()
                .zip(bytes.as_chunks::<4>().0)
            {
                *dst = u32::from_le_bytes(*chunk);
            }
            let words = &words_buf[..words_len];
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
                let mut tex = if let Some(pos) = self
                    .spare_textures
                    .iter()
                    .position(|s| s.pixels.capacity() >= size)
                {
                    self.spare_textures.swap_remove(pos)
                } else {
                    self.spare_textures.pop().unwrap_or_else(|| Texture {
                        id,
                        context: None,
                        width,
                        height,
                        pages: Vec::new(),
                        pixels: Vec::new(),
                        valid: false,
                    })
                };
                tex.id = id;
                tex.context = None;
                tex.width = width;
                tex.height = height;
                tex.pages.clear();
                tex.pixels.clear();
                tex.pixels.resize(size, 0);
                tex.valid = false;
                self.textures.push(tex);
            }
            (UNREF, &[id, _]) => {
                let pos = self
                    .textures
                    .iter()
                    .position(|t| t.id == id)
                    .ok_or(RESOURCE)?;
                let mut tex = self.textures.swap_remove(pos);
                if self.spare_textures.len() < MAX_OBJECTS {
                    tex.pages.clear();
                    tex.pixels.clear();
                    tex.context = None;
                    tex.valid = false;
                    self.spare_textures.push(tex);
                }
            }
            (BACKING, [id, count, entries @ ..]) => {
                let t = self.texture(*id)?;
                if !t.pages.is_empty()
                    || !entries.len().is_multiple_of(4)
                    || entries.len() / 4 != *count as usize
                {
                    return Err(INVALID);
                }
                let entry_count = *count as usize;
                let mut total = 0usize;
                let layout = mem.layout();
                for e in entries.as_chunks::<4>().0 {
                    let gpa = e[0] as u64 | (e[1] as u64) << 32;
                    let len = e[2] as usize;
                    if !gpa.is_multiple_of(4096) || len == 0 || !len.is_multiple_of(4096) {
                        return Err(INVALID);
                    }
                    layout.gpa_to_offset(gpa, len).ok_or(INVALID)?;
                    total = total.checked_add(len).ok_or(INVALID)?;
                }
                if total != t.pixels.len().next_multiple_of(4096) {
                    return Err(INVALID);
                }
                t.pages.reserve(entry_count);
                for e in entries.as_chunks::<4>().0 {
                    let gpa = e[0] as u64 | (e[1] as u64) << 32;
                    let len = e[2] as usize;
                    // Private frames can change between attachment and readback.
                    t.pages.push((gpa, len));
                }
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
use alloc::vec;

#[cfg(test)]
#[path = "tests/render_tests.rs"]
mod tests;
