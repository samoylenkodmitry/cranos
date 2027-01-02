use cranos_runtime::{
    audio::{FRAME_BYTES, PACKET_BYTES, mixer::Source},
    kernel_hda_i2c_pci_boot_hotpath::validate_guest_audio_len,
    surface::Binding,
};

use super::engine::{PLAYER, SPARE, service};

pub struct Guest(Binding);

impl Guest {
    pub fn open(id: Binding) -> Option<Self> {
        // Always open a mixer slot so container audio works on local speakers, CranVR headset,
        // or headless hosts where a headset connects mid-session.
        PLAYER.lock().open(Source::Guest(id)).then(|| Self(id))
    }
}

impl Drop for Guest {
    fn drop(&mut self) {
        PLAYER.lock().close(Source::Guest(self.0));
    }
}

// Copy from an already translated guest page. Another vCPU can write the page
// during the copy. No Rust reference to guest RAM escapes the hypercall.
pub unsafe fn packet(id: Binding, host: u64, len: usize) -> Option<u64> {
    if !validate_guest_audio_len(len, PACKET_BYTES, FRAME_BYTES) {
        return None;
    }
    if crate::live_window::is_hidden(id.surface) {
        return Some(len as u64);
    }
    let mut buf = [0u8; PACKET_BYTES];
    for (i, byte) in buf[..len].iter_mut().enumerate() {
        *byte = unsafe { (host as *const u8).add(i).read_volatile() };
    }
    let mut player = PLAYER.lock();
    // The step has the time of the packet. A packet that finds a gap is therefore late.
    let now = crate::cpu::now_nanos();
    let owner = Source::Guest(id);
    let written = player.mixer.write_or_drop(now, owner, &buf[..len])?;
    service(&mut player, crate::audio::route(), now, false);
    SPARE.packet(crate::cpu::now_nanos().saturating_sub(now));
    Some(written as u64)
}
