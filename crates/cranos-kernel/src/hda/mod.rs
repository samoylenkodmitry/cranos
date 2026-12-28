//! Pure bare-metal Intel High Definition Audio (HDA 1.0a) PCIe driver & synthesizer.
//!
//! Talks directly to PCIe class `04:03` controllers (tested on QEMU `intel-hda` / `hda-duplex`
//! and bare-metal AMD Starship/Matisse `1022:1487` + Realtek ALC293 speakers/headphones):
//! - Auto-maps HDA BAR0 as PAT UC and enables PCI Memory Space + Bus Master.
//! - Uses CORB/RIRB DMA verb transport (with Immediate Command fallback).
//! - Dynamically walks the codec AFG widget graph (Speaker / Line-Out / HP-Out Pin ->
//!   Mixer/Selector -> Audio Output DAC), powers D0, enables EAPD + Pin Out/HP, and
//!   routes Output Stream 1 at 48 kHz 16-bit stereo PCM via a Buffer Descriptor List (BDL).
//! - Provides both blocking melody synthesis (`play_melody`, `play_tone`) and non-blocking
//!   fire-and-forget hardware DMA sound effects (`play_sfx_async`) for 60 FPS CranScript apps.

mod codec;
mod dma;
mod lifecycle;
mod playback;
mod regs;
pub mod stream;

pub use lifecycle::{
    claimed_pci_bdf, disconnect_output, disconnects, drain_mic_f32, init, is_mic_ready, is_playing,
    is_ready, is_usable, poll, poll_mic, restart_output, restarts, resume_after_s3, set_hw_volume,
    shutdown, start_mic, state, stop, stop_mic, stop_speakers_only, summary_line, suspend_for_s3,
};
#[cfg(feature = "desktop-demo")]
pub use playback::play_pcm_f32_stereo;
pub use playback::{
    Output, OutputError, play_chord_async, play_drum_async, play_melody, play_sfx_async,
    play_tone_blocking,
};
pub use regs::WaveKind;

use codec::HdaController;
use regs::{ASYNC_STOP_NS, DEVICE, PCM_BUF_BYTES};
