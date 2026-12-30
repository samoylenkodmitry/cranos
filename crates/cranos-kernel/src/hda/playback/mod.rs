mod output;
mod pcm;
mod synth;

pub use output::{Output, OutputError};
#[cfg(feature = "desktop-demo")]
pub use pcm::play_pcm_f32_stereo;
pub use synth::{
    play_chord_async, play_drum_async, play_melody, play_sfx_async, play_tone_blocking,
};
