#![forbid(unsafe_code)]
//! Mediated Ring-3 USB serial driver (`CDC-ACM`, `FTDI`, `CP210x`), bidirectional bounded ring
//! leases, recorded-transfer replay harness, and watchdog fault-recovery supervisor
//! (Track F Stage 4, extends #173 & #2).

mod descriptor;
mod driver;
mod lease;
mod protocol;
mod replay;

pub use descriptor::*;
pub use driver::*;
pub use lease::*;
pub use protocol::*;
pub use replay::*;
