//! Multi-core SMP synchronization, `hermit-abi` futex, and per-core `%fs:` TLS self-tests.
//!
//! Exposed via `POST /smp/selftest` and `GET /smp/tls_check` so both QEMU/KVM (`-smp 4`)
//! and bare-metal multi-core hardware (16 physical cores) can verify cross-core `std::sync`,
//! `SpinMutex`, `Arc`, per-core `%fs:` TLS isolation, Ring-0 nested fault TLS preservation,
//! and AMD SVM `VMSAVE`/`VMLOAD` TLS preservation end-to-end.

mod cond_futex;
mod run;
mod tls;
mod wakes;

pub use run::run_selftest_json;
pub use tls::tls_check_json;
pub(crate) use tls::{read_bsp_tls_sentinel, set_bsp_tls_sentinel};
