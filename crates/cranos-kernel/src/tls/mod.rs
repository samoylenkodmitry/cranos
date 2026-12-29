//! Pure-Rust bare-metal TLS 1.3 client with Mozilla root CA X.509 verification.
//!
//! Uses `embedded-tls` (blocking, zero C, zero `getrandom`) with `rustls-webpki` and
//! `webpki-roots`, pure-Rust RustCrypto signature verifiers (ECDSA P-256/P-384, Ed25519,
//! RSA PKCS#1 v1.5, RSA-PSS), CMOS RTC UTC validity checks and the random source of the kernel.

mod algs;
mod exchange;
mod scratch;
mod socket;
mod verifier;

pub use exchange::https_exchange_async;
