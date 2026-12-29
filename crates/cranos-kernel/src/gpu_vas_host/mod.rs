#![forbid(unsafe_code)]
//! Kernel host for isolated per-client GPU Virtual Address Spaces (`PerClientGpuVasDomain`),
//! live 5-level Turing `MMU VER2` page-table walk verification, cross-client isolation,
//! revocable read-only surface export/import, single-client MMU fault quarantine, and
//! zero-leak teardown diagnostics (`GET /gpu/vas/clients`, `POST /gpu/vas/selftest`).

mod domain;
mod selftest;
mod selftest_adversarial;
mod selftest_walks;

pub(crate) use domain::{clients_status_json, create_client_vas, destroy_client_vas};
pub(crate) use selftest::run_selftest_json;
