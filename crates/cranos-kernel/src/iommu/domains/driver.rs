use alloc::string::String;

use cranos_x86::iommu::{
    DRIVER_DMA_IOVA_BASE, IommuEventLog, IsolationSession, ReadWindow, TeardownOutcome,
    TeardownReset,
};

use super::super::amd_vi::BareMetalIommu;
use super::super::vtd::BareMetalVtd;

pub(in super::super) enum DriverIsolationSession {
    AmdVi(IsolationSession<BareMetalIommu>),
    IntelVtd(IsolationSession<BareMetalVtd>),
}

/// Active 4 KiB-granular hardware IOMMU (AMD-Vi or Intel VT-d) isolation domain confining one
/// unclaimed PCI function to its mapped DMA buffer at [`DRIVER_DMA_IOVA_BASE`] (or zero mapped
/// pages for MSI-only drivers).
pub struct DriverPciIsolationGuard {
    bdf: (u8, u8, u8),
    backend: &'static str,
    pub(in super::super) session: DriverIsolationSession,
}

impl DriverPciIsolationGuard {
    pub(super) const fn new(
        bdf: (u8, u8, u8),
        backend: &'static str,
        session: DriverIsolationSession,
    ) -> Self {
        Self {
            bdf,
            backend,
            session,
        }
    }

    pub const fn bdf(&self) -> (u8, u8, u8) {
        self.bdf
    }

    pub const fn backend(&self) -> &'static str {
        self.backend
    }

    pub fn open_read_window(&mut self, window: ReadWindow) -> Result<(), String> {
        match &mut self.session {
            DriverIsolationSession::AmdVi(s) => s.open_read_window(window),
            DriverIsolationSession::IntelVtd(s) => s.open_read_window(window),
        }
    }

    #[must_use]
    pub fn close_read_window(&mut self) -> bool {
        match &mut self.session {
            DriverIsolationSession::AmdVi(s) => s.close_read_window(),
            DriverIsolationSession::IntelVtd(s) => s.close_read_window(),
        }
    }

    pub fn enable_bus_master(&mut self) {
        match &mut self.session {
            DriverIsolationSession::AmdVi(s) => s.enable_isolated_bus_master(),
            DriverIsolationSession::IntelVtd(s) => s.enable_isolated_bus_master(),
        }
    }

    pub fn enable_bus_master_no_intx(&mut self) {
        match &mut self.session {
            DriverIsolationSession::AmdVi(s) => s.enable_isolated_bus_master_no_intx(),
            DriverIsolationSession::IntelVtd(s) => s.enable_isolated_bus_master_no_intx(),
        }
    }

    pub const fn iova_base(&self) -> u64 {
        DRIVER_DMA_IOVA_BASE
    }

    pub fn read_event_log(&self) -> IommuEventLog {
        match &self.session {
            DriverIsolationSession::AmdVi(s) => s.read_event_log(),
            DriverIsolationSession::IntelVtd(s) => s.read_event_log(),
        }
    }

    pub fn has_io_page_fault_for(&self, expected_devid: u16) -> bool {
        match &self.session {
            DriverIsolationSession::AmdVi(s) => s.has_io_page_fault_for(expected_devid),
            DriverIsolationSession::IntelVtd(s) => s.has_io_page_fault_for(expected_devid),
        }
    }

    pub fn release_with_reset(self, reset: TeardownReset) -> TeardownOutcome {
        match self.session {
            DriverIsolationSession::AmdVi(s) => s.release_with_reset(reset),
            DriverIsolationSession::IntelVtd(s) => s.release_with_reset(reset),
        }
    }

    pub fn quarantine_unverified_drain(self) -> TeardownOutcome {
        match self.session {
            DriverIsolationSession::AmdVi(s) => s.quarantine_unverified_drain(),
            DriverIsolationSession::IntelVtd(s) => s.quarantine_unverified_drain(),
        }
    }
}
