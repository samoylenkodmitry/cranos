//! Fail-closed ACPI S3 device suspend/resume dependency DAG, transactional rollback,
//! wake-source allowlist (`CRNS3P01`), wake-lock security invariant, and `< 1 s` resume
//! latency budget gate with 16-cycle CRC32-verified history ring (`CRNS3H01`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;

/// Binary magic header for persisted [`WakePolicy`] (`CRNS3P01`).
pub const WAKE_POLICY_MAGIC: [u8; 8] = *b"CRNS3P01";
/// Wire format version for [`WakePolicy`].
pub const WAKE_POLICY_VERSION: u8 = 1;
const WAKE_POLICY_BYTES: usize = 16;

/// Binary magic header for persisted [`S3HistoryRing`] (`CRNS3H01`).
pub const S3_HISTORY_MAGIC: [u8; 8] = *b"CRNS3H01";
/// Wire format version for [`S3HistoryRing`].
pub const S3_HISTORY_VERSION: u8 = 1;
/// Maximum number of S3 suspend/resume cycle entries retained in [`S3HistoryRing`].
pub const S3_HISTORY_CAPACITY: usize = 16;

const S3_HISTORY_HEADER_BYTES: usize = 20;
const S3_HISTORY_ENTRY_BYTES: usize = 72;
const S3_HISTORY_TRAILER_BYTES: usize = 4;

/// Maximum bare-metal S3 resume latency target in microseconds (`< 1,000 ms`).
pub const S3_BAREMETAL_TARGET_US: u64 = 1_000_000;
/// Calibrated QEMU/KVM CI S3 resume tolerance in microseconds (`2,500 ms`).
pub const S3_QEMU_TARGET_US: u64 = 2_500_000;

/// Hardware/subsystem nodes orchestrated across ACPI S3 suspend and resume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeviceNodeId {
    /// Platform IOMMU / AMD-Vi / VT-d remapping unit.
    Iommu,
    /// PCIe root ports and upstream bridges.
    PcieRootPort,
    /// Legacy PS/2 i8042 keyboard/mouse controller (`CTR_XLATE` restore).
    Ps2I8042,
    /// NVMe storage controllers and admin/I/O queues.
    NvmeStorage,
    /// Discrete GPU hardware (VRAM / WPR2 / GSP).
    DiscreteGpu,
    /// Mediated GPU service daemon hosting Vulkan/Venus clients.
    GpuService,
    /// GOP / DRM scanout display framebuffer.
    DisplayCover,
    /// Lock-screen shadow blanker and pre-input cover guard.
    LockScreenGuard,
    /// High Definition Audio controller and codecs.
    AudioHda,
    /// xHCI USB host controller.
    Xhci,
    /// USB HID keyboards, mice, and touchpads.
    UsbHid,
    /// Wired/wireless network controllers and link state.
    Network,
    /// Active virtual machine pools and Ring-3 workload containers.
    GuestVms,
    /// Custom test or extension device node identifier.
    Custom(u16),
}

impl DeviceNodeId {
    #[inline]
    const fn dense_slot(self) -> Option<usize> {
        match self {
            Self::Iommu => Some(0),
            Self::PcieRootPort => Some(1),
            Self::Ps2I8042 => Some(2),
            Self::NvmeStorage => Some(3),
            Self::DiscreteGpu => Some(4),
            Self::GpuService => Some(5),
            Self::DisplayCover => Some(6),
            Self::LockScreenGuard => Some(7),
            Self::AudioHda => Some(8),
            Self::Xhci => Some(9),
            Self::UsbHid => Some(10),
            Self::Network => Some(11),
            Self::GuestVms => Some(12),
            Self::Custom(_) => None,
        }
    }

    /// Writes the snake_case identifier directly into `out` without allocating for built-ins.
    pub fn write_label_into(self, out: &mut String) {
        match self {
            Self::Iommu => out.push_str("iommu"),
            Self::PcieRootPort => out.push_str("pcie_root_port"),
            Self::Ps2I8042 => out.push_str("ps2_i8042"),
            Self::NvmeStorage => out.push_str("nvme_storage"),
            Self::DiscreteGpu => out.push_str("discrete_gpu"),
            Self::GpuService => out.push_str("gpu_service"),
            Self::DisplayCover => out.push_str("display_cover"),
            Self::LockScreenGuard => out.push_str("lock_screen_guard"),
            Self::AudioHda => out.push_str("audio_hda"),
            Self::Xhci => out.push_str("xhci"),
            Self::UsbHid => out.push_str("usb_hid"),
            Self::Network => out.push_str("network"),
            Self::GuestVms => out.push_str("guest_vms"),
            Self::Custom(id) => {
                out.push_str("custom_");
                push_u64(out, id as u64);
            }
        }
    }

    /// Stable snake_case identifier for diagnostics and JSON output.
    pub fn label(self) -> String {
        let mut out = String::with_capacity(20);
        self.write_label_into(&mut out);
        out
    }
}

/// Functional category of a managed S3 device node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceClass {
    /// Core platform controller or IOMMU.
    Platform,
    /// Block storage controller.
    Storage,
    /// Discrete GPU hardware or GPU runtime service.
    Graphics,
    /// Scanout display framebuffer.
    Display,
    /// Audio controller.
    Audio,
    /// Human input device or i8042 controller.
    Input,
    /// USB host controller.
    UsbController,
    /// Network controller.
    Network,
    /// Screen-lock privacy boundary.
    Security,
    /// Guest virtual machines / workloads.
    GuestWorkload,
}

impl DeviceClass {
    /// Lowercase JSON class label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Platform => "platform",
            Self::Storage => "storage",
            Self::Graphics => "graphics",
            Self::Display => "display",
            Self::Audio => "audio",
            Self::Input => "input",
            Self::UsbController => "usb_controller",
            Self::Network => "network",
            Self::Security => "security",
            Self::GuestWorkload => "guest_workload",
        }
    }
}

/// ACPI device D-state model tracked across S3 transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DevicePowerState {
    /// Fully powered active D0 operational state.
    D0Active,
    /// Low-latency retention state D1.
    D1,
    /// Deeper retention state D2.
    D2,
    /// Software-context-retained power state D3hot.
    D3Hot,
    /// Aux/off power state D3cold (requires full hardware re-init on resume).
    D3Cold,
    /// Unrecoverable device state after transition failure.
    Faulted,
}

impl DevicePowerState {
    /// Stable lowercase state label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::D0Active => "D0Active",
            Self::D1 => "D1",
            Self::D2 => "D2",
            Self::D3Hot => "D3Hot",
            Self::D3Cold => "D3Cold",
            Self::Faulted => "Faulted",
        }
    }

    /// Returns `true` when the device is in a sleep state (`D1`, `D2`, `D3Hot`, or `D3Cold`).
    pub const fn is_suspended(self) -> bool {
        matches!(self, Self::D1 | Self::D2 | Self::D3Hot | Self::D3Cold)
    }

    /// Returns `true` only when the device is active in `D0Active`.
    pub const fn is_active(self) -> bool {
        matches!(self, Self::D0Active)
    }
}

/// Node metadata and live power state stored inside [`SuspendDag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DagNode {
    /// Unique identifier for this node.
    pub id: DeviceNodeId,
    /// Device functional class.
    pub class: DeviceClass,
    /// Low-power state requested when suspending to S3.
    pub target_sleep_state: DevicePowerState,
    /// Current tracked ACPI power state.
    pub power_state: DevicePowerState,
    /// Deterministic tie-breaker priority (`0` suspends earliest / resumes last).
    pub suspend_priority: u8,
}

/// Errors returned while constructing or planning over [`SuspendDag`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DagError {
    /// Attempted to register a duplicate [`DeviceNodeId`].
    DuplicateNode(DeviceNodeId),
    /// Referenced a [`DeviceNodeId`] not registered in the DAG.
    UnknownNode(DeviceNodeId),
    /// Attempted to add an edge from a node to itself.
    SelfDependency(DeviceNodeId),
    /// Target sleep state was active or faulted rather than D1/D2/D3Hot/D3Cold.
    InvalidSleepState(DevicePowerState),
    /// Dependency graph contains a cycle covering `remaining` nodes.
    CycleDetected { remaining: Vec<DeviceNodeId> },
}

/// Structured receipt emitted when all devices transition cleanly to sleep states.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuspendReceipt {
    /// Exact suspend sequence executed.
    pub suspend_order: Vec<(DeviceNodeId, DevicePowerState)>,
    /// Planned reverse resume sequence.
    pub resume_order: Vec<DeviceNodeId>,
}

/// Structured fail-closed receipt emitted when any device vetoes S3 entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuspendAborted {
    /// Node that vetoed or failed to suspend (if a cycle prevented execution, `None`).
    pub vetoed_by: Option<DeviceNodeId>,
    /// Reason explaining the veto or abort.
    pub reason: String,
    /// Nodes transitioned before abort, rolled back in exact reverse order to `D0Active`.
    pub rolled_back: Vec<DeviceNodeId>,
    /// Residual suspended devices remaining after rollback (must always equal `0`).
    pub stranded_suspended_count: usize,
}

/// Reusable scratch storage for zero-allocation S3 DAG ordering and execution transitions.
#[derive(Clone, Debug, Default)]
pub struct S3DagScratch {
    builtin_idx: [u16; 13],
    blocking_deps: Vec<usize>,
    out_counts: Vec<usize>,
    out_starts: Vec<usize>,
    out_cursor: Vec<usize>,
    out_targets: Vec<usize>,
    ready: Vec<usize>,
    order_indices: Vec<usize>,
    transitioned_indices: Vec<usize>,
}

impl S3DagScratch {
    /// Creates an empty reusable DAG scheduling scratch buffer.
    pub const fn new() -> Self {
        Self {
            builtin_idx: [u16::MAX; 13],
            blocking_deps: Vec::new(),
            out_counts: Vec::new(),
            out_starts: Vec::new(),
            out_cursor: Vec::new(),
            out_targets: Vec::new(),
            ready: Vec::new(),
            order_indices: Vec::new(),
            transitioned_indices: Vec::new(),
        }
    }
}

/// Acyclic dependency graph orchestrating S3 suspend, reverse resume, and transactional rollback.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SuspendDag {
    nodes: Vec<DagNode>,
    // Each pair `(dependent, provider)` enforces: `dependent` suspends BEFORE `provider`,
    // and `provider` resumes BEFORE `dependent`.
    edges: Vec<(DeviceNodeId, DeviceNodeId)>,
}

impl SuspendDag {
    /// Creates an empty dependency graph.
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
        }
    }

    /// Constructs the canonical CranOS hardware S3 suspend/resume dependency DAG.
    ///
    /// Resume order (exact reverse of suspend):
    /// `IOMMU -> i8042 (CTR_XLATE) -> PCIe root -> NVMe -> GPU/display -> lock-screen cover -> input/USB/audio/NIC -> guest VMs`.
    pub fn cranos_default() -> Self {
        let mut dag = Self {
            nodes: Vec::with_capacity(13),
            edges: Vec::with_capacity(17),
        };
        let specs = [
            // Lower `suspend_priority` suspends earlier (and resumes later).
            (
                DeviceNodeId::GuestVms,
                DeviceClass::GuestWorkload,
                DevicePowerState::D3Cold,
                10,
            ),
            (
                DeviceNodeId::UsbHid,
                DeviceClass::Input,
                DevicePowerState::D3Cold,
                20,
            ),
            (
                DeviceNodeId::AudioHda,
                DeviceClass::Audio,
                DevicePowerState::D3Hot,
                25,
            ),
            (
                DeviceNodeId::Network,
                DeviceClass::Network,
                DevicePowerState::D3Hot,
                30,
            ),
            (
                DeviceNodeId::Xhci,
                DeviceClass::UsbController,
                DevicePowerState::D3Cold,
                35,
            ),
            (
                DeviceNodeId::LockScreenGuard,
                DeviceClass::Security,
                DevicePowerState::D3Hot,
                40,
            ),
            (
                DeviceNodeId::DisplayCover,
                DeviceClass::Display,
                DevicePowerState::D3Cold,
                50,
            ),
            (
                DeviceNodeId::GpuService,
                DeviceClass::Graphics,
                DevicePowerState::D3Hot,
                55,
            ),
            (
                DeviceNodeId::DiscreteGpu,
                DeviceClass::Graphics,
                DevicePowerState::D3Cold,
                60,
            ),
            (
                DeviceNodeId::NvmeStorage,
                DeviceClass::Storage,
                DevicePowerState::D3Cold,
                70,
            ),
            (
                DeviceNodeId::PcieRootPort,
                DeviceClass::Platform,
                DevicePowerState::D3Hot,
                80,
            ),
            (
                DeviceNodeId::Ps2I8042,
                DeviceClass::Input,
                DevicePowerState::D3Hot,
                90,
            ),
            (
                DeviceNodeId::Iommu,
                DeviceClass::Platform,
                DevicePowerState::D3Hot,
                100,
            ),
        ];
        for (id, class, target, prio) in specs {
            let _ = dag.add_node(id, class, target, prio);
        }
        let deps = [
            // Guest workloads depend on GPU runtime, storage, networking, audio, and HID.
            (DeviceNodeId::GuestVms, DeviceNodeId::GpuService),
            (DeviceNodeId::GuestVms, DeviceNodeId::NvmeStorage),
            (DeviceNodeId::GuestVms, DeviceNodeId::Network),
            (DeviceNodeId::GuestVms, DeviceNodeId::AudioHda),
            (DeviceNodeId::GuestVms, DeviceNodeId::UsbHid),
            // Input/HID unmasks only after xHCI and LockScreenGuard cover are active on resume.
            (DeviceNodeId::UsbHid, DeviceNodeId::Xhci),
            (DeviceNodeId::UsbHid, DeviceNodeId::LockScreenGuard),
            // Lock-screen guard depends on framebuffer display & i8042 controller translation restore.
            (DeviceNodeId::LockScreenGuard, DeviceNodeId::DisplayCover),
            (DeviceNodeId::LockScreenGuard, DeviceNodeId::Ps2I8042),
            // Display and mediated GPU service depend on DiscreteGpu hardware.
            (DeviceNodeId::DisplayCover, DeviceNodeId::DiscreteGpu),
            (DeviceNodeId::GpuService, DeviceNodeId::DiscreteGpu),
            // PCIe endpoints depend on PCIe root ports.
            (DeviceNodeId::DiscreteGpu, DeviceNodeId::PcieRootPort),
            (DeviceNodeId::NvmeStorage, DeviceNodeId::PcieRootPort),
            (DeviceNodeId::AudioHda, DeviceNodeId::PcieRootPort),
            (DeviceNodeId::Xhci, DeviceNodeId::PcieRootPort),
            (DeviceNodeId::Network, DeviceNodeId::PcieRootPort),
            // Root ports depend on platform IOMMU.
            (DeviceNodeId::PcieRootPort, DeviceNodeId::Iommu),
        ];
        for (dep, prov) in deps {
            let _ = dag.add_dependency(dep, prov);
        }
        dag
    }

    /// Registers a node in the dependency graph.
    pub fn add_node(
        &mut self,
        id: DeviceNodeId,
        class: DeviceClass,
        target_sleep_state: DevicePowerState,
        suspend_priority: u8,
    ) -> Result<(), DagError> {
        if !target_sleep_state.is_suspended() {
            return Err(DagError::InvalidSleepState(target_sleep_state));
        }
        if self.nodes.iter().any(|n| n.id == id) {
            return Err(DagError::DuplicateNode(id));
        }
        self.nodes.push(DagNode {
            id,
            class,
            target_sleep_state,
            power_state: DevicePowerState::D0Active,
            suspend_priority,
        });
        Ok(())
    }

    /// Adds a directed dependency requiring `dependent` to suspend before `provider` (and resume after it).
    pub fn add_dependency(
        &mut self,
        dependent: DeviceNodeId,
        provider: DeviceNodeId,
    ) -> Result<(), DagError> {
        if dependent == provider {
            return Err(DagError::SelfDependency(dependent));
        }
        if !self.nodes.iter().any(|n| n.id == dependent) {
            return Err(DagError::UnknownNode(dependent));
        }
        if !self.nodes.iter().any(|n| n.id == provider) {
            return Err(DagError::UnknownNode(provider));
        }
        if !self.edges.contains(&(dependent, provider)) {
            self.edges.push((dependent, provider));
        }
        Ok(())
    }

    /// Returns all registered nodes.
    pub fn nodes(&self) -> &[DagNode] {
        &self.nodes
    }

    /// Returns all registered `(dependent, provider)` edges.
    pub fn edges(&self) -> &[(DeviceNodeId, DeviceNodeId)] {
        &self.edges
    }

    /// Looks up live node metadata for `id`.
    pub fn node(&self, id: DeviceNodeId) -> Option<&DagNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Returns count of nodes currently in a suspended power state.
    pub fn suspended_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| n.power_state.is_suspended())
            .count()
    }

    fn node_idx(&self, id: DeviceNodeId) -> Option<usize> {
        self.nodes.iter().position(|n| n.id == id)
    }

    #[inline]
    fn fast_node_idx(&self, builtin_idx: &[u16; 13], id: DeviceNodeId) -> Option<usize> {
        if let Some(slot) = id.dense_slot() {
            let idx = builtin_idx[slot];
            if idx != u16::MAX {
                Some(idx as usize)
            } else {
                None
            }
        } else {
            self.node_idx(id)
        }
    }

    fn compute_order_indices(&self, scratch: &mut S3DagScratch) -> Result<(), DagError> {
        let n = self.nodes.len();
        scratch.builtin_idx = [u16::MAX; 13];
        for (idx, node) in self.nodes.iter().enumerate() {
            if let Some(slot) = node.id.dense_slot() {
                scratch.builtin_idx[slot] = idx as u16;
            }
        }

        scratch.blocking_deps.clear();
        scratch.blocking_deps.resize(n, 0);
        scratch.out_counts.clear();
        scratch.out_counts.resize(n, 0);

        for &(dep, prov) in &self.edges {
            if let (Some(d_idx), Some(p_idx)) = (
                self.fast_node_idx(&scratch.builtin_idx, dep),
                self.fast_node_idx(&scratch.builtin_idx, prov),
            ) {
                scratch.blocking_deps[p_idx] += 1;
                scratch.out_counts[d_idx] += 1;
            }
        }

        scratch.out_starts.clear();
        let mut total_edges = 0usize;
        for &c in &scratch.out_counts {
            scratch.out_starts.push(total_edges);
            total_edges += c;
        }
        scratch.out_cursor.clear();
        scratch.out_cursor.extend_from_slice(&scratch.out_starts);
        scratch.out_targets.clear();
        scratch.out_targets.resize(total_edges, 0);

        for &(dep, prov) in &self.edges {
            if let (Some(d_idx), Some(p_idx)) = (
                self.fast_node_idx(&scratch.builtin_idx, dep),
                self.fast_node_idx(&scratch.builtin_idx, prov),
            ) {
                let pos = scratch.out_cursor[d_idx];
                scratch.out_cursor[d_idx] = pos + 1;
                scratch.out_targets[pos] = p_idx;
            }
        }

        scratch.ready.clear();
        for (i, &deg) in scratch.blocking_deps.iter().enumerate() {
            if deg == 0 {
                scratch.ready.push(i);
            }
        }

        scratch.order_indices.clear();
        while !scratch.ready.is_empty() {
            let mut best_pos = 0usize;
            let mut best_key = (
                self.nodes[scratch.ready[0]].suspend_priority,
                self.nodes[scratch.ready[0]].id,
            );
            for (pos, &idx) in scratch.ready.iter().enumerate().skip(1) {
                let key = (self.nodes[idx].suspend_priority, self.nodes[idx].id);
                if key < best_key {
                    best_key = key;
                    best_pos = pos;
                }
            }
            let u_idx = scratch.ready.swap_remove(best_pos);
            scratch.order_indices.push(u_idx);

            let st = scratch.out_starts[u_idx];
            let en = st + scratch.out_counts[u_idx];
            for &p_idx in &scratch.out_targets[st..en] {
                scratch.blocking_deps[p_idx] = scratch.blocking_deps[p_idx].saturating_sub(1);
                if scratch.blocking_deps[p_idx] == 0 {
                    scratch.ready.push(p_idx);
                }
            }
        }

        if scratch.order_indices.len() != n {
            let mut remaining = Vec::with_capacity(n.saturating_sub(scratch.order_indices.len()));
            for (i, &deg) in scratch.blocking_deps[..n].iter().enumerate() {
                if deg > 0 {
                    remaining.push(self.nodes[i].id);
                }
            }
            return Err(DagError::CycleDetected { remaining });
        }
        Ok(())
    }

    /// Computes topological suspend order directly into `out` reusing `scratch` (zero steady-state allocations).
    pub fn suspend_order_into(
        &self,
        out: &mut Vec<DeviceNodeId>,
        scratch: &mut S3DagScratch,
    ) -> Result<(), DagError> {
        self.compute_order_indices(scratch)?;
        out.clear();
        for &idx in &scratch.order_indices {
            out.push(self.nodes[idx].id);
        }
        Ok(())
    }

    /// Computes reverse resume order directly into `out` reusing `scratch` (zero steady-state allocations).
    pub fn resume_order_into(
        &self,
        out: &mut Vec<DeviceNodeId>,
        scratch: &mut S3DagScratch,
    ) -> Result<(), DagError> {
        self.compute_order_indices(scratch)?;
        out.clear();
        for &idx in scratch.order_indices.iter().rev() {
            out.push(self.nodes[idx].id);
        }
        Ok(())
    }

    /// Computes deterministic topological suspend order (dependents before providers), failing on cycles.
    pub fn suspend_order(&self) -> Result<Vec<DeviceNodeId>, DagError> {
        let mut scratch = S3DagScratch::new();
        let mut out = Vec::with_capacity(self.nodes.len());
        self.suspend_order_into(&mut out, &mut scratch)?;
        Ok(out)
    }

    /// Computes exact reverse resume order (`suspend_order` reversed), failing on cycles.
    pub fn resume_order(&self) -> Result<Vec<DeviceNodeId>, DagError> {
        let mut order = self.suspend_order()?;
        order.reverse();
        Ok(order)
    }

    /// Executes transactional suspend into `scratch` with zero heap allocations on clean transitions.
    pub fn execute_suspend_with_rollback_into<F, R>(
        &mut self,
        mut on_suspend: F,
        mut on_rollback: R,
        scratch: &mut S3DagScratch,
    ) -> Result<(), SuspendAborted>
    where
        F: FnMut(DeviceNodeId, DevicePowerState) -> Result<(), String>,
        R: FnMut(DeviceNodeId),
    {
        if let Err(err) = self.compute_order_indices(scratch) {
            return Err(SuspendAborted {
                vetoed_by: None,
                reason: fmt_dag_err("invalid suspend dependency DAG: ", &err),
                rolled_back: Vec::new(),
                stranded_suspended_count: self.suspended_count(),
            });
        }
        scratch.transitioned_indices.clear();
        for i in 0..scratch.order_indices.len() {
            let idx = scratch.order_indices[i];
            let id = self.nodes[idx].id;
            let target = self.nodes[idx].target_sleep_state;
            if let Err(reason) = on_suspend(id, target) {
                let mut rolled_back = Vec::with_capacity(scratch.transitioned_indices.len());
                for &prev_idx in scratch.transitioned_indices.iter().rev() {
                    let prev_id = self.nodes[prev_idx].id;
                    self.nodes[prev_idx].power_state = DevicePowerState::D0Active;
                    on_rollback(prev_id);
                    rolled_back.push(prev_id);
                }
                return Err(SuspendAborted {
                    vetoed_by: Some(id),
                    reason,
                    rolled_back,
                    stranded_suspended_count: self.suspended_count(),
                });
            }
            self.nodes[idx].power_state = target;
            scratch.transitioned_indices.push(idx);
        }
        Ok(())
    }

    /// Executes deterministic resume back to `D0Active` using `scratch` with zero heap allocations.
    pub fn execute_resume_into<F>(
        &mut self,
        mut on_resume: F,
        scratch: &mut S3DagScratch,
    ) -> Result<(), String>
    where
        F: FnMut(DeviceNodeId) -> Result<(), String>,
    {
        self.compute_order_indices(scratch)
            .map_err(|err| fmt_dag_err("invalid resume dependency DAG: ", &err))?;
        for &idx in scratch.order_indices.iter().rev() {
            let id = self.nodes[idx].id;
            on_resume(id)?;
            self.nodes[idx].power_state = DevicePowerState::D0Active;
        }
        Ok(())
    }

    /// Executes transactional suspend across the DAG, rolling back D3 transitions in exact reverse
    /// order to `D0Active` on any veto or transition failure so zero devices remain stranded.
    pub fn execute_suspend<F>(&mut self, on_suspend: F) -> Result<SuspendReceipt, SuspendAborted>
    where
        F: FnMut(DeviceNodeId, DevicePowerState) -> Result<(), String>,
    {
        self.execute_suspend_with_rollback(on_suspend, |_| {})
    }

    /// Transactional suspend accepting both suspend and rollback callbacks.
    pub fn execute_suspend_with_rollback<F, R>(
        &mut self,
        on_suspend: F,
        on_rollback: R,
    ) -> Result<SuspendReceipt, SuspendAborted>
    where
        F: FnMut(DeviceNodeId, DevicePowerState) -> Result<(), String>,
        R: FnMut(DeviceNodeId),
    {
        let mut scratch = S3DagScratch::new();
        self.execute_suspend_with_rollback_into(on_suspend, on_rollback, &mut scratch)?;
        let n = scratch.order_indices.len();
        let mut suspend_order = Vec::with_capacity(n);
        let mut resume_order = Vec::with_capacity(n);
        for &idx in &scratch.order_indices {
            let node = &self.nodes[idx];
            suspend_order.push((node.id, node.target_sleep_state));
        }
        for &idx in scratch.order_indices.iter().rev() {
            resume_order.push(self.nodes[idx].id);
        }
        Ok(SuspendReceipt {
            suspend_order,
            resume_order,
        })
    }

    /// Executes deterministic resume back to `D0Active` in exact reverse suspend order.
    pub fn execute_resume<F>(&mut self, on_resume: F) -> Result<Vec<DeviceNodeId>, String>
    where
        F: FnMut(DeviceNodeId) -> Result<(), String>,
    {
        let mut scratch = S3DagScratch::new();
        self.execute_resume_into(on_resume, &mut scratch)?;
        let mut order = Vec::with_capacity(scratch.order_indices.len());
        for &idx in scratch.order_indices.iter().rev() {
            order.push(self.nodes[idx].id);
        }
        Ok(order)
    }
}

/// Hardware or ACPI GPE sources capable of waking a sleeping system from S3.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WakeSource {
    /// Physical or ACPI fixed power button press (`PM1_STS` bit 8).
    PowerButton = 0,
    /// Laptop lid switch open event.
    LidOpen = 1,
    /// PS/2 i8042 keyboard key press.
    Ps2Keyboard = 2,
    /// USB HID keyboard wake via xHCI.
    UsbKeyboard = 3,
    /// USB HID mouse movement/click wake (disabled by default to avoid spurious desk wakes).
    UsbMouse = 4,
    /// Ethernet Magic Packet / Wake-on-LAN (disabled by default).
    WakeOnLan = 5,
    /// Programmable RTC wake alarm (disabled by default).
    RtcAlarm = 6,
    /// Generic PCIe Power Management Event `#PME` (disabled by default).
    PciePme = 7,
}

impl WakeSource {
    /// All supported wake sources in canonical bit order.
    pub const ALL: [WakeSource; 8] = [
        Self::PowerButton,
        Self::LidOpen,
        Self::Ps2Keyboard,
        Self::UsbKeyboard,
        Self::UsbMouse,
        Self::WakeOnLan,
        Self::RtcAlarm,
        Self::PciePme,
    ];

    /// Stable snake_case identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PowerButton => "power_button",
            Self::LidOpen => "lid_open",
            Self::Ps2Keyboard => "ps2_keyboard",
            Self::UsbKeyboard => "usb_keyboard",
            Self::UsbMouse => "usb_mouse",
            Self::WakeOnLan => "wake_on_lan",
            Self::RtcAlarm => "rtc_alarm",
            Self::PciePme => "pcie_pme",
        }
    }

    /// Parses a wake source name case-insensitively (`PowerButton` / `power_button`, etc.).
    pub fn parse(raw: &str) -> Result<Self, &'static str> {
        let t = raw.trim();
        match t {
            s if s.eq_ignore_ascii_case("power_button")
                || s.eq_ignore_ascii_case("PowerButton") =>
            {
                Ok(Self::PowerButton)
            }
            s if s.eq_ignore_ascii_case("lid_open") || s.eq_ignore_ascii_case("LidOpen") => {
                Ok(Self::LidOpen)
            }
            s if s.eq_ignore_ascii_case("ps2_keyboard")
                || s.eq_ignore_ascii_case("Ps2Keyboard") =>
            {
                Ok(Self::Ps2Keyboard)
            }
            s if s.eq_ignore_ascii_case("usb_keyboard")
                || s.eq_ignore_ascii_case("UsbKeyboard") =>
            {
                Ok(Self::UsbKeyboard)
            }
            s if s.eq_ignore_ascii_case("usb_mouse") || s.eq_ignore_ascii_case("UsbMouse") => {
                Ok(Self::UsbMouse)
            }
            s if s.eq_ignore_ascii_case("wake_on_lan")
                || s.eq_ignore_ascii_case("WakeOnLan")
                || s.eq_ignore_ascii_case("wol") =>
            {
                Ok(Self::WakeOnLan)
            }
            s if s.eq_ignore_ascii_case("rtc_alarm") || s.eq_ignore_ascii_case("RtcAlarm") => {
                Ok(Self::RtcAlarm)
            }
            s if s.eq_ignore_ascii_case("pcie_pme") || s.eq_ignore_ascii_case("PciePme") => {
                Ok(Self::PciePme)
            }
            _ => Err("unknown wake source"),
        }
    }

    const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    const fn from_u8(raw: u8) -> Result<Self, &'static str> {
        match raw {
            0 => Ok(Self::PowerButton),
            1 => Ok(Self::LidOpen),
            2 => Ok(Self::Ps2Keyboard),
            3 => Ok(Self::UsbKeyboard),
            4 => Ok(Self::UsbMouse),
            5 => Ok(Self::WakeOnLan),
            6 => Ok(Self::RtcAlarm),
            7 => Ok(Self::PciePme),
            _ => Err("invalid wake source code"),
        }
    }
}

/// Persisted wake-source allowlist policy (`CRNS3P01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WakePolicy {
    enabled_mask: u16,
}

impl Default for WakePolicy {
    fn default() -> Self {
        Self::safe_default()
    }
}

/// Outcome of classifying a hardware wake event against [`WakePolicy`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WakeClassification {
    /// Wake originated from an explicitly allowed source.
    Authorized { source: WakeSource },
    /// Wake fired from a disabled source or with no valid wake status (spurious wake).
    Spurious {
        source: Option<WakeSource>,
        reason: String,
    },
}

impl WakeClassification {
    /// Returns `true` when the wake was spurious rather than authorized.
    pub const fn is_spurious(&self) -> bool {
        matches!(self, Self::Spurious { .. })
    }
}

impl WakePolicy {
    /// Safe default policy: `PowerButton`, `LidOpen`, `Ps2Keyboard`, and `UsbKeyboard` enabled;
    /// noisy sources (`UsbMouse`, `WakeOnLan`, `RtcAlarm`, `PciePme`) disabled.
    pub const fn safe_default() -> Self {
        let mask = WakeSource::PowerButton.bit()
            | WakeSource::LidOpen.bit()
            | WakeSource::Ps2Keyboard.bit()
            | WakeSource::UsbKeyboard.bit();
        Self { enabled_mask: mask }
    }

    /// Empty policy rejecting every wake source until explicitly opted in.
    pub const fn none_enabled() -> Self {
        Self { enabled_mask: 0 }
    }

    /// Returns `true` when `source` is enabled in the allowlist.
    pub const fn is_enabled(self, source: WakeSource) -> bool {
        (self.enabled_mask & source.bit()) != 0
    }

    /// Enables or disables `source` in the allowlist.
    pub fn set_enabled(&mut self, source: WakeSource, enabled: bool) {
        if enabled {
            self.enabled_mask |= source.bit();
        } else {
            self.enabled_mask &= !source.bit();
        }
    }

    /// Number of currently enabled wake sources (`0..=8`).
    pub const fn enabled_count(self) -> usize {
        self.enabled_mask.count_ones() as usize
    }

    /// Writes all currently enabled wake sources in canonical order into `out` (`out.clear()`
    /// first) with zero heap allocations once `out` has capacity.
    pub fn enabled_sources_into(self, out: &mut Vec<WakeSource>) {
        out.clear();
        for &s in &WakeSource::ALL {
            if self.is_enabled(s) {
                out.push(s);
            }
        }
    }

    /// Lists all currently enabled wake sources in canonical order.
    pub fn enabled_sources(self) -> Vec<WakeSource> {
        let mut out = Vec::with_capacity(self.enabled_count());
        self.enabled_sources_into(&mut out);
        out
    }

    /// Static diagnostic reason for a disabled wake source or missing wake status bit.
    pub const fn spurious_wake_reason(source: Option<WakeSource>) -> &'static str {
        match source {
            None => "spurious wake: no wake status bit asserted",
            Some(WakeSource::PowerButton) => {
                "spurious wake: power_button is disabled by WakePolicy"
            }
            Some(WakeSource::LidOpen) => "spurious wake: lid_open is disabled by WakePolicy",
            Some(WakeSource::Ps2Keyboard) => {
                "spurious wake: ps2_keyboard is disabled by WakePolicy"
            }
            Some(WakeSource::UsbKeyboard) => {
                "spurious wake: usb_keyboard is disabled by WakePolicy"
            }
            Some(WakeSource::UsbMouse) => "spurious wake: usb_mouse is disabled by WakePolicy",
            Some(WakeSource::WakeOnLan) => "spurious wake: wake_on_lan is disabled by WakePolicy",
            Some(WakeSource::RtcAlarm) => "spurious wake: rtc_alarm is disabled by WakePolicy",
            Some(WakeSource::PciePme) => "spurious wake: pcie_pme is disabled by WakePolicy",
        }
    }

    /// Classifies an observed wake event with strictly zero heap allocations.
    pub const fn classify_wake_event_str(
        self,
        source: Option<WakeSource>,
    ) -> Result<WakeSource, &'static str> {
        match source {
            Some(src) if self.is_enabled(src) => Ok(src),
            _ => Err(Self::spurious_wake_reason(source)),
        }
    }

    /// Classifies an observed wake event (`None` when hardware reported no wake status bits).
    pub fn classify_wake_event(self, source: Option<WakeSource>) -> WakeClassification {
        match self.classify_wake_event_str(source) {
            Ok(src) => WakeClassification::Authorized { source: src },
            Err(reason) => WakeClassification::Spurious {
                source,
                reason: String::from(reason),
            },
        }
    }

    /// Serializes the wake policy into a 16-byte CRC32-verified `CRNS3P01` record.
    pub fn encode(self) -> [u8; WAKE_POLICY_BYTES] {
        let mut out = [0u8; WAKE_POLICY_BYTES];
        out[..8].copy_from_slice(&WAKE_POLICY_MAGIC);
        out[8] = WAKE_POLICY_VERSION;
        out[9] = 0;
        out[10..12].copy_from_slice(&self.enabled_mask.to_le_bytes());
        let crc = crc32_ieee(&out[..12]);
        out[12..16].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes a `CRNS3P01` payload fail-closed, rejecting corrupt headers, reserved bits, or CRC mismatches.
    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() != WAKE_POLICY_BYTES {
            return Err("invalid wake policy byte length");
        }
        if bytes[..8] != WAKE_POLICY_MAGIC {
            return Err("invalid wake policy magic");
        }
        if bytes[8] != WAKE_POLICY_VERSION {
            return Err("unsupported wake policy version");
        }
        if bytes[9] != 0 {
            return Err("non-zero reserved wake policy byte");
        }
        let want_crc = le_u32(&bytes[12..16]);
        if crc32_ieee(&bytes[..12]) != want_crc {
            return Err("wake policy CRC32 mismatch");
        }
        let mask = u16::from_le_bytes([bytes[10], bytes[11]]);
        if (mask & !0x00FF) != 0 {
            return Err("corrupt wake policy source bitmask");
        }
        Ok(Self { enabled_mask: mask })
    }

    /// Restores persisted wake policy or falls back cleanly to [`Self::safe_default`].
    pub fn decode_or_default(bytes: &[u8]) -> (Self, Option<&'static str>) {
        match Self::decode(bytes) {
            Ok(policy) => (policy, None),
            Err(err) => (Self::safe_default(), Some(err)),
        }
    }

    /// Appends wake allowlist policy JSON into `out` without extra allocations.
    pub fn write_json_into(self, out: &mut String) {
        out.push_str("{\"magic\":\"CRNS3P01\",\"enabled_mask\":");
        push_u64(out, self.enabled_mask as u64);
        out.push_str(",\"sources\":{");
        for (idx, src) in WakeSource::ALL.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(src.as_str());
            out.push_str("\":");
            push_bool(out, self.is_enabled(*src));
        }
        out.push_str("}}");
    }

    /// Renders wake allowlist policy state to JSON.
    pub fn to_json(self) -> String {
        let mut out = String::with_capacity(256);
        self.write_json_into(&mut out);
        out
    }
}

/// Ordered stages of ACPI S3 hardware resume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum S3ResumeStage {
    /// Firmware DRAM self-refresh exit through entry to `FACS.firmware_waking_vector`.
    FirmwareWake = 0,
    /// BSP architectural state (CR3/GDT/IDT/PAT/MTRR/APIC), IOMMU, and AP core wake.
    PlatformIommu = 1,
    /// PS/2 i8042 controller & `CTR_XLATE` configuration restore.
    I8042Restore = 2,
    /// NVMe queue teardown/re-initialization back to usable disk state.
    NvmeReady = 3,
    /// GPU/GOP/DRM scanout restore and lock-screen cover repaint.
    DisplayCover = 4,
    /// USB/xHCI, input unmask, and network controller wake.
    InputReady = 5,
}

impl S3ResumeStage {
    /// All 6 S3 resume stages in strict chronological execution order.
    pub const ALL: [S3ResumeStage; 6] = [
        Self::FirmwareWake,
        Self::PlatformIommu,
        Self::I8042Restore,
        Self::NvmeReady,
        Self::DisplayCover,
        Self::InputReady,
    ];

    /// Stable snake_case identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FirmwareWake => "firmware_wake_us",
            Self::PlatformIommu => "platform_iommu_us",
            Self::I8042Restore => "i8042_restore_us",
            Self::NvmeReady => "nvme_ready_us",
            Self::DisplayCover => "display_cover_us",
            Self::InputReady => "input_ready_us",
        }
    }

    /// Zero-based index inside `[S3ResumeStage; 6]`.
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Environment target governing `< 1 s` bare-metal and calibrated CI S3 resume budgets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum S3TargetProfile {
    /// Bare-metal target enforcing `< 1,000 ms` total interactive resume.
    #[default]
    BareMetalTarget = 0,
    /// Calibrated QEMU/KVM CI target accounting for OVMF and software display repaint.
    QemuKvmTarget = 1,
}

impl S3TargetProfile {
    /// Canonical lowercase name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BareMetalTarget => "bare_metal_target",
            Self::QemuKvmTarget => "qemu_kvm_target",
        }
    }

    /// Parses target profile case-insensitively (`bare_metal`, `qemu_kvm`, `BareMetalTarget`, `QemuKvmTarget`).
    pub fn parse(raw: &str) -> Result<Self, &'static str> {
        let t = raw.trim();
        if t.eq_ignore_ascii_case("bare_metal_target")
            || t.eq_ignore_ascii_case("bare_metal")
            || t.eq_ignore_ascii_case("BareMetalTarget")
        {
            Ok(Self::BareMetalTarget)
        } else if t.eq_ignore_ascii_case("qemu_kvm_target")
            || t.eq_ignore_ascii_case("qemu_kvm")
            || t.eq_ignore_ascii_case("qemu")
            || t.eq_ignore_ascii_case("QemuKvmTarget")
        {
            Ok(Self::QemuKvmTarget)
        } else {
            Err("unknown S3 target profile (expected bare_metal_target or qemu_kvm_target)")
        }
    }

    /// Returns per-stage and total microsecond budget ceilings for this profile.
    pub const fn budget(self) -> S3ResumeBudget {
        match self {
            Self::BareMetalTarget => S3ResumeBudget {
                firmware_wake_us: 250_000,
                platform_iommu_us: 80_000,
                i8042_restore_us: 20_000,
                nvme_ready_us: 200_000,
                display_cover_us: 300_000,
                input_ready_us: 150_000,
                total_resume_us: S3_BAREMETAL_TARGET_US,
            },
            Self::QemuKvmTarget => S3ResumeBudget {
                firmware_wake_us: 700_000,
                platform_iommu_us: 250_000,
                i8042_restore_us: 50_000,
                nvme_ready_us: 500_000,
                display_cover_us: 700_000,
                input_ready_us: 300_000,
                total_resume_us: S3_QEMU_TARGET_US,
            },
        }
    }

    const fn from_u8(raw: u8) -> Result<Self, &'static str> {
        match raw {
            0 => Ok(Self::BareMetalTarget),
            1 => Ok(Self::QemuKvmTarget),
            _ => Err("invalid S3 target profile tag"),
        }
    }
}

/// Per-stage and end-to-end S3 resume microsecond latency budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S3ResumeBudget {
    /// Budget for [`S3ResumeStage::FirmwareWake`].
    pub firmware_wake_us: u64,
    /// Budget for [`S3ResumeStage::PlatformIommu`].
    pub platform_iommu_us: u64,
    /// Budget for [`S3ResumeStage::I8042Restore`].
    pub i8042_restore_us: u64,
    /// Budget for [`S3ResumeStage::NvmeReady`].
    pub nvme_ready_us: u64,
    /// Budget for [`S3ResumeStage::DisplayCover`].
    pub display_cover_us: u64,
    /// Budget for [`S3ResumeStage::InputReady`].
    pub input_ready_us: u64,
    /// End-to-end interactive resume latency ceiling.
    pub total_resume_us: u64,
}

impl S3ResumeBudget {
    /// Returns the budget ceiling (`us`) for `stage`.
    pub const fn for_stage(self, stage: S3ResumeStage) -> u64 {
        match stage {
            S3ResumeStage::FirmwareWake => self.firmware_wake_us,
            S3ResumeStage::PlatformIommu => self.platform_iommu_us,
            S3ResumeStage::I8042Restore => self.i8042_restore_us,
            S3ResumeStage::NvmeReady => self.nvme_ready_us,
            S3ResumeStage::DisplayCover => self.display_cover_us,
            S3ResumeStage::InputReady => self.input_ready_us,
        }
    }
}

/// Lock-screen privacy and input-translation security invariants across S3 suspend/resume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S3WakeSecurity {
    /// Desktop lock screen was active prior to entering S3 sleep.
    pub locked_before_sleep: bool,
    /// Live shadow framebuffer was zeroed/blanked before entering S3 sleep.
    pub shadow_blanked_before_sleep: bool,
    /// Lock-screen cover frame was repainted before user input devices were unmasked.
    pub cover_painted_before_input_unmask: bool,
    /// PS/2 i8042 controller `CTR_XLATE` scancode translation bit was restored on wake.
    pub i8042_xlate_restored: bool,
}

impl S3WakeSecurity {
    /// Returns `true` when all wake-lock security invariants hold, without allocating.
    pub const fn is_all_ok(self) -> bool {
        !self.locked_before_sleep
            || (self.shadow_blanked_before_sleep
                && self.cover_painted_before_input_unmask
                && self.i8042_xlate_restored)
    }

    fn collect_issues_into(self, issues: &mut Vec<String>) -> bool {
        if !self.locked_before_sleep {
            return true;
        }
        let mut ok = true;
        if !self.shadow_blanked_before_sleep {
            ok = false;
            issues.push(String::from(
                "wake-lock violation: locked S3 entered without blanking shadow framebuffer",
            ));
        }
        if !self.cover_painted_before_input_unmask {
            ok = false;
            issues.push(String::from(
                "wake-lock violation: input unmasked on locked S3 resume before lock cover painted",
            ));
        }
        if !self.i8042_xlate_restored {
            ok = false;
            issues.push(String::from(
                "wake-lock violation: i8042 CTR_XLATE scancode translation missing after locked resume",
            ));
        }
        ok
    }

    /// Evaluates wake-lock security invariants fail-closed, returning violation explanations if any.
    pub fn check(self) -> Result<(), Vec<String>> {
        if self.is_all_ok() {
            return Ok(());
        }
        let mut issues = Vec::new();
        let _ = self.collect_issues_into(&mut issues);
        Err(issues)
    }
}

/// Measured per-stage resume timings and wake-lock security telemetry for one S3 cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S3ResumeTrace {
    /// Wake event source observed by firmware/hardware (`None` indicates no asserted status bit).
    pub wake_source: Option<WakeSource>,
    /// Microseconds spent in [`S3ResumeStage::FirmwareWake`].
    pub firmware_wake_us: u64,
    /// Microseconds spent in [`S3ResumeStage::PlatformIommu`].
    pub platform_iommu_us: u64,
    /// Microseconds spent in [`S3ResumeStage::I8042Restore`].
    pub i8042_restore_us: u64,
    /// Microseconds spent in [`S3ResumeStage::NvmeReady`].
    pub nvme_ready_us: u64,
    /// Microseconds spent in [`S3ResumeStage::DisplayCover`].
    pub display_cover_us: u64,
    /// Microseconds spent in [`S3ResumeStage::InputReady`].
    pub input_ready_us: u64,
    /// Lock-screen privacy and input translation assertions observed during this cycle.
    pub security: S3WakeSecurity,
}

impl S3ResumeTrace {
    /// Returns the `[u64; 6]` stage durations indexed by [`S3ResumeStage::index`].
    pub const fn stage_array(self) -> [u64; 6] {
        [
            self.firmware_wake_us,
            self.platform_iommu_us,
            self.i8042_restore_us,
            self.nvme_ready_us,
            self.display_cover_us,
            self.input_ready_us,
        ]
    }

    /// Returns measured duration (`us`) for `stage`.
    pub const fn stage_us(self, stage: S3ResumeStage) -> u64 {
        match stage {
            S3ResumeStage::FirmwareWake => self.firmware_wake_us,
            S3ResumeStage::PlatformIommu => self.platform_iommu_us,
            S3ResumeStage::I8042Restore => self.i8042_restore_us,
            S3ResumeStage::NvmeReady => self.nvme_ready_us,
            S3ResumeStage::DisplayCover => self.display_cover_us,
            S3ResumeStage::InputReady => self.input_ready_us,
        }
    }

    /// Saturating total S3 resume duration across all 6 stages (`us`).
    pub const fn total_us(self) -> u64 {
        self.firmware_wake_us
            .saturating_add(self.platform_iommu_us)
            .saturating_add(self.i8042_restore_us)
            .saturating_add(self.nvme_ready_us)
            .saturating_add(self.display_cover_us)
            .saturating_add(self.input_ready_us)
    }
}

/// Budget check outcome for a single [`S3ResumeStage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S3StageVerdict {
    /// Stage evaluated.
    pub stage: S3ResumeStage,
    /// Measured duration (`us`).
    pub actual_us: u64,
    /// Profile ceiling (`us`).
    pub budget_us: u64,
    /// Signed margin (`budget_us - actual_us`).
    pub headroom_us: i64,
    /// Overrun above budget (`0` when passing).
    pub overrun_us: u64,
    /// `true` when `actual_us <= budget_us`.
    pub passed: bool,
}

/// Complete latency and security evaluation verdict for one [`S3ResumeTrace`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S3ResumeVerdict {
    /// Profile used to evaluate this cycle.
    pub target: S3TargetProfile,
    /// `true` only when security invariants, every stage budget, and total budget pass.
    pub passed: bool,
    /// Result of evaluating [`S3WakeSecurity`].
    pub security_ok: bool,
    /// Total cycle duration (`us`).
    pub total_us: u64,
    /// End-to-end budget ceiling (`us`).
    pub total_budget_us: u64,
    /// Whether `total_us <= total_budget_us` (strictly `< 1000 ms` on bare metal target).
    pub total_within_budget: bool,
    /// Per-stage verdicts in [`S3ResumeStage::ALL`] order.
    pub stages: [S3StageVerdict; 6],
    /// List of stages exceeding budget.
    pub failed_stages: Vec<S3ResumeStage>,
    /// Wake-source classification against the active [`WakePolicy`], if evaluated.
    pub wake_classification: Option<WakeClassification>,
    /// Human-readable violation reasons.
    pub violations: Vec<String>,
}

/// Evaluates an S3 resume cycle against `target` and optional `wake_policy`.
/// Stack-allocated zero-allocation S3 resume evaluation summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S3ResumeSummary {
    pub target: S3TargetProfile,
    pub passed: bool,
    pub security_ok: bool,
    pub total_us: u64,
    pub total_budget_us: u64,
    pub total_within_budget: bool,
    pub stages: [S3StageVerdict; 6],
    pub failed_mask: u8,
    pub wake_authorized: Option<bool>,
}

/// Evaluates an S3 resume cycle against `target` and optional `wake_policy` with zero heap
/// allocations even when wake-lock invariants or stage budgets fail.
pub fn evaluate_s3_resume_summary(
    trace: &S3ResumeTrace,
    target: S3TargetProfile,
    wake_policy: Option<WakePolicy>,
) -> S3ResumeSummary {
    let mut stages = [S3StageVerdict {
        stage: S3ResumeStage::FirmwareWake,
        actual_us: 0,
        budget_us: 0,
        headroom_us: 0,
        overrun_us: 0,
        passed: false,
    }; 6];
    let (security_ok, total_us, total_budget_us, total_within_budget, failed_mask, passed) =
        evaluate_s3_resume_core(trace, target, &mut stages, None, None);
    S3ResumeSummary {
        target,
        passed,
        security_ok,
        total_us,
        total_budget_us,
        total_within_budget,
        stages,
        failed_mask,
        wake_authorized: wake_policy.map(|p| p.classify_wake_event_str(trace.wake_source).is_ok()),
    }
}

/// Evaluates an S3 resume cycle directly into caller-owned `out`, reusing all vector and
/// violation `String` capacities with zero steady-state heap allocations even on failures.
pub fn evaluate_s3_resume_into(
    trace: &S3ResumeTrace,
    target: S3TargetProfile,
    wake_policy: Option<WakePolicy>,
    out: &mut S3ResumeVerdict,
) {
    out.target = target;
    out.failed_stages.clear();
    let mut viol_pool = ViolationPool::new(&mut out.violations);
    let (security_ok, total_us, total_budget_us, total_within_budget, _, passed) =
        evaluate_s3_resume_core(
            trace,
            target,
            &mut out.stages,
            Some(&mut out.failed_stages),
            Some(&mut viol_pool),
        );
    viol_pool.finish();
    out.security_ok = security_ok;
    out.total_us = total_us;
    out.total_budget_us = total_budget_us;
    out.total_within_budget = total_within_budget;
    match wake_policy {
        None => out.wake_classification = None,
        Some(p) => match p.classify_wake_event_str(trace.wake_source) {
            Ok(source) => {
                out.wake_classification = Some(WakeClassification::Authorized { source });
            }
            Err(reason_str) => match &mut out.wake_classification {
                Some(WakeClassification::Spurious { source, reason }) => {
                    *source = trace.wake_source;
                    reason.clear();
                    reason.push_str(reason_str);
                }
                slot => {
                    *slot = Some(WakeClassification::Spurious {
                        source: trace.wake_source,
                        reason: String::from(reason_str),
                    });
                }
            },
        },
    }
    out.passed = passed;
}

/// Evaluates an S3 resume cycle against `target` and optional `wake_policy`.
pub fn evaluate_s3_resume(
    trace: &S3ResumeTrace,
    target: S3TargetProfile,
    wake_policy: Option<WakePolicy>,
) -> S3ResumeVerdict {
    let mut verdict = S3ResumeVerdict {
        target,
        passed: false,
        security_ok: false,
        total_us: 0,
        total_budget_us: 0,
        total_within_budget: false,
        stages: [S3StageVerdict {
            stage: S3ResumeStage::FirmwareWake,
            actual_us: 0,
            budget_us: 0,
            headroom_us: 0,
            overrun_us: 0,
            passed: false,
        }; 6],
        failed_stages: Vec::new(),
        wake_classification: None,
        violations: Vec::new(),
    };
    evaluate_s3_resume_into(trace, target, wake_policy, &mut verdict);
    verdict
}

struct ViolationPool<'a> {
    vec: &'a mut Vec<String>,
    used: usize,
}

impl<'a> ViolationPool<'a> {
    fn new(vec: &'a mut Vec<String>) -> Self {
        Self { vec, used: 0 }
    }

    #[inline]
    fn slot(&mut self, cap_hint: usize) -> &mut String {
        let idx = self.used;
        self.used += 1;
        if idx < self.vec.len() {
            let s = &mut self.vec[idx];
            s.clear();
            s
        } else {
            self.vec.push(String::with_capacity(cap_hint));
            &mut self.vec[idx]
        }
    }

    #[inline]
    fn push_static(&mut self, msg: &str) {
        let s = self.slot(msg.len());
        s.push_str(msg);
    }

    fn finish(self) {
        self.vec.truncate(self.used);
    }
}

fn collect_security_issues_pool(sec: S3WakeSecurity, pool: &mut ViolationPool<'_>) -> bool {
    if !sec.locked_before_sleep {
        return true;
    }
    let mut ok = true;
    if !sec.shadow_blanked_before_sleep {
        ok = false;
        pool.push_static(
            "wake-lock violation: locked S3 entered without blanking shadow framebuffer",
        );
    }
    if !sec.cover_painted_before_input_unmask {
        ok = false;
        pool.push_static(
            "wake-lock violation: input unmasked on locked S3 resume before lock cover painted",
        );
    }
    if !sec.i8042_xlate_restored {
        ok = false;
        pool.push_static(
            "wake-lock violation: i8042 CTR_XLATE scancode translation missing after locked resume",
        );
    }
    ok
}

fn evaluate_s3_resume_core(
    trace: &S3ResumeTrace,
    target: S3TargetProfile,
    stages: &mut [S3StageVerdict; 6],
    mut failed_stages: Option<&mut Vec<S3ResumeStage>>,
    mut violations: Option<&mut ViolationPool<'_>>,
) -> (bool, u64, u64, bool, u8, bool) {
    let budget = target.budget();
    let total_us = trace.total_us();
    let total_budget_us = budget.total_resume_us;
    let total_within_budget = match target {
        S3TargetProfile::BareMetalTarget => total_us < total_budget_us,
        S3TargetProfile::QemuKvmTarget => total_us <= total_budget_us,
    };

    let security_ok = match violations.as_deref_mut() {
        Some(viols) => collect_security_issues_pool(trace.security, viols),
        None => trace.security.is_all_ok(),
    };

    let mut failed_mask = 0u8;
    for (stage_idx, (st, slot)) in S3ResumeStage::ALL
        .iter()
        .copied()
        .zip(stages.iter_mut())
        .enumerate()
    {
        let actual_us = trace.stage_us(st);
        let budget_us = budget.for_stage(st);
        let diff = budget_us as i128 - actual_us as i128;
        let headroom_us = diff.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        let overrun_us = actual_us.saturating_sub(budget_us);
        let passed = overrun_us == 0;
        if !passed {
            failed_mask |= 1u8 << stage_idx;
            if let Some(ref mut f) = failed_stages {
                f.push(st);
            }
            if let Some(ref mut viols) = violations {
                let name = st.as_str();
                let s = viols.slot(name.len() + 96);
                append_stage_budget_violation(s, name, actual_us, budget_us, overrun_us);
            }
        }
        *slot = S3StageVerdict {
            stage: st,
            actual_us,
            budget_us,
            headroom_us,
            overrun_us,
            passed,
        };
    }

    if !total_within_budget && let Some(ref mut viols) = violations {
        let tname = target.as_str();
        let s = viols.slot(tname.len() + 80);
        append_total_budget_violation(s, tname, total_us, total_budget_us);
    }

    let passed = security_ok && total_within_budget && failed_mask == 0;
    (
        security_ok,
        total_us,
        total_budget_us,
        total_within_budget,
        failed_mask,
        passed,
    )
}

/// Configurable regression tolerances for [`compare_s3_traces`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S3RegressionThresholds {
    /// Allowed relative slowdown in whole percent.
    pub max_regression_pct: u32,
    /// Minimum absolute slowdown (`us`) required to trigger a regression (jitter floor).
    pub max_regression_us: u64,
}

impl Default for S3RegressionThresholds {
    fn default() -> Self {
        Self {
            max_regression_pct: 10,
            max_regression_us: 5_000,
        }
    }
}

impl S3RegressionThresholds {
    /// Builds custom relative (`pct`) and absolute (`us`) S3 regression tolerances.
    pub const fn new(max_regression_pct: u32, max_regression_us: u64) -> Self {
        Self {
            max_regression_pct,
            max_regression_us,
        }
    }

    /// Computes allowed delta (`us`) for a given baseline (`max(abs_us, rel_us)`).
    pub fn allowed_delta_us(self, baseline_us: u64) -> u64 {
        let rel = ((baseline_us as u128).saturating_mul(self.max_regression_pct as u128) / 100)
            .min(u64::MAX as u128) as u64;
        self.max_regression_us.max(rel)
    }
}

/// Per-stage baseline-vs-candidate S3 resume latency delta.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S3StageDelta {
    /// Stage compared.
    pub stage: S3ResumeStage,
    /// Baseline stage duration (`us`).
    pub baseline_us: u64,
    /// Candidate stage duration (`us`).
    pub candidate_us: u64,
    /// Signed difference (`candidate_us - baseline_us`).
    pub delta_us: i64,
    /// Signed relative difference in basis points (`100` == `+1.00%`).
    pub delta_bps: Option<i64>,
    /// Allowed slowdown tolerance (`us`).
    pub allowed_delta_us: u64,
    /// `true` when candidate slowdown exceeded `allowed_delta_us`.
    pub regressed: bool,
}

/// Stage-by-stage regression comparison result for two [`S3ResumeTrace`] cycles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S3RegressionDiff {
    /// Tolerances applied.
    pub thresholds: S3RegressionThresholds,
    /// `true` only when candidate wake-lock security passed and no stage/total regressed.
    pub passed: bool,
    /// Candidate wake-lock security verdict.
    pub candidate_security_ok: bool,
    /// Total baseline resume latency (`us`).
    pub baseline_total_us: u64,
    /// Total candidate resume latency (`us`).
    pub candidate_total_us: u64,
    /// Signed total delta (`candidate_total_us - baseline_total_us`).
    pub total_delta_us: i64,
    /// Most severe offending stage when any stage regressed.
    pub worst_offending_stage: Option<S3ResumeStage>,
    /// Ordered per-stage comparisons.
    pub stages: [S3StageDelta; 6],
    /// Stages exceeding `allowed_delta_us`.
    pub regressed_stages: Vec<S3ResumeStage>,
    /// Violation details.
    pub violations: Vec<String>,
}

/// Stack-allocated zero-allocation S3 trace regression summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S3RegressionSummary {
    pub thresholds: S3RegressionThresholds,
    pub passed: bool,
    pub candidate_security_ok: bool,
    pub baseline_total_us: u64,
    pub candidate_total_us: u64,
    pub total_delta_us: i64,
    pub worst_offending_stage: Option<S3ResumeStage>,
    pub stages: [S3StageDelta; 6],
    pub regressed_mask: u8,
}

/// Compares baseline vs candidate S3 resume traces with zero heap allocations even on violations.
pub fn compare_s3_traces_summary(
    baseline: &S3ResumeTrace,
    candidate: &S3ResumeTrace,
    thresholds: S3RegressionThresholds,
) -> S3RegressionSummary {
    let mut stages = [S3StageDelta {
        stage: S3ResumeStage::FirmwareWake,
        baseline_us: 0,
        candidate_us: 0,
        delta_us: 0,
        delta_bps: None,
        allowed_delta_us: 0,
        regressed: false,
    }; 6];
    let (
        candidate_security_ok,
        baseline_total_us,
        candidate_total_us,
        total_delta_us,
        worst_offending_stage,
        regressed_mask,
        passed,
    ) = compare_s3_traces_core(baseline, candidate, thresholds, &mut stages, None, None);
    S3RegressionSummary {
        thresholds,
        passed,
        candidate_security_ok,
        baseline_total_us,
        candidate_total_us,
        total_delta_us,
        worst_offending_stage,
        stages,
        regressed_mask,
    }
}

/// Compares baseline vs candidate S3 resume cycles directly into `out`, reusing all vector and
/// violation `String` capacities with zero steady-state heap allocations even on regressions.
pub fn compare_s3_traces_into(
    baseline: &S3ResumeTrace,
    candidate: &S3ResumeTrace,
    thresholds: S3RegressionThresholds,
    out: &mut S3RegressionDiff,
) {
    out.thresholds = thresholds;
    out.regressed_stages.clear();
    let mut viol_pool = ViolationPool::new(&mut out.violations);
    let (
        candidate_security_ok,
        baseline_total_us,
        candidate_total_us,
        total_delta_us,
        worst_offending_stage,
        _,
        passed,
    ) = compare_s3_traces_core(
        baseline,
        candidate,
        thresholds,
        &mut out.stages,
        Some(&mut out.regressed_stages),
        Some(&mut viol_pool),
    );
    viol_pool.finish();
    out.passed = passed;
    out.candidate_security_ok = candidate_security_ok;
    out.baseline_total_us = baseline_total_us;
    out.candidate_total_us = candidate_total_us;
    out.total_delta_us = total_delta_us;
    out.worst_offending_stage = worst_offending_stage;
}

/// Compares baseline vs candidate S3 resume cycles stage-by-stage against `thresholds`.
pub fn compare_s3_traces(
    baseline: &S3ResumeTrace,
    candidate: &S3ResumeTrace,
    thresholds: S3RegressionThresholds,
) -> S3RegressionDiff {
    let mut diff = S3RegressionDiff {
        thresholds,
        passed: false,
        candidate_security_ok: false,
        baseline_total_us: 0,
        candidate_total_us: 0,
        total_delta_us: 0,
        worst_offending_stage: None,
        stages: [S3StageDelta {
            stage: S3ResumeStage::FirmwareWake,
            baseline_us: 0,
            candidate_us: 0,
            delta_us: 0,
            delta_bps: None,
            allowed_delta_us: 0,
            regressed: false,
        }; 6],
        regressed_stages: Vec::new(),
        violations: Vec::new(),
    };
    compare_s3_traces_into(baseline, candidate, thresholds, &mut diff);
    diff
}

fn compare_s3_traces_core(
    baseline: &S3ResumeTrace,
    candidate: &S3ResumeTrace,
    thresholds: S3RegressionThresholds,
    stages: &mut [S3StageDelta; 6],
    mut regressed_stages: Option<&mut Vec<S3ResumeStage>>,
    mut violations: Option<&mut ViolationPool<'_>>,
) -> (bool, u64, u64, i64, Option<S3ResumeStage>, u8, bool) {
    let candidate_security_ok = match violations.as_deref_mut() {
        Some(viols) => collect_security_issues_pool(candidate.security, viols),
        None => candidate.security.is_all_ok(),
    };

    let mut regressed_mask = 0u8;
    let mut worst: Option<(u64, u64, S3ResumeStage)> = None;

    for (idx, st) in S3ResumeStage::ALL.iter().copied().enumerate() {
        let base = baseline.stage_us(st);
        let cand = candidate.stage_us(st);
        let diff = cand as i128 - base as i128;
        let delta_us = diff.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        let delta_bps = if base == 0 {
            None
        } else {
            Some(((diff * 10_000) / base as i128).clamp(i64::MIN as i128, i64::MAX as i128) as i64)
        };
        let allowed = thresholds.allowed_delta_us(base);
        let excess = if cand > base && (cand - base) > allowed {
            (cand - base) - allowed
        } else {
            0
        };
        let regressed = excess > 0;
        if regressed {
            regressed_mask |= 1u8 << idx;
            if let Some(ref mut r) = regressed_stages {
                r.push(st);
            }
            if let Some(ref mut viols) = violations {
                let name = st.as_str();
                let s = viols.slot(name.len() + 112);
                append_stage_regression_violation(s, name, base, cand, cand - base, allowed);
            }
            let key = (excess, cand - base, st);
            if worst.is_none_or(|w| (key.0, key.1) > (w.0, w.1)) {
                worst = Some(key);
            }
        }
        stages[idx] = S3StageDelta {
            stage: st,
            baseline_us: base,
            candidate_us: cand,
            delta_us,
            delta_bps,
            allowed_delta_us: allowed,
            regressed,
        };
    }

    let baseline_total_us = baseline.total_us();
    let candidate_total_us = candidate.total_us();
    let total_delta_us = (candidate_total_us as i128 - baseline_total_us as i128)
        .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    let total_allowed = thresholds.allowed_delta_us(baseline_total_us);
    let total_regressed = candidate_total_us > baseline_total_us
        && (candidate_total_us - baseline_total_us) > total_allowed;
    if total_regressed && let Some(ref mut viols) = violations {
        let s = viols.slot(128);
        append_total_regression_violation(
            s,
            baseline_total_us,
            candidate_total_us,
            candidate_total_us - baseline_total_us,
            total_allowed,
        );
    }

    let passed = candidate_security_ok && regressed_mask == 0 && !total_regressed;
    let worst_offending_stage = if passed { None } else { worst.map(|w| w.2) };

    (
        candidate_security_ok,
        baseline_total_us,
        candidate_total_us,
        total_delta_us,
        worst_offending_stage,
        regressed_mask,
        passed,
    )
}

/// Summary of one S3 suspend/resume cycle stored inside [`S3HistoryRing`] (`CRNS3H01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S3HistoryEntry {
    /// Monotonic S3 cycle sequence (`>= 1`).
    pub cycle_seq: u64,
    /// Target profile active during evaluation.
    pub target: S3TargetProfile,
    /// Recorded wake source (`None` when firmware asserted no status).
    pub wake_source: Option<WakeSource>,
    /// Whether the wake was classified as spurious by [`WakePolicy`].
    pub spurious_wake: bool,
    /// Overall budget + security verdict.
    pub passed: bool,
    /// Wake-lock security verdict.
    pub security_ok: bool,
    /// Stage durations (`us`) indexed by [`S3ResumeStage::index`].
    pub stages_us: [u64; 6],
    /// Total resume duration (`us`).
    pub total_us: u64,
}

impl S3HistoryEntry {
    /// Builds a history entry from a cycle trace and its evaluated [`S3ResumeVerdict`].
    pub fn from_verdict(cycle_seq: u64, trace: &S3ResumeTrace, verdict: &S3ResumeVerdict) -> Self {
        let spurious_wake = verdict
            .wake_classification
            .as_ref()
            .is_some_and(WakeClassification::is_spurious);
        Self {
            cycle_seq,
            target: verdict.target,
            wake_source: trace.wake_source,
            spurious_wake,
            passed: verdict.passed,
            security_ok: verdict.security_ok,
            stages_us: trace.stage_array(),
            total_us: verdict.total_us,
        }
    }
}

/// Rolling `p50` / `p95` / `max` statistics across retained entries in [`S3HistoryRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S3RollingStats {
    /// Number of retained samples (`0..=16`).
    pub sample_count: usize,
    /// Median (`50th` percentile, nearest-rank) latency (`us`).
    pub p50_us: Option<u64>,
    /// `95th` percentile (nearest-rank) latency (`us`).
    pub p95_us: Option<u64>,
    /// Maximum observed latency (`us`).
    pub max_us: Option<u64>,
}

/// Persistent 16-cycle CRC32-authenticated S3 resume history ring (`CRNS3H01`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct S3HistoryRing {
    last_seq: u64,
    entries: Vec<S3HistoryEntry>,
}

impl S3HistoryRing {
    /// Creates an empty 16-cycle rolling history ring.
    pub const fn new() -> Self {
        Self {
            last_seq: 0,
            entries: Vec::new(),
        }
    }

    /// Fixed maximum entry count retained (`16`).
    pub const fn capacity(&self) -> usize {
        S3_HISTORY_CAPACITY
    }

    /// Number of currently stored entries (`0..=16`).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no S3 cycles have been recorded.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Highest allocated cycle sequence number.
    pub const fn last_cycle_seq(&self) -> u64 {
        self.last_seq
    }

    /// Chronological slice (oldest -> newest) of retained entries.
    pub fn entries(&self) -> &[S3HistoryEntry] {
        &self.entries
    }

    /// Most recently recorded cycle entry, if any.
    pub fn latest(&self) -> Option<&S3HistoryEntry> {
        self.entries.last()
    }

    /// Evaluates `trace`, assigns the next monotonic sequence id, appends to the ring, and returns it
    /// with zero intermediate heap allocations even on failing or spurious-wake cycles.
    pub fn record(
        &mut self,
        trace: &S3ResumeTrace,
        target: S3TargetProfile,
        wake_policy: Option<WakePolicy>,
    ) -> &S3HistoryEntry {
        let next = self.last_seq.saturating_add(1);
        let seq = if next == 0 { 1 } else { next };
        let summary = evaluate_s3_resume_summary(trace, target, wake_policy);
        let entry = S3HistoryEntry {
            cycle_seq: seq,
            target: summary.target,
            wake_source: trace.wake_source,
            spurious_wake: summary.wake_authorized == Some(false),
            passed: summary.passed,
            security_ok: summary.security_ok,
            stages_us: trace.stage_array(),
            total_us: summary.total_us,
        };
        self.push(entry);
        self.entries.last().expect("entry pushed")
    }

    /// Appends `entry`, evicting the oldest entry if the ring is already at capacity (`16`).
    pub fn push(&mut self, mut entry: S3HistoryEntry) {
        if entry.cycle_seq == 0 {
            let next = self.last_seq.saturating_add(1);
            entry.cycle_seq = if next == 0 { 1 } else { next };
        }
        self.last_seq = self.last_seq.max(entry.cycle_seq);
        if self.entries.len() == S3_HISTORY_CAPACITY {
            self.entries.rotate_left(1);
            *self.entries.last_mut().expect("non-empty ring") = entry;
            return;
        }
        if self.entries.is_empty() {
            self.entries.reserve_exact(S3_HISTORY_CAPACITY);
        }
        if self.entries.len() > S3_HISTORY_CAPACITY {
            let excess = self.entries.len() + 1 - S3_HISTORY_CAPACITY;
            self.entries.drain(..excess);
        }
        self.entries.push(entry);
    }

    /// Computes rolling `p50` / `p95` / `max` for a specific [`S3ResumeStage`].
    pub fn stage_stats(&self, stage: S3ResumeStage) -> S3RollingStats {
        compute_stats(self.entries.iter().map(|e| e.stages_us[stage.index()]))
    }

    /// Computes rolling `p50` / `p95` / `max` for end-to-end `total_us`.
    pub fn total_stats(&self) -> S3RollingStats {
        compute_stats(self.entries.iter().map(|e| e.total_us))
    }

    /// Encodes the `CRNS3H01` history ring directly into reusable `out` without reallocating.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), &'static str> {
        let count = self.entries.len();
        if count > S3_HISTORY_CAPACITY {
            return Err("S3 history exceeds 16-entry capacity");
        }
        for entry in &self.entries {
            if entry.cycle_seq == 0 {
                return Err("S3 history entry cycle_seq must be non-zero");
            }
        }
        let total =
            S3_HISTORY_HEADER_BYTES + count * S3_HISTORY_ENTRY_BYTES + S3_HISTORY_TRAILER_BYTES;
        out.clear();
        out.resize(total, 0);
        out[..8].copy_from_slice(&S3_HISTORY_MAGIC);
        out[8] = S3_HISTORY_VERSION;
        out[9] = count as u8;
        out[12..20].copy_from_slice(&self.last_seq.to_le_bytes());

        for (i, entry) in self.entries.iter().enumerate() {
            let start = S3_HISTORY_HEADER_BYTES + i * S3_HISTORY_ENTRY_BYTES;
            let rec = &mut out[start..start + S3_HISTORY_ENTRY_BYTES];
            rec[0..8].copy_from_slice(&entry.cycle_seq.to_le_bytes());
            rec[8] = entry.target as u8;
            rec[9] = entry.wake_source.map_or(0xFF, |s| s as u8);
            rec[10] = u8::from(entry.spurious_wake)
                | (u8::from(entry.passed) << 1)
                | (u8::from(entry.security_ok) << 2);
            for (idx, dur) in entry.stages_us.iter().enumerate() {
                rec[12 + idx * 8..20 + idx * 8].copy_from_slice(&dur.to_le_bytes());
            }
            rec[60..68].copy_from_slice(&entry.total_us.to_le_bytes());
            let rec_crc = crc32_ieee(&rec[..68]);
            rec[68..72].copy_from_slice(&rec_crc.to_le_bytes());
        }
        let body_end = total - S3_HISTORY_TRAILER_BYTES;
        let outer_crc = crc32_ieee(&out[..body_end]);
        out[body_end..total].copy_from_slice(&outer_crc.to_le_bytes());
        Ok(())
    }

    /// Encodes the ring as a CRC32-authenticated `CRNS3H01` binary payload.
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let total = S3_HISTORY_HEADER_BYTES
            + self.entries.len().min(S3_HISTORY_CAPACITY) * S3_HISTORY_ENTRY_BYTES
            + S3_HISTORY_TRAILER_BYTES;
        let mut out = Vec::with_capacity(total);
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Atomically validates and decodes a `CRNS3H01` payload directly into `self`, reusing
    /// existing `Vec` capacity with zero steady-state allocations. Leaves `self` untouched on error.
    pub fn decode_into(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        let min_len = S3_HISTORY_HEADER_BYTES + S3_HISTORY_TRAILER_BYTES;
        let max_len = min_len + S3_HISTORY_CAPACITY * S3_HISTORY_ENTRY_BYTES;
        if bytes.len() < min_len || bytes.len() > max_len {
            return Err("invalid S3 history size");
        }
        if bytes[..8] != S3_HISTORY_MAGIC {
            return Err("invalid S3 history magic");
        }
        if bytes[8] != S3_HISTORY_VERSION {
            return Err("unsupported S3 history version");
        }
        let count = bytes[9] as usize;
        if count > S3_HISTORY_CAPACITY {
            return Err("S3 history count exceeds capacity");
        }
        if bytes[10] != 0 || bytes[11] != 0 {
            return Err("non-zero reserved S3 history header bytes");
        }
        let expected_len =
            S3_HISTORY_HEADER_BYTES + count * S3_HISTORY_ENTRY_BYTES + S3_HISTORY_TRAILER_BYTES;
        if bytes.len() != expected_len {
            return Err("S3 history byte length mismatch");
        }
        let body = &bytes[..bytes.len() - 4];
        let want_outer_crc = le_u32(&bytes[bytes.len() - 4..]);
        if crc32_ieee(body) != want_outer_crc {
            return Err("S3 history outer CRC32 mismatch");
        }

        let last_seq = le_u64(&body[12..20]);
        let (chunks, _) = body[S3_HISTORY_HEADER_BYTES..].as_chunks::<S3_HISTORY_ENTRY_BYTES>();
        let mut prev_seq = 0u64;
        for rec in chunks {
            let want_rec_crc = le_u32(&rec[68..72]);
            if crc32_ieee(&rec[..68]) != want_rec_crc {
                return Err("S3 history entry CRC32 mismatch");
            }
            let cycle_seq = le_u64(&rec[0..8]);
            if cycle_seq == 0 || cycle_seq <= prev_seq || cycle_seq > last_seq {
                return Err("invalid S3 history cycle_seq ordering");
            }
            prev_seq = cycle_seq;
            let _ = S3TargetProfile::from_u8(rec[8])?;
            if rec[9] != 0xFF {
                let _ = WakeSource::from_u8(rec[9])?;
            }
            let flags = rec[10];
            if (flags & !0x07) != 0 || rec[11] != 0 {
                return Err("corrupt S3 history flags or reserved byte");
            }
        }

        self.entries.clear();
        self.entries.reserve(count);
        for rec in chunks {
            let cycle_seq = le_u64(&rec[0..8]);
            let target = S3TargetProfile::from_u8(rec[8]).expect("prevalidated");
            let wake_source = if rec[9] == 0xFF {
                None
            } else {
                Some(WakeSource::from_u8(rec[9]).expect("prevalidated"))
            };
            let flags = rec[10];
            let mut stages_us = [0u64; 6];
            for (idx, slot) in stages_us.iter_mut().enumerate() {
                *slot = le_u64(&rec[12 + idx * 8..20 + idx * 8]);
            }
            let total_us = le_u64(&rec[60..68]);
            self.entries.push(S3HistoryEntry {
                cycle_seq,
                target,
                wake_source,
                spurious_wake: (flags & 0x01) != 0,
                passed: (flags & 0x02) != 0,
                security_ok: (flags & 0x04) != 0,
                stages_us,
                total_us,
            });
        }
        self.last_seq = last_seq;
        Ok(())
    }

    /// Validates magic, wire bounds, outer CRC32, and every per-entry CRC32 fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut ring = Self::new();
        ring.decode_into(bytes)?;
        Ok(ring)
    }

    /// Decodes persisted bytes into `self` reusing existing capacity, or clears `self` cleanly on
    /// error and returns the failure reason.
    pub fn decode_recover_into(&mut self, bytes: &[u8]) -> Option<&'static str> {
        match self.decode_into(bytes) {
            Ok(()) => None,
            Err(err) => {
                self.last_seq = 0;
                self.entries.clear();
                Some(err)
            }
        }
    }

    /// Decodes persisted bytes or fails closed cleanly to an empty ring.
    pub fn decode_recover(bytes: &[u8]) -> (Self, Option<&'static str>) {
        match Self::decode(bytes) {
            Ok(ring) => (ring, None),
            Err(err) => (Self::new(), Some(err)),
        }
    }

    /// Appends rolling `p50`/`p95`/`max` summary JSON into `out` in a single pass over retained
    /// entries with zero intermediate allocations.
    pub fn write_json_into(&self, out: &mut String) {
        let count = self.entries.len().min(S3_HISTORY_CAPACITY);
        let mut tot_samples = [0u64; S3_HISTORY_CAPACITY];
        let mut stage_samples = [[0u64; S3_HISTORY_CAPACITY]; 6];
        for (i, entry) in self.entries.iter().take(count).enumerate() {
            tot_samples[i] = entry.total_us;
            for s in 0..6 {
                stage_samples[s][i] = entry.stages_us[s];
            }
        }
        let tot = stats_from_slice(&mut tot_samples[..count]);
        out.push_str("{\"magic\":\"CRNS3H01\",\"capacity\":");
        push_u64(out, S3_HISTORY_CAPACITY as u64);
        out.push_str(",\"count\":");
        push_u64(out, self.entries.len() as u64);
        out.push_str(",\"last_cycle_seq\":");
        push_u64(out, self.last_seq);
        out.push_str(",\"total_stats\":{\"sample_count\":");
        push_u64(out, tot.sample_count as u64);
        out.push_str(",\"p50_us\":");
        push_opt_u64(out, tot.p50_us);
        out.push_str(",\"p95_us\":");
        push_opt_u64(out, tot.p95_us);
        out.push_str(",\"max_us\":");
        push_opt_u64(out, tot.max_us);
        out.push_str("},\"stage_stats\":[");
        for (idx, st) in S3ResumeStage::ALL.iter().copied().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let s = stats_from_slice(&mut stage_samples[idx][..count]);
            out.push_str("{\"stage\":\"");
            out.push_str(st.as_str());
            out.push_str("\",\"sample_count\":");
            push_u64(out, s.sample_count as u64);
            out.push_str(",\"p50_us\":");
            push_opt_u64(out, s.p50_us);
            out.push_str(",\"p95_us\":");
            push_opt_u64(out, s.p95_us);
            out.push_str(",\"max_us\":");
            push_opt_u64(out, s.max_us);
            out.push('}');
        }
        out.push_str("]}");
    }

    /// Serializes rolling `p50`/`p95`/`max` summary and entries to JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(2048);
        self.write_json_into(&mut out);
        out
    }
}

/// Outcome of one named check inside [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelftestCheck {
    /// Short identifier of the verified invariant.
    pub name: &'static str,
    /// `true` if the assertion passed.
    pub passed: bool,
    /// Diagnostic note if failed or summary when passed.
    pub detail: String,
}

/// Full report returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S3SelftestReport {
    /// `true` when every check passed.
    pub passed: bool,
    /// Number of checks that passed.
    pub checks_passed: usize,
    /// Total checks executed.
    pub checks_total: usize,
    /// Per-check breakdown.
    pub checks: Vec<SelftestCheck>,
}

impl S3SelftestReport {
    /// Appends the selftest report JSON directly into `out`.
    pub fn write_json_into(&self, out: &mut String) {
        out.push_str("{\"ok\":");
        push_bool(out, self.passed);
        out.push_str(",\"passed\":");
        push_bool(out, self.passed);
        out.push_str(",\"checks_passed\":");
        push_u64(out, self.checks_passed as u64);
        out.push_str(",\"checks_total\":");
        push_u64(out, self.checks_total as u64);
        out.push_str(",\"checks\":[");
        for (idx, c) in self.checks.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            push_json_str(out, c.name);
            out.push_str(",\"passed\":");
            push_bool(out, c.passed);
            out.push_str(",\"detail\":");
            push_json_str(out, &c.detail);
            out.push('}');
        }
        out.push_str("]}\n");
    }

    /// Serializes the selftest report to JSON for `POST /power/sleep/selftest`.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(1024);
        self.write_json_into(&mut out);
        out
    }
}

/// Runs the self-contained S3 device policy, rollback, security, and budget gate self-test.
pub fn run_selftest() -> S3SelftestReport {
    let mut checks = Vec::new();
    let mut push_check = |name: &'static str, ok: bool, detail: String| {
        checks.push(SelftestCheck {
            name,
            passed: ok,
            detail,
        });
    };

    // 1. Default DAG ordering + exact reverse resume order + clean suspend/resume execution.
    let mut dag = SuspendDag::cranos_default();
    let dag_ok = match (dag.suspend_order(), dag.resume_order()) {
        (Ok(sus), Ok(res)) => {
            let rev_match = sus.iter().copied().rev().eq(res.iter().copied());
            let iommu_pos = res.iter().position(|&id| id == DeviceNodeId::Iommu);
            let i8042_pos = res.iter().position(|&id| id == DeviceNodeId::Ps2I8042);
            let nvme_pos = res.iter().position(|&id| id == DeviceNodeId::NvmeStorage);
            let cover_pos = res
                .iter()
                .position(|&id| id == DeviceNodeId::LockScreenGuard);
            let hid_pos = res.iter().position(|&id| id == DeviceNodeId::UsbHid);
            let vm_pos = res.iter().position(|&id| id == DeviceNodeId::GuestVms);
            let ordered = iommu_pos < nvme_pos
                && i8042_pos < cover_pos
                && nvme_pos < cover_pos
                && cover_pos < hid_pos
                && hid_pos < vm_pos;
            rev_match
                && ordered
                && dag.execute_suspend(|_, _| Ok(())).is_ok()
                && dag.execute_resume(|_| Ok(())).is_ok()
        }
        _ => false,
    };
    push_check(
        "dag_order_and_cycle_free",
        dag_ok,
        String::from("verified 13-node suspend/resume order and D0->D3->D0 cycle"),
    );

    // 2. Cycle rejection & mid-suspend veto rollback leaves zero stranded D3 devices.
    let mut cyclic = SuspendDag::new();
    let _ = cyclic.add_node(
        DeviceNodeId::Custom(1),
        DeviceClass::Platform,
        DevicePowerState::D3Hot,
        1,
    );
    let _ = cyclic.add_node(
        DeviceNodeId::Custom(2),
        DeviceClass::Storage,
        DevicePowerState::D3Hot,
        2,
    );
    let _ = cyclic.add_dependency(DeviceNodeId::Custom(1), DeviceNodeId::Custom(2));
    let _ = cyclic.add_dependency(DeviceNodeId::Custom(2), DeviceNodeId::Custom(1));
    let cycle_rejected = matches!(cyclic.suspend_order(), Err(DagError::CycleDetected { .. }));

    let mut tx_dag = SuspendDag::cranos_default();
    let abort = tx_dag.execute_suspend(|id, _| {
        if id == DeviceNodeId::NvmeStorage {
            Err(String::from("active ESP flush veto"))
        } else {
            Ok(())
        }
    });
    let rollback_ok = match abort {
        Err(ref rec) => {
            rec.vetoed_by == Some(DeviceNodeId::NvmeStorage)
                && rec.stranded_suspended_count == 0
                && !rec.rolled_back.is_empty()
                && tx_dag.suspended_count() == 0
        }
        Ok(_) => false,
    };
    push_check(
        "dag_cycle_and_transactional_rollback",
        cycle_rejected && rollback_ok,
        String::from("cycle rejected and mid-suspend veto restored zero stranded D3 devices"),
    );

    // 3. Wake-source allowlist defaults + CRNS3P01 CRC32 integrity.
    let pol = WakePolicy::safe_default();
    let encoded_pol = pol.encode();
    let mut tampered_pol = encoded_pol;
    tampered_pol[10] ^= 0xFF;
    let wake_ok = !pol
        .classify_wake_event(Some(WakeSource::PowerButton))
        .is_spurious()
        && pol
            .classify_wake_event(Some(WakeSource::UsbMouse))
            .is_spurious()
        && pol.classify_wake_event(None).is_spurious()
        && WakePolicy::decode(&encoded_pol) == Ok(pol)
        && WakePolicy::decode(&tampered_pol).is_err();
    push_check(
        "wake_policy_and_crns3p01_crc32",
        wake_ok,
        String::from("safe wake allowlist and CRNS3P01 CRC32 verified"),
    );

    // 4. <1s budget gate + wake-lock security invariant + CRNS3H01 history ring + regression diff.
    let fast = S3ResumeTrace {
        wake_source: Some(WakeSource::PowerButton),
        firmware_wake_us: 180_000,
        platform_iommu_us: 45_000,
        i8042_restore_us: 10_000,
        nvme_ready_us: 120_000,
        display_cover_us: 210_000,
        input_ready_us: 90_000,
        security: S3WakeSecurity {
            locked_before_sleep: true,
            shadow_blanked_before_sleep: true,
            cover_painted_before_input_unmask: true,
            i8042_xlate_restored: true,
        },
    };
    let fast_ok = evaluate_s3_resume(&fast, S3TargetProfile::BareMetalTarget, Some(pol)).passed;
    let mut insecure = fast;
    insecure.security.cover_painted_before_input_unmask = false;
    let sec_blocked =
        !evaluate_s3_resume(&insecure, S3TargetProfile::BareMetalTarget, Some(pol)).passed;

    let mut reg_cand = fast;
    reg_cand.nvme_ready_us += 90_000;
    let cmp = compare_s3_traces(&fast, &reg_cand, S3RegressionThresholds::default());
    let cmp_ok = !cmp.passed && cmp.worst_offending_stage == Some(S3ResumeStage::NvmeReady);

    let mut ring = S3HistoryRing::new();
    ring.record(&fast, S3TargetProfile::BareMetalTarget, Some(pol));
    let ring_wire = ring.encode().expect("encode selftest CRNS3H01");
    let ring_ok = S3HistoryRing::decode(&ring_wire) == Ok(ring);

    push_check(
        "resume_budget_security_and_crns3h01",
        fast_ok && sec_blocked && cmp_ok && ring_ok,
        String::from(
            "sub-1000ms gate, wake-lock invariant, regression diff, and CRNS3H01 verified",
        ),
    );

    let checks_passed = checks.iter().filter(|c| c.passed).count();
    let checks_total = checks.len();
    S3SelftestReport {
        passed: checks_passed == checks_total,
        checks_passed,
        checks_total,
        checks,
    }
}

fn stats_from_slice(slice: &mut [u64]) -> S3RollingStats {
    let count = slice.len();
    if count == 0 {
        return S3RollingStats {
            sample_count: 0,
            p50_us: None,
            p95_us: None,
            max_us: None,
        };
    }
    slice.sort_unstable();
    let p50_idx = (count * 50).div_ceil(100).saturating_sub(1);
    let p95_idx = (count * 95).div_ceil(100).saturating_sub(1);
    S3RollingStats {
        sample_count: count,
        p50_us: Some(slice[p50_idx]),
        p95_us: Some(slice[p95_idx]),
        max_us: Some(slice[count - 1]),
    }
}

fn compute_stats(iter: impl Iterator<Item = u64>) -> S3RollingStats {
    let mut samples = [0u64; S3_HISTORY_CAPACITY];
    let mut count = 0usize;
    for val in iter {
        if count < S3_HISTORY_CAPACITY {
            samples[count] = val;
            count += 1;
        }
    }
    stats_from_slice(&mut samples[..count])
}

fn le_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn le_u64(bytes: &[u8]) -> u64 {
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut chunk_start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\\' || b < 0x20 {
            if chunk_start < i {
                out.push_str(&s[chunk_start..i]);
            }
            match b {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                _ => out.push(' '),
            }
            chunk_start = i + 1;
        }
        i += 1;
    }
    if chunk_start < bytes.len() {
        out.push_str(&s[chunk_start..]);
    }
    out.push('"');
}

#[inline]
fn push_bool(out: &mut String, b: bool) {
    out.push_str(if b { "true" } else { "false" });
}

fn push_device_node_debug(out: &mut String, id: DeviceNodeId) {
    match id {
        DeviceNodeId::Iommu => out.push_str("Iommu"),
        DeviceNodeId::PcieRootPort => out.push_str("PcieRootPort"),
        DeviceNodeId::Ps2I8042 => out.push_str("Ps2I8042"),
        DeviceNodeId::NvmeStorage => out.push_str("NvmeStorage"),
        DeviceNodeId::DiscreteGpu => out.push_str("DiscreteGpu"),
        DeviceNodeId::GpuService => out.push_str("GpuService"),
        DeviceNodeId::DisplayCover => out.push_str("DisplayCover"),
        DeviceNodeId::LockScreenGuard => out.push_str("LockScreenGuard"),
        DeviceNodeId::AudioHda => out.push_str("AudioHda"),
        DeviceNodeId::Xhci => out.push_str("Xhci"),
        DeviceNodeId::UsbHid => out.push_str("UsbHid"),
        DeviceNodeId::Network => out.push_str("Network"),
        DeviceNodeId::GuestVms => out.push_str("GuestVms"),
        DeviceNodeId::Custom(n) => {
            out.push_str("Custom(");
            push_u64(out, u64::from(n));
            out.push(')');
        }
    }
}

fn push_power_state_debug(out: &mut String, state: DevicePowerState) {
    out.push_str(match state {
        DevicePowerState::D0Active => "D0Active",
        DevicePowerState::D1 => "D1",
        DevicePowerState::D2 => "D2",
        DevicePowerState::D3Hot => "D3Hot",
        DevicePowerState::D3Cold => "D3Cold",
        DevicePowerState::Faulted => "Faulted",
    });
}

fn fmt_dag_err(prefix: &str, err: &DagError) -> String {
    let mut out = String::with_capacity(prefix.len() + 64);
    out.push_str(prefix);
    match err {
        DagError::DuplicateNode(id) => {
            out.push_str("DuplicateNode(");
            push_device_node_debug(&mut out, *id);
            out.push(')');
        }
        DagError::UnknownNode(id) => {
            out.push_str("UnknownNode(");
            push_device_node_debug(&mut out, *id);
            out.push(')');
        }
        DagError::SelfDependency(id) => {
            out.push_str("SelfDependency(");
            push_device_node_debug(&mut out, *id);
            out.push(')');
        }
        DagError::InvalidSleepState(st) => {
            out.push_str("InvalidSleepState(");
            push_power_state_debug(&mut out, *st);
            out.push(')');
        }
        DagError::CycleDetected { remaining } => {
            out.push_str("CycleDetected { remaining: [");
            for (i, &id) in remaining.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                push_device_node_debug(&mut out, id);
            }
            out.push_str("] }");
        }
    }
    out
}

fn append_stage_budget_violation(
    out: &mut String,
    stage: &str,
    actual: u64,
    budget: u64,
    overrun: u64,
) {
    out.push_str(stage);
    out.push_str(" exceeded S3 stage budget: actual=");
    push_u64(out, actual);
    out.push_str("us budget=");
    push_u64(out, budget);
    out.push_str("us overrun=");
    push_u64(out, overrun);
    out.push_str("us");
}

fn append_total_budget_violation(out: &mut String, target: &str, total: u64, budget: u64) {
    out.push_str("total S3 resume exceeded target ");
    out.push_str(target);
    out.push_str(": total=");
    push_u64(out, total);
    out.push_str("us budget=");
    push_u64(out, budget);
    out.push_str("us");
}

fn append_stage_regression_violation(
    out: &mut String,
    stage: &str,
    base: u64,
    cand: u64,
    delta: u64,
    allowed: u64,
) {
    out.push_str(stage);
    out.push_str(" regressed: baseline=");
    push_u64(out, base);
    out.push_str("us candidate=");
    push_u64(out, cand);
    out.push_str("us (+");
    push_u64(out, delta);
    out.push_str("us > allowed ");
    push_u64(out, allowed);
    out.push_str("us)");
}

fn append_total_regression_violation(
    out: &mut String,
    base: u64,
    cand: u64,
    delta: u64,
    allowed: u64,
) {
    out.push_str("total S3 resume regressed: baseline=");
    push_u64(out, base);
    out.push_str("us candidate=");
    push_u64(out, cand);
    out.push_str("us (+");
    push_u64(out, delta);
    out.push_str("us > allowed ");
    push_u64(out, allowed);
    out.push_str("us)");
}

fn push_u64(out: &mut String, mut n: u64) {
    const DEC_DIGITS_2: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";
    if n < 10 {
        out.push((b'0' + n as u8) as char);
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = 20usize;
    while n >= 100 {
        let rem = ((n % 100) as usize) * 2;
        n /= 100;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    }
    if n >= 10 {
        let rem = (n as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + n as u8;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_opt_u64(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => push_u64(out, n),
        None => out.push_str("null"),
    }
}
