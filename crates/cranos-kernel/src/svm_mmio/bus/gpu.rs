use crate::npt::NptTable;
use cranos_runtime::gpu_service::{ClientGrant, ShmWindow};
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::render;
use cranos_runtime::venus_bridge::VenusBridge;

use super::super::addr::{
    GPU_CTRL_BASE, GPU_CTRL_END, VIRTIO_DEV_CONSOLE, VR_BUS_BASE, VR_BUS_END,
};
use super::super::ctrl::{GpuCtrlRole, pump_console_ctrl};
use super::super::device::VirtioMmioDev;
use super::super::{render_queue, venus_queue};
use super::MmioBus;

impl<'a> MmioBus<'a> {
    /// Returns `true` when `gpa` targets the `0xD000_5000` GPU/NVENC or `0xD000_6000` VR-bus window.
    pub const fn is_gpu_ctrl_mmio(gpa: u64) -> bool {
        (gpa >= GPU_CTRL_BASE && gpa < GPU_CTRL_END) || (gpa >= VR_BUS_BASE && gpa < VR_BUS_END)
    }

    pub fn enable_render(
        &mut self,
        owner: cranos_runtime::surface::Binding,
        backend: render::Backend,
    ) {
        self.render = Some(render_queue::Control::new(owner, backend));
    }

    pub fn enable_venus(&mut self, grant: ClientGrant, shm: ShmWindow) {
        self.render = None;
        self.venus = Some(venus_queue::VenusDevice::new(grant, shm, false));
    }

    pub fn enable_venus_local(
        &mut self,
        grant: ClientGrant,
        shm: ShmWindow,
        bridge: &'a mut VenusBridge,
    ) {
        self.render = None;
        self.venus = Some(venus_queue::VenusDevice::new(grant, shm, true));
        self.local_venus_bridge = Some(bridge);
    }

    pub fn enable_gpu_ctrl(&mut self) {
        self.gpu_ctrl = Some((
            VirtioMmioDev::new(VIRTIO_DEV_CONSOLE, 0, 2),
            GpuCtrlRole::Service,
        ));
    }

    pub fn enable_guest_nvenc(&mut self, grant: ClientGrant) {
        self.gpu_ctrl = Some((
            VirtioMmioDev::new(VIRTIO_DEV_CONSOLE, 0, 2),
            GpuCtrlRole::GuestNvenc(grant),
        ));
    }

    pub fn enable_guest_vr_bus(&mut self, grant: ClientGrant) {
        self.vr_bus = Some((VirtioMmioDev::new(VIRTIO_DEV_CONSOLE, 0, 2), grant));
    }

    pub fn has_gpu_ctrl(&self) -> bool {
        self.gpu_ctrl.is_some() || self.vr_bus.is_some()
    }

    pub fn render_irq_pending(&self) -> bool {
        self.render
            .as_ref()
            .is_some_and(|gpu| gpu.dev.irq_status & 1 != 0)
            || self
                .venus
                .as_ref()
                .is_some_and(|gpu| gpu.dev.irq_status & 1 != 0)
    }

    pub fn gpu_ctrl_irq_pending(&self) -> bool {
        self.gpu_ctrl
            .as_ref()
            .is_some_and(|(dev, _)| (dev.irq_status & 1) != 0)
            || self
                .vr_bus
                .as_ref()
                .is_some_and(|(dev, _)| (dev.irq_status & 1) != 0)
    }

    /// Returns the guest-side Venus client grant when VirtIO-GPU Venus is attached.
    pub fn venus_grant(&self) -> Option<ClientGrant> {
        self.venus.as_ref().map(venus_queue::VenusDevice::grant)
    }

    /// Drains ready Venus completions (and applies NPT blob map/unmap actions with `flush_tlb`)
    /// onto this guest's `NptTable`.
    pub unsafe fn pump_venus_completions(
        &mut self,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
        alloc_frame: impl FnMut() -> Option<u64>,
        mem: &GuestMemTable,
    ) -> bool {
        let Some(venus) = self.venus.as_mut() else {
            return false;
        };
        unsafe {
            venus.pump_completions(
                npt,
                flush_tlb,
                alloc_frame,
                mem,
                self.local_venus_bridge.as_deref_mut(),
            )
        }
    }

    /// Feeds queued host->guest framed requests into available RX buffers on `0xD000_5000`
    /// (GPU service / NVENC) and `0xD000_6000` (VR session bus).
    pub unsafe fn pump_gpu_ctrl_with_ram(
        &mut self,
        mem: &GuestMemTable,
        ensure_ram: &mut impl FnMut(u64, usize) -> bool,
    ) -> bool {
        let mut progressed = false;
        if let Some((dev, role)) = self.gpu_ctrl.as_mut() {
            let role = *role;
            progressed |= unsafe { pump_console_ctrl(dev, role, mem, ensure_ram) };
        }
        if let Some((dev, grant)) = self.vr_bus.as_mut() {
            let grant = *grant;
            progressed |=
                unsafe { pump_console_ctrl(dev, GpuCtrlRole::GuestVrBus(grant), mem, ensure_ram) };
        }
        progressed
    }

    pub fn local_venus_bridge_mut(&mut self) -> Option<&mut VenusBridge> {
        self.local_venus_bridge.as_deref_mut()
    }
}
