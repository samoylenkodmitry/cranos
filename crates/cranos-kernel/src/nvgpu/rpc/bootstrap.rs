use alloc::string::String;
use core::ptr::read_volatile;

use cranos_runtime::nvgpu_host_hotpath::{
    NvGpuDiagSnapshot, encode_gsp_registry_table_into, write_nvgpu_diag_into,
};

use crate::ring0;

use super::super::falcon::gsp_riscv_active;
use super::super::mmio::{rd_u32_le, rd_u64_le, rd32, wr_u32_le, wr_u64_le};
use super::super::types::{
    FLCN_CPUCTL, FLCN_MAILBOX0, FLCN_MAILBOX1, NV_PFB_PRI_MMU_WPR2_ADDR_HI,
    NV_PFB_PRI_MMU_WPR2_ADDR_LO, NV_PGSP_BASE, NV_PSEC_BASE, NV_XVE_PCI_MIRROR_BASE,
    NV_XVE_PCI_MIRROR_SIZE, NvGpuState, RPC_FN_GET_GSP_STATIC_INFO, RPC_FN_GSP_SET_SYSTEM_INFO,
    RPC_FN_SET_REGISTRY,
};

impl NvGpuState {
    pub(in crate::nvgpu) fn enqueue_system_info(&mut self) -> Result<(), String> {
        let mut buf = [0u8; 928]; // sizeof(GspSystemInfo) for r570
        let d = &self.pci;
        let bdf = ((d.bus as u64) << 8) | ((d.dev as u64) << 3) | (d.func as u64);
        let pci_dev_id = ring0::pci_read32(d.bus, d.dev, d.func, 0x00);
        let pci_sub_id = ring0::pci_read32(d.bus, d.dev, d.func, 0x2C);
        let pci_rev_id = ring0::pci_read32(d.bus, d.dev, d.func, 0x08) & 0xFF;

        wr_u64_le(&mut buf, 0, d.bar0);
        wr_u64_le(&mut buf, 8, d.bar1);
        wr_u64_le(&mut buf, 16, d.bar3);
        wr_u64_le(&mut buf, 32, bdf);
        wr_u64_le(&mut buf, 72, 0x0000_7FFF_FFFF_F000); // maxUserVa
        wr_u32_le(&mut buf, 80, NV_XVE_PCI_MIRROR_BASE);
        wr_u32_le(&mut buf, 84, NV_XVE_PCI_MIRROR_SIZE);
        wr_u32_le(&mut buf, 88, pci_dev_id);
        wr_u32_le(&mut buf, 92, pci_sub_id);
        wr_u32_le(&mut buf, 96, pci_rev_id);
        buf[896] = 1; // bIsPrimary
        buf[908] = 0; // bPreserveVideoMemoryAllocations
        self.send_rpc(RPC_FN_GSP_SET_SYSTEM_INFO, &buf)
    }

    pub(in crate::nvgpu) fn enqueue_registry_table(&mut self) -> Result<(), String> {
        let kvs: [(&str, u32); 3] = [
            ("RMSecBusResetEnable", 1),
            ("RMForcePcieConfigSave", 1),
            ("RMDevidCheckIgnore", 1),
        ];
        let mut buf = [0u8; 256];
        let total = encode_gsp_registry_table_into(&kvs, &mut buf)
            .ok_or_else(|| String::from("GSP registry table encode overflow"))?;
        self.send_rpc(RPC_FN_SET_REGISTRY, &buf[..total])
    }

    pub(in crate::nvgpu) fn fetch_static_info(&mut self) -> Result<(), String> {
        let req = [0u8; 1656];
        self.send_rpc(RPC_FN_GET_GSP_STATIC_INFO, &req)?;
        let resp = self.wait_rpc(RPC_FN_GET_GSP_STATIC_INFO, 1612, 5000)?;
        self.fb_bus_width = rd_u32_le(&resp, 1240).unwrap_or(0);
        self.l2_cache_size = rd_u32_le(&resp, 1256).unwrap_or(0);
        if let Some(ns) = resp.get(1260..1324) {
            let end = ns.iter().position(|&b| b == 0).unwrap_or(ns.len());
            self.gpu_name = String::from(core::str::from_utf8(&ns[..end]).unwrap_or("TU106M"));
        }
        self.bar1_pde_base = rd_u64_le(&resp, 1536).unwrap_or(0);
        self.bar2_pde_base = rd_u64_le(&resp, 1544).unwrap_or(0);
        self.h_internal_client = rd_u32_le(&resp, 1600).unwrap_or(0);
        self.h_internal_device = rd_u32_le(&resp, 1604).unwrap_or(0);
        self.h_internal_subdevice = rd_u32_le(&resp, 1608).unwrap_or(0);
        Ok(())
    }

    pub(in crate::nvgpu) fn diag_string(&self) -> String {
        let snap = NvGpuDiagSnapshot {
            riscv_active: gsp_riscv_active(self.bar0),
            gsp_cpuctl: rd32(self.bar0, NV_PGSP_BASE + FLCN_CPUCTL),
            gsp_mb0: rd32(self.bar0, NV_PGSP_BASE + FLCN_MAILBOX0),
            gsp_mb1: rd32(self.bar0, NV_PGSP_BASE + FLCN_MAILBOX1),
            sec2_mb0: rd32(self.bar0, NV_PSEC_BASE + FLCN_MAILBOX0),
            wpr2_lo: rd32(self.bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO),
            wpr2_hi: rd32(self.bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI),
            meta_verified: unsafe { read_volatile((self.wpr_meta_phys + 248) as *const u64) },
            cmdq_wptr: self.cmdq_wptr(),
            cmdq_rptr: self.cmdq_rptr(),
            msgq_wptr: self.msgq_wptr(),
            msgq_rptr: self.msgq_rptr(),
            msgq_entry_off: unsafe { read_volatile((self.msgq_phys + 28) as *const u32) },
            loginit_pp: unsafe { read_volatile(self.loginit_phys as *const u64) },
            logintr_pp: unsafe { read_volatile(self.logintr_phys as *const u64) },
            logrm_pp: unsafe { read_volatile(self.logrm_phys as *const u64) },
            seq_count: self.seq_count,
        };
        let mut out = String::with_capacity(256);
        write_nvgpu_diag_into(&mut out, &snap);
        out
    }
}
