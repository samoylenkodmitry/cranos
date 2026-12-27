//! Isolated Ring-3 Modern VirtIO 1.0 PCIe GPU driver (`1af4:1050`)
//! (Track F Stage 4k, extends #2 and #173 — completing all 6 Stage 4 device priority layers).
//!
//! Operates strictly inside Ring-3 using mediated `SYS_DRV_OP` capabilities (`DRV_OP_PCI_CFG_READ`
//! with BAR/ROM HPAs masked, `PciMmio` on BAR4, 4 KiB-isolated `PciDma` 64 KiB IOVA space, and
//! kernel-managed physical `PciIrq` MSI-X vector 0). Renders 2D BGRA8 scanout frames through
//! `controlq` (`GET_DISPLAY_INFO`, `RESOURCE_CREATE_2D`, `RESOURCE_ATTACH_BACKING`, `SET_SCANOUT`,
//! `TRANSFER_TO_HOST_2D`, `RESOURCE_FLUSH`, `RESOURCE_UNREF`) using strictly IOMMU IOVAs.

use core::arch::asm;

use cranos_runtime::driver_sdk::GrantInfoEntry;
use cranos_runtime::driver_service::{SVC_IPC_HDR_LEN, SVC_MAX_PAYLOAD_LEN};
use cranos_runtime::kernel_iommu_s3_handoff_hotpath::{fill_bgra_chunk, fnv1a_two_band_bgra};
use cranos_runtime::ld_userdrv_zygote_hotpath::{
    VgpuInfoView, write_vgpu_hex_resp_into, write_vgpu_info_into, write_vgpu_render_ok_into,
};

use crate::virtio_pci::{
    VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE, VirtioModernQueue, VirtioQueueSpec, dma_read_inline,
    dma_write_inline, encode_desc, svc_poll_into, svc_reply_inline,
};
use crate::{pci_dma_info, pci_mmio_read, sys};

const VIRTIO_GPU_DEVICE_ID: u16 = 0x1050;

// VirtIO-GPU 1.0 controlq commands & responses.
const VIRTIO_GPU_CMD_GET_DISPLAY_INFO: u32 = 0x0100;
const VIRTIO_GPU_CMD_RESOURCE_CREATE_2D: u32 = 0x0101;
const VIRTIO_GPU_CMD_RESOURCE_UNREF: u32 = 0x0102;
const VIRTIO_GPU_CMD_SET_SCANOUT: u32 = 0x0103;
const VIRTIO_GPU_CMD_RESOURCE_FLUSH: u32 = 0x0104;
const VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D: u32 = 0x0105;
const VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING: u32 = 0x0106;
const VIRTIO_GPU_RESP_OK_NODATA: u32 = 0x1100;
const VIRTIO_GPU_RESP_OK_DISPLAY_INFO: u32 = 0x1101;
const VIRTIO_GPU_RESP_ERR_UNSPEC: u32 = 0x1200;
const VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER: u32 = 0x1205;
const VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM: u32 = 1;

// 4 KiB-isolated 64 KiB DMA buffer layout (rings occupy 0x0000..0x3000; zero HPAs exposed).
const REQ_BUF_OFF: u32 = 0x3000; // 4 KiB controlq command request
const RESP_BUF_OFF: u32 = 0x4000; // 4 KiB controlq command response
const FB_BACKING_OFF: u32 = 0x6000; // 16 KiB 64x64 BGRA8 backing (0x6000..0xA000)
const FB_WIDTH: u32 = 64;
const FB_HEIGHT: u32 = 64;
const FB_BYTES: usize = (FB_WIDTH as usize) * (FB_HEIGHT as usize) * 4;
const FB_UPLOAD_CHUNK_BYTES: usize = 4096; // 16 rows per INT 0x81 DMA write (4 syscalls vs 64)
const CMD_TIMEOUT_NS: u64 = 2_000_000_000;
static ZEROS_512: [u8; 512] = [0u8; 512];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GpuError {
    // Device returned an explicit VirtIO-GPU protocol error (`0x12xx`) with consistent queue state;
    // service may return an error reply and keep serving subsequent requests.
    Recoverable(u32),
    // Transport, DMA, timeout, or MSI-X ownership is uncertain; exit immediately for PCIe FLR.
    Fatal(i32),
}

struct VirtioGpu {
    queue: VirtioModernQueue,
    num_scanouts: u32,
    scanout_id: u32,
    display_w: u32,
    display_h: u32,
    next_res_id: u32,
    active_res_id: u32,
    frames_rendered: u64,
}

impl VirtioGpu {
    fn init(mmio: GrantInfoEntry, dma: GrantInfoEntry, irq: GrantInfoEntry) -> Result<Self, i32> {
        let (queue, _feat_lo, num_scanouts) = VirtioModernQueue::init(
            VirtioQueueSpec {
                mmio,
                dma,
                irq,
                expected_device_id: VIRTIO_GPU_DEVICE_ID,
                min_device_cfg_len: 16,
                tag: "vgpu",
            },
            |_dev_feat_lo| 0,
            |mmio_h, device_off| {
                // struct virtio_gpu_config: events_read(0), events_clear(4), num_scanouts(8), num_capsets(12)
                let scanouts = pci_mmio_read(mmio_h, device_off + 8, 4).map_err(|_| 221)? as u32;
                if scanouts == 0 {
                    eprintln!("vgpu device reported num_scanouts=0");
                    return Err(221);
                }
                Ok(scanouts)
            },
        )?;
        let mut gpu = Self {
            queue,
            num_scanouts,
            scanout_id: 0,
            display_w: 0,
            display_h: 0,
            next_res_id: 1,
            active_res_id: 0,
            frames_rendered: 0,
        };
        if let Err(e) = gpu.query_display_info() {
            gpu.shutdown();
            return Err(match e {
                GpuError::Fatal(c) => c,
                GpuError::Recoverable(_) => 222,
            });
        }
        Ok(gpu)
    }

    fn exec_cmd(
        &mut self,
        req: &[u8],
        resp: &mut [u8],
        expected_resp: u32,
    ) -> Result<(u32, u32), GpuError> {
        if req.len() > 4096 || resp.len() < 24 || resp.len() > 4096 {
            return Err(GpuError::Fatal(223));
        }
        if dma_write_inline(self.queue.dma_h, REQ_BUF_OFF, req) != req.len() as i64 {
            return Err(GpuError::Fatal(223));
        }
        // Zero response buffer before submission so stale bytes can never pass as a reply.
        if resp.len() <= ZEROS_512.len() {
            if dma_write_inline(self.queue.dma_h, RESP_BUF_OFF, &ZEROS_512[..resp.len()])
                != resp.len() as i64
            {
                return Err(GpuError::Fatal(223));
            }
        } else {
            let mut off = 0usize;
            while off < resp.len() {
                let chunk = (resp.len() - off).min(ZEROS_512.len());
                if dma_write_inline(
                    self.queue.dma_h,
                    RESP_BUF_OFF + off as u32,
                    &ZEROS_512[..chunk],
                ) != chunk as i64
                {
                    return Err(GpuError::Fatal(223));
                }
                off += chunk;
            }
        }
        let req_iova = self.queue.info.iova_base + u64::from(REQ_BUF_OFF);
        let resp_iova = self.queue.info.iova_base + u64::from(RESP_BUF_OFF);
        let mut chain = [0u8; 32];
        chain[0..16].copy_from_slice(&encode_desc(
            req_iova,
            req.len() as u32,
            VIRTQ_DESC_F_NEXT,
            1,
        ));
        chain[16..32].copy_from_slice(&encode_desc(
            resp_iova,
            resp.len() as u32,
            VIRTQ_DESC_F_WRITE,
            0,
        ));

        let (used_len, irqs) = self
            .queue
            .submit_and_wait(&chain, CMD_TIMEOUT_NS, "vgpu")
            .map_err(GpuError::Fatal)?;
        if used_len < 24 || (used_len as usize) > resp.len() {
            eprintln!(
                "vgpu malformed used_len={used_len} (resp_cap={})",
                resp.len()
            );
            return Err(GpuError::Fatal(224));
        }
        if dma_read_inline(self.queue.dma_h, RESP_BUF_OFF, resp) != resp.len() as i64 {
            return Err(GpuError::Fatal(225));
        }
        let resp_ty = u32::from_le_bytes([resp[0], resp[1], resp[2], resp[3]]);
        if resp_ty != expected_resp {
            // Only well-formed 24-byte known VirtIO-GPU 1.0 protocol error responses (0x1200..=0x1205)
            // are recoverable; malformed lengths or unknown codes (e.g. 0xffff_ffff) trigger FLR.
            if (VIRTIO_GPU_RESP_ERR_UNSPEC..=VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER)
                .contains(&resp_ty)
                && used_len == 24
            {
                return Err(GpuError::Recoverable(resp_ty));
            }
            eprintln!(
                "vgpu unexpected resp_ty={resp_ty:#x} used_len={used_len} (expected {expected_resp:#x})"
            );
            return Err(GpuError::Fatal(224));
        }
        // Success replies must carry the exact fixed response structure length.
        if used_len as usize != resp.len() {
            eprintln!(
                "vgpu truncated success reply used_len={used_len} (expected {})",
                resp.len()
            );
            return Err(GpuError::Fatal(224));
        }
        Ok((used_len, irqs))
    }

    fn cmd_nodata(&mut self, req: &[u8]) -> Result<u32, GpuError> {
        let mut resp = [0u8; 24];
        let (_used, irqs) = self.exec_cmd(req, &mut resp, VIRTIO_GPU_RESP_OK_NODATA)?;
        Ok(irqs)
    }

    fn query_display_info(&mut self) -> Result<(u32, u32, u32), GpuError> {
        let mut req = [0u8; 24];
        req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_GET_DISPLAY_INFO.to_le_bytes());
        let mut resp = [0u8; 24 + 16 * 24];
        let (_used, irqs) = self.exec_cmd(&req, &mut resp, VIRTIO_GPU_RESP_OK_DISPLAY_INFO)?;
        let rd = |o: usize| u32::from_le_bytes([resp[o], resp[o + 1], resp[o + 2], resp[o + 3]]);
        let scanout_limit = usize::try_from(self.num_scanouts).unwrap_or(0).min(16);
        for i in 0..scanout_limit {
            let base = 24 + i * 24;
            let w = rd(base + 8);
            let h = rd(base + 12);
            let enabled = rd(base + 16);
            if enabled != 0 && w >= FB_WIDTH && h >= FB_HEIGHT {
                self.scanout_id = i as u32;
                self.display_w = w;
                self.display_h = h;
                return Ok((w, h, irqs));
            }
        }
        eprintln!(
            "vgpu no enabled in-range scanout >= {FB_WIDTH}x{FB_HEIGHT} (num_scanouts={})",
            self.num_scanouts
        );
        Err(GpuError::Fatal(222))
    }

    fn unref_resource(&mut self, res_id: u32) -> Result<u32, GpuError> {
        let mut req = [0u8; 32];
        req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_UNREF.to_le_bytes());
        req[24..28].copy_from_slice(&res_id.to_le_bytes());
        self.cmd_nodata(&req)
    }

    fn flush_resource(&mut self, res_id: u32, w: u32, h: u32) -> Result<u32, GpuError> {
        let mut flush = [0u8; 48];
        flush[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_FLUSH.to_le_bytes());
        flush[32..36].copy_from_slice(&w.to_le_bytes());
        flush[36..40].copy_from_slice(&h.to_le_bytes());
        flush[40..44].copy_from_slice(&res_id.to_le_bytes());
        self.cmd_nodata(&flush)
    }

    // Renders a 64x64 two-band BGRA8 frame (`top_rgb` upper half, `bot_rgb` lower half) via
    // 4 KiB IOMMU-isolated backing IOVA + VirtIO-GPU 2D commands and flushes scanout 0.
    // Uploads the 16 KiB backing in four 4 KiB stack-framed DMA writes using only 2 chunk fills.
    fn render_bands(
        &mut self,
        top_rgb: [u8; 3],
        bot_rgb: [u8; 3],
    ) -> Result<(u32, u64, u32), GpuError> {
        let top_bgra = [top_rgb[2], top_rgb[1], top_rgb[0], 0xFF];
        let bot_bgra = [bot_rgb[2], bot_rgb[1], bot_rgb[0], 0xFF];
        let fnv = fnv1a_two_band_bgra(
            top_bgra,
            bot_bgra,
            ((FB_WIDTH as usize) * (FB_HEIGHT as usize)) / 2,
        );
        let mut chunk_buf = [0u8; FB_UPLOAD_CHUNK_BYTES];
        fill_bgra_chunk(&mut chunk_buf, top_bgra);
        let half_bytes = FB_BYTES / 2;
        for chunk_idx in 0..(FB_BYTES / FB_UPLOAD_CHUNK_BYTES) {
            let byte_off = chunk_idx * FB_UPLOAD_CHUNK_BYTES;
            if byte_off == half_bytes && bot_bgra != top_bgra {
                fill_bgra_chunk(&mut chunk_buf, bot_bgra);
            }
            let off = FB_BACKING_OFF + byte_off as u32;
            if dma_write_inline(self.queue.dma_h, off, &chunk_buf) != FB_UPLOAD_CHUNK_BYTES as i64 {
                return Err(GpuError::Fatal(226));
            }
        }

        let mut res_id = self.next_res_id;
        if res_id == 0 || res_id == self.active_res_id {
            res_id = res_id.wrapping_add(1).max(1);
            if res_id == self.active_res_id {
                res_id = res_id.wrapping_add(1).max(1);
            }
        }
        self.next_res_id = res_id.wrapping_add(1).max(1);
        let mut irqs = 0u32;

        // 1. RESOURCE_CREATE_2D
        let mut create = [0u8; 40];
        create[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_2D.to_le_bytes());
        create[24..28].copy_from_slice(&res_id.to_le_bytes());
        create[28..32].copy_from_slice(&VIRTIO_GPU_FORMAT_B8G8R8A8_UNORM.to_le_bytes());
        create[32..36].copy_from_slice(&FB_WIDTH.to_le_bytes());
        create[36..40].copy_from_slice(&FB_HEIGHT.to_le_bytes());
        irqs = irqs.saturating_add(self.cmd_nodata(&create)?);

        // 2-4. Pre-scanout stages (ATTACH_BACKING -> TRANSFER_TO_HOST_2D -> SET_SCANOUT).
        // If any step returns a well-formed Recoverable error before SET_SCANOUT succeeds, unref
        // `res_id` cleanly; escalate ANY cleanup failure (Fatal or Recoverable) to Fatal so a
        // stalled queue or leaked resource forces immediate PCIe FLR.
        let backing_iova = self.queue.info.iova_base + u64::from(FB_BACKING_OFF);
        let mut attach = [0u8; 48];
        attach[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_ATTACH_BACKING.to_le_bytes());
        attach[24..28].copy_from_slice(&res_id.to_le_bytes());
        attach[28..32].copy_from_slice(&1u32.to_le_bytes());
        attach[32..40].copy_from_slice(&backing_iova.to_le_bytes());
        attach[40..44].copy_from_slice(&(FB_BYTES as u32).to_le_bytes());
        let pre_scanout = (|| -> Result<u32, GpuError> {
            let mut step_irqs = self.cmd_nodata(&attach)?;

            // 3. TRANSFER_TO_HOST_2D (upload backing before switching scanout atomically)
            let mut xfer = [0u8; 56];
            xfer[0..4].copy_from_slice(&VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D.to_le_bytes());
            xfer[32..36].copy_from_slice(&FB_WIDTH.to_le_bytes());
            xfer[36..40].copy_from_slice(&FB_HEIGHT.to_le_bytes());
            xfer[48..52].copy_from_slice(&res_id.to_le_bytes());
            step_irqs = step_irqs.saturating_add(self.cmd_nodata(&xfer)?);

            // 4. SET_SCANOUT (consistent selected scanout_id -> res_id)
            let mut scanout = [0u8; 48];
            scanout[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SET_SCANOUT.to_le_bytes());
            scanout[32..36].copy_from_slice(&FB_WIDTH.to_le_bytes());
            scanout[36..40].copy_from_slice(&FB_HEIGHT.to_le_bytes());
            scanout[40..44].copy_from_slice(&self.scanout_id.to_le_bytes());
            scanout[44..48].copy_from_slice(&res_id.to_le_bytes());
            step_irqs = step_irqs.saturating_add(self.cmd_nodata(&scanout)?);
            Ok(step_irqs)
        })();
        match pre_scanout {
            Ok(step_irqs) => irqs = irqs.saturating_add(step_irqs),
            Err(GpuError::Fatal(code)) => return Err(GpuError::Fatal(code)),
            Err(GpuError::Recoverable(ty)) => {
                if let Err(cleanup_err) = self.unref_resource(res_id) {
                    let code = match cleanup_err {
                        GpuError::Fatal(c) => c,
                        GpuError::Recoverable(_) => 228,
                    };
                    return Err(GpuError::Fatal(code));
                }
                return Err(GpuError::Recoverable(ty));
            }
        }

        // SET_SCANOUT succeeded: `res_id` is now the live scanout resource immediately, so never
        // report `old_res` as active if RESOURCE_FLUSH subsequently fails.
        let old_res = self.active_res_id;
        self.active_res_id = res_id;

        // 5. RESOURCE_FLUSH
        let flush_res = self.flush_resource(res_id, FB_WIDTH, FB_HEIGHT);
        if let Err(GpuError::Fatal(code)) = flush_res {
            return Err(GpuError::Fatal(code));
        }

        // 6. Retire prior active resource cleanly; any failure to unref leaks host memory per
        // render or leaves queue ownership uncertain, so escalate directly to Fatal (PCIe FLR).
        if old_res != 0 {
            match self.unref_resource(old_res) {
                Ok(unref_irqs) => irqs = irqs.saturating_add(unref_irqs),
                Err(GpuError::Fatal(code)) => return Err(GpuError::Fatal(code)),
                Err(GpuError::Recoverable(_)) => return Err(GpuError::Fatal(229)),
            }
        }
        match flush_res {
            Ok(flush_irqs) => {
                irqs = irqs.saturating_add(flush_irqs);
                self.frames_rendered = self.frames_rendered.saturating_add(1);
                Ok((res_id, fnv, irqs))
            }
            Err(err) => Err(err),
        }
    }

    fn trigger_oob_dma_and_spin(&mut self) -> ! {
        let mut req = [0u8; 24];
        req[0..4].copy_from_slice(&VIRTIO_GPU_CMD_GET_DISPLAY_INFO.to_le_bytes());
        let _ = dma_write_inline(self.queue.dma_h, REQ_BUF_OFF, &req);
        let req_iova = self.queue.info.iova_base + u64::from(REQ_BUF_OFF);
        let unmapped_iova = self.queue.info.iova_base + self.queue.info.mapped_bytes;
        let mut chain = [0u8; 32];
        chain[0..16].copy_from_slice(&encode_desc(req_iova, 24, VIRTQ_DESC_F_NEXT, 1));
        chain[16..32].copy_from_slice(&encode_desc(unmapped_iova, 408, VIRTQ_DESC_F_WRITE, 0));
        self.queue.kick_raw_chain_and_spin(&chain)
    }

    fn shutdown(&self) {
        self.queue.shutdown();
    }
}

fn parse_rgb_hex(s: &str) -> Option<[u8; 3]> {
    let mut rgb = [0u8; 3];
    (cranos_runtime::driver_sdk::hex_decode_into(s, &mut rgb) == Some(3)).then_some(rgb)
}

// One-shot trial probe for VirtIO 1.0 PCIe GPU (`1af4:1050`): verifies HPA masking, queries
// scanout display info, renders a 64x64 BGRA8 frame over 4 KiB IOMMU + physical MSI-X, and resets
// cleanly for hardware PCIe FLR verification before installation.
pub(crate) fn run_pci_vgpu_probe(
    mmio: GrantInfoEntry,
    dma: GrantInfoEntry,
    irq: GrantInfoEntry,
) -> i32 {
    let mmio_h = mmio.handle.0;
    let dma_h = dma.handle.0;

    let Ok(info) = pci_dma_info(dma_h) else {
        return 210;
    };
    if sys::drv_pci_cfg_read(mmio_h, 0x10) != sys::EACCES
        || sys::drv_pci_cfg_read(mmio_h, 0x14) != sys::EACCES
        || sys::drv_pci_cfg_read(mmio_h, 0x20) != sys::EACCES
        || sys::drv_pci_cfg_read(mmio_h, 0x30) != sys::EACCES
    {
        eprintln!("vgpu BAR/ROM HPA read was not blocked by kernel");
        return 220;
    }

    let mut gpu = match VirtioGpu::init(mmio, dma, irq) {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let (res_id, fnv, irqs) = match gpu.render_bands([0x20, 0xA0, 0xE0], [0xF0, 0x78, 0x28]) {
        Ok(v) => v,
        Err(GpuError::Fatal(rc)) => {
            gpu.shutdown();
            return rc;
        }
        Err(GpuError::Recoverable(ty)) => {
            eprintln!("vgpu trial render returned error {ty:#x}");
            gpu.shutdown();
            return 227;
        }
    };
    let total_irqs = gpu.queue.total_irqs;
    gpu.shutdown();
    println!(
        "DRV_PCI_VGPU_OK devid={:#06x} display={}x{} scanouts={} res={} hash={fnv:016x} irqs={total_irqs} step_irqs={irqs}",
        info.bdf_devid, gpu.display_w, gpu.display_h, gpu.num_scanouts, res_id
    );
    0
}

// Long-lived Ring-3 PCIe VirtIO-GPU driver service daemon (`1af4:1050`):
// - `info` -> returns scanout geometry, frame count, active resource, and MSI-X IRQ count
// - `render <top_rrggbb> <bot_rrggbb>` -> renders 64x64 two-band frame via IOMMU DMA + MSI-X
// - `bad_res` -> flushes invalid resource ID `999999` and proves recoverable VirtIO error handling
// - `crash` -> `#UD` crash to verify supervisor PCIe FLR recovery and restart
// - `spin` -> tight loop to verify mid-op cancel + stop hardware PCIe FLR teardown
// - `oob` -> out-of-bounds DMA targeting `iova_base + mapped_bytes` for hardware IOMMU quarantine
pub(crate) fn run_service_vgpu(
    mmio: GrantInfoEntry,
    dma: GrantInfoEntry,
    irq: GrantInfoEntry,
) -> i32 {
    let mut gpu = match VirtioGpu::init(mmio, dma, irq) {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let mut buf = [0u8; SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN];
    let mut reply_buf = String::with_capacity(192);

    loop {
        let (req_id, payload_len) = match svc_poll_into(&mut buf) {
            Ok(v) => v,
            Err(rc) => {
                gpu.shutdown();
                return rc;
            }
        };
        let Ok(text) = core::str::from_utf8(&buf[SVC_IPC_HDR_LEN..SVC_IPC_HDR_LEN + payload_len])
        else {
            if let Err(rc) = svc_reply_inline(req_id, -1, b"ERR_UTF8") {
                gpu.shutdown();
                return rc;
            }
            continue;
        };
        let trimmed = text.trim();
        if trimmed == "info" {
            let view = VgpuInfoView {
                bdf_devid: gpu.queue.info.bdf_devid,
                display_w: gpu.display_w,
                display_h: gpu.display_h,
                num_scanouts: gpu.num_scanouts,
                frames_rendered: gpu.frames_rendered,
                active_res_id: gpu.active_res_id,
                total_irqs: gpu.queue.total_irqs,
            };
            write_vgpu_info_into(&mut reply_buf, &view);
            if let Err(rc) = svc_reply_inline(req_id, 0, reply_buf.as_bytes()) {
                gpu.shutdown();
                return rc;
            }
        } else if let Some(rest) = trimmed.strip_prefix("render ") {
            let mut parts = rest.split_whitespace();
            let (Some(top_hex), Some(bot_hex), None) = (parts.next(), parts.next(), parts.next())
            else {
                if let Err(rc) = svc_reply_inline(req_id, -1, b"ERR_RENDER_SYNTAX") {
                    gpu.shutdown();
                    return rc;
                }
                continue;
            };
            let (Some(top_rgb), Some(bot_rgb)) = (parse_rgb_hex(top_hex), parse_rgb_hex(bot_hex))
            else {
                if let Err(rc) = svc_reply_inline(req_id, -1, b"ERR_RENDER_HEX") {
                    gpu.shutdown();
                    return rc;
                }
                continue;
            };
            match gpu.render_bands(top_rgb, bot_rgb) {
                Ok((res_id, fnv, irqs)) => {
                    write_vgpu_render_ok_into(
                        &mut reply_buf,
                        res_id,
                        gpu.frames_rendered,
                        fnv,
                        irqs,
                        gpu.queue.total_irqs,
                    );
                    if let Err(rc) = svc_reply_inline(req_id, 0, reply_buf.as_bytes()) {
                        gpu.shutdown();
                        return rc;
                    }
                }
                Err(GpuError::Recoverable(ty)) => {
                    write_vgpu_hex_resp_into(&mut reply_buf, "VGPU_ERR_PROTO", ty);
                    if let Err(rc) = svc_reply_inline(req_id, -1, reply_buf.as_bytes()) {
                        gpu.shutdown();
                        return rc;
                    }
                }
                Err(GpuError::Fatal(code)) => {
                    gpu.shutdown();
                    return code;
                }
            }
        } else if trimmed == "bad_res" {
            match gpu.flush_resource(999_999, FB_WIDTH, FB_HEIGHT) {
                Ok(_) => {
                    if let Err(rc) = svc_reply_inline(req_id, -1, b"VGPU_UNEXPECTED_OK") {
                        gpu.shutdown();
                        return rc;
                    }
                }
                Err(GpuError::Recoverable(ty)) => {
                    write_vgpu_hex_resp_into(&mut reply_buf, "VGPU_BAD_RES_REJECTED", ty);
                    if let Err(rc) = svc_reply_inline(req_id, 0, reply_buf.as_bytes()) {
                        gpu.shutdown();
                        return rc;
                    }
                }
                Err(GpuError::Fatal(code)) => {
                    gpu.shutdown();
                    return code;
                }
            }
        } else if trimmed == "crash" {
            unsafe {
                asm!("ud2", options(noreturn));
            }
        } else if trimmed == "spin" {
            let mut acc = 0u64;
            loop {
                acc = acc.wrapping_add(1);
                core::hint::black_box(acc);
            }
        } else if trimmed == "oob" {
            gpu.trigger_oob_dma_and_spin();
        } else if let Err(rc) = svc_reply_inline(req_id, -1, b"ERR_UNKNOWN_CMD") {
            gpu.shutdown();
            return rc;
        }
    }
}
