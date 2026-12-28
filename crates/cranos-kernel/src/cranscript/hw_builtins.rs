use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::cranscript::Val;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;

use crate::{acpi, ring0, xhci};

pub(super) fn call_hw(name: &str, args: &[Val]) -> Option<Result<Val, String>> {
    let res = match name {
        "gpu_bar0" => Ok(Val::Int(
            ring0::primary_gpu_bars().map(|b| b.0).unwrap_or(0) as i64,
        )),
        "gpu_bar1" => Ok(Val::Int(
            ring0::primary_gpu_bars().map(|b| b.1).unwrap_or(0) as i64,
        )),
        "gpu_bar3" => Ok(Val::Int(
            ring0::primary_gpu_bars().map(|b| b.2).unwrap_or(0) as i64,
        )),
        "jit_arena" => Ok(Val::Int(ring0::jit_arena_phys() as i64)),
        "pci_read32" => (|| {
            let b = args.first().ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u8;
            let d = args.get(1).ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u8;
            let f = args.get(2).ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u8;
            let o = args.get(3).ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u16;
            Ok(Val::Int(ring0::pci_read32_ext(b, d, f, o) as i64))
        })(),
        "pci_write32" => (|| {
            let b = args.first().ok_or("pci_write32(b,d,f,off,val)")?.as_i64()? as u8;
            let d = args.get(1).ok_or("pci_write32")?.as_i64()? as u8;
            let f = args.get(2).ok_or("pci_write32")?.as_i64()? as u8;
            let o = args.get(3).ok_or("pci_write32")?.as_i64()? as u16;
            let v = args.get(4).ok_or("pci_write32")?.as_i64()? as u32;
            ring0::pci_write32_ext(b, d, f, o, v).map_err(String::from)?;
            Ok(Val::Bool(true))
        })(),
        "mmio_map_uc" => (|| {
            let p = args.first().ok_or("mmio_map_uc(phys,size)")?.as_i64()? as u64;
            let s = args.get(1).ok_or("mmio_map_uc(phys,size)")?.as_i64()? as u64;
            ring0::map_mmio_uc(p, s).map_err(String::from)?;
            Ok(Val::Bool(true))
        })(),
        "mmio_read32" => (|| {
            let p = args.first().ok_or("mmio_read32(phys)")?.as_i64()? as u64;
            Ok(Val::Int(ring0::safe_mmio_read32(p)? as i64))
        })(),
        "mmio_write32" => (|| {
            let p = args.first().ok_or("mmio_write32(phys,val)")?.as_i64()? as u64;
            let v = args.get(1).ok_or("mmio_write32(phys,val)")?.as_i64()? as u32;
            ring0::safe_mmio_write32(p, v)?;
            Ok(Val::Bool(true))
        })(),
        "mem_read64" => (|| {
            let p = args.first().ok_or("mem_read64(phys)")?.as_i64()? as u64;
            Ok(Val::Int(ring0::safe_mem_read64(p)? as i64))
        })(),
        "mem_write64" => (|| {
            let p = args.first().ok_or("mem_write64(phys,val)")?.as_i64()? as u64;
            let v = args.get(1).ok_or("mem_write64(phys,val)")?.as_i64()? as u64;
            ring0::safe_mem_write64(p, v)?;
            Ok(Val::Bool(true))
        })(),
        "rdmsr" => (|| {
            let m = args.first().ok_or("rdmsr(msr)")?.as_i64()? as u32;
            Ok(Val::Int(ring0::safe_rdmsr(m)? as i64))
        })(),
        "wrmsr" => (|| {
            let m = args.first().ok_or("wrmsr(msr,val)")?.as_i64()? as u32;
            let v = args.get(1).ok_or("wrmsr(msr,val)")?.as_i64()? as u64;
            ring0::safe_wrmsr(m, v)?;
            Ok(Val::Bool(true))
        })(),
        "io_in8" => (|| {
            let p = args.first().ok_or("io_in8(port)")?.as_i64()? as u16;
            Ok(Val::Int(ring0::safe_io_in(p, 1)? as i64))
        })(),
        "io_in32" => (|| {
            let p = args.first().ok_or("io_in32(port)")?.as_i64()? as u16;
            Ok(Val::Int(ring0::safe_io_in(p, 4)? as i64))
        })(),
        "io_out8" => (|| {
            let p = args.first().ok_or("io_out8(port,val)")?.as_i64()? as u16;
            let v = args.get(1).ok_or("io_out8(port,val)")?.as_i64()? as u32;
            ring0::safe_io_out(p, 1, v)?;
            Ok(Val::Bool(true))
        })(),
        "io_out32" => (|| {
            let p = args.first().ok_or("io_out32(port,val)")?.as_i64()? as u16;
            let v = args.get(1).ok_or("io_out32(port,val)")?.as_i64()? as u32;
            ring0::safe_io_out(p, 4, v)?;
            Ok(Val::Bool(true))
        })(),
        "cpuid" => (|| {
            let leaf = args.first().ok_or("cpuid(leaf)")?.as_i64()? as u32;
            let sub = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u32;
            let (a, b, c, d) = ring0::cpuid_read(leaf, sub);
            Ok(Val::List(vec![
                Val::Int(a as i64),
                Val::Int(b as i64),
                Val::Int(c as i64),
                Val::Int(d as i64),
            ]))
        })(),
        "exec_x86" => (|| {
            let code = args.first().ok_or("exec_x86(code, ...)")?.as_str_cow();
            let a0 = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            let a1 = args.get(2).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            let a2 = args.get(3).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            let a3 = args.get(4).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            let (rax, _, _) = ring0::exec_x86(&code, a0, a1, a2, a3)?;
            Ok(Val::Int(rax as i64))
        })(),
        "acpi_rsdp" => Ok(Val::Int(acpi::rsdp_phys() as i64)),
        "smbios_addr" => Ok(Val::Int(crate::forensics::smbios_phys() as i64)),
        "efi_mmap" => {
            let snap = crate::forensics::memory_map_snapshot();
            let mut rows = Vec::with_capacity(snap.len());
            for (start, len, kind) in snap {
                rows.push(Val::List(vec![
                    Val::Int(start as i64),
                    Val::Int(len as i64),
                    Val::Int(kind as i64),
                ]));
            }
            Ok(Val::List(rows))
        }
        "gop_info" => {
            let (phys, size, w, h, stride, fmt) = crate::forensics::gop_framebuffer_info();
            Ok(Val::List(vec![
                Val::Int(phys as i64),
                Val::Int(size as i64),
                Val::Int(w as i64),
                Val::Int(h as i64),
                Val::Int(stride as i64),
                Val::Int(fmt as i64),
            ]))
        }
        "cpu_regs" => {
            let regs = ring0::cpu_control_regs();
            let mut out = Vec::with_capacity(regs.len());
            for r in regs {
                out.push(Val::Int(r as i64));
            }
            Ok(Val::List(out))
        }
        "pci_ecam" => {
            let (base, start_bus, end_bus) = acpi::find_mcfg_ecam_base().unwrap_or((0, 0, 0));
            Ok(Val::List(vec![
                Val::Int(base as i64),
                Val::Int(start_bus as i64),
                Val::Int(end_bus as i64),
            ]))
        }
        "mem_read8" => (|| {
            let p = args.first().ok_or("mem_read8(phys)")?.as_i64()? as u64;
            Ok(Val::Int(ring0::safe_mem_read_le(p, 1)? as i64))
        })(),
        "mem_read16" => (|| {
            let p = args.first().ok_or("mem_read16(phys)")?.as_i64()? as u64;
            Ok(Val::Int(ring0::safe_mem_read_le(p, 2)? as i64))
        })(),
        "mem_read32" => (|| {
            let p = args.first().ok_or("mem_read32(phys)")?.as_i64()? as u64;
            Ok(Val::Int(ring0::safe_mem_read_le(p, 4)? as i64))
        })(),
        "io_in16" => (|| {
            let p = args.first().ok_or("io_in16(port)")?.as_i64()? as u16;
            Ok(Val::Int(ring0::safe_io_in(p, 2)? as i64))
        })(),
        "io_out16" => (|| {
            let p = args.first().ok_or("io_out16(port,val)")?.as_i64()? as u16;
            let v = args.get(1).ok_or("io_out16(port,val)")?.as_i64()? as u32;
            ring0::safe_io_out(p, 2, v)?;
            Ok(Val::Bool(true))
        })(),
        "dma_alloc" => (|| {
            let sz = args
                .first()
                .ok_or("dma_alloc(size,align?)")?
                .as_i64()?
                .max(0) as usize;
            let align = args
                .get(1)
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(4096)
                .max(1) as usize;
            Ok(Val::Int(ring0::alloc_script_dma(sz, align)? as i64))
        })(),
        "ring0_unlocked" => Ok(Val::Bool(ring0::is_write_unlocked())),
        "usb_controllers" => {
            let ctrls = xhci::controllers_info();
            let mut list = Vec::with_capacity(ctrls.len());
            for (b, d, f, cap, max_p, ports) in ctrls {
                let mut port_vals = Vec::with_capacity(ports.len());
                for p in ports {
                    port_vals.push(Val::Int(p as i64));
                }
                list.push(Val::List(vec![
                    Val::Int(b as i64),
                    Val::Int(d as i64),
                    Val::Int(f as i64),
                    Val::Int(cap as i64),
                    Val::Int(max_p as i64),
                    Val::List(port_vals),
                ]));
            }
            Ok(Val::List(list))
        }
        "usb_control_in" => (|| {
            let ctrl = args
                .first()
                .ok_or("usb_control_in(ctrl,port,bm,b,val,idx,len)")?
                .as_i64()?
                .max(0) as usize;
            let port = args.get(1).ok_or("usb_control_in")?.as_i64()? as u8;
            let bm = args.get(2).ok_or("usb_control_in")?.as_i64()? as u8;
            let br = args.get(3).ok_or("usb_control_in")?.as_i64()? as u8;
            let wv = args.get(4).ok_or("usb_control_in")?.as_i64()? as u16;
            let wi = args.get(5).ok_or("usb_control_in")?.as_i64()? as u16;
            let len = args
                .get(6)
                .ok_or("usb_control_in")?
                .as_i64()?
                .clamp(0, 1024) as u16;
            if (bm & 0x80) == 0 {
                return Err(String::from(
                    "usb_control_in requires bm_req bit 7 set (IN)",
                ));
            }
            let bytes = xhci::raw_control_transfer(ctrl, port, bm, br, wv, wi, &[], len)?;
            let mut out = Vec::with_capacity(bytes.len());
            for b in bytes {
                out.push(Val::Int(b as i64));
            }
            Ok(Val::List(out))
        })(),
        "usb_control_out" => (|| {
            let ctrl = args
                .first()
                .ok_or("usb_control_out(ctrl,port,bm,b,val,idx,bytes)")?
                .as_i64()?
                .max(0) as usize;
            let port = args.get(1).ok_or("usb_control_out")?.as_i64()? as u8;
            let bm = args.get(2).ok_or("usb_control_out")?.as_i64()? as u8;
            let br = args.get(3).ok_or("usb_control_out")?.as_i64()? as u8;
            let wv = args.get(4).ok_or("usb_control_out")?.as_i64()? as u16;
            let wi = args.get(5).ok_or("usb_control_out")?.as_i64()? as u16;
            if (bm & 0x80) != 0 {
                return Err(String::from(
                    "usb_control_out requires bm_req bit 7 clear (OUT)",
                ));
            }
            let mut payload = if let Some(Val::List(items)) = args.get(6) {
                let mut buf = Vec::with_capacity(items.len());
                for it in items {
                    buf.push(it.as_i64()? as u8);
                }
                buf
            } else {
                Vec::new()
            };
            let _ = xhci::raw_control_transfer(ctrl, port, bm, br, wv, wi, &payload, 0)?;
            payload.clear();
            Ok(Val::Bool(true))
        })(),
        "elf_run" => (|| {
            let name = args.first().ok_or("elf_run(name,a0?,a1?)")?.as_str_cow();
            let a0 = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            let a1 = args.get(2).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            Ok(Val::Str(crate::elf_store::run_module(&name, a0, a1)?))
        })(),
        "elf_run_last" => (|| {
            let a0 = args.first().and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            let a1 = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            let a2 = args.get(2).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            let a3 = args.get(3).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            let (_, bytes) = crate::build_service::build_output(None, None, false)?;
            let run = crate::elf_loader::exec_elf64(&bytes, a0, a1, a2, a3, 250)
                .map_err(|e| format_debug_err("", &e))?;
            Ok(Val::Int(run.rax as i64))
        })(),
        "elf_run_build" => (|| {
            let build_id = args
                .first()
                .ok_or("elf_run_build(build_id, artifact, a0?, a1?, a2?, a3?)")?
                .as_i64()?;
            if build_id <= 0 {
                return Err(String::from("elf_run_build requires positive build_id"));
            }
            let artifact = args
                .get(1)
                .ok_or("elf_run_build(build_id, artifact, a0?, a1?, a2?, a3?)")?
                .as_str_cow();
            let a0 = args.get(2).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            let a1 = args.get(3).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            let a2 = args.get(4).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            let a3 = args.get(5).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
            let (_, bytes) =
                crate::build_service::build_output(Some(build_id as u64), Some(&artifact), false)?;
            let run = crate::elf_loader::exec_elf64(&bytes, a0, a1, a2, a3, 250)
                .map_err(|e| format_debug_err("", &e))?;
            Ok(Val::Int(run.rax as i64))
        })(),
        _ => return None,
    };
    Some(res)
}
