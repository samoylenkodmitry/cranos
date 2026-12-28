use super::super::stack::NetStack;
use alloc::string::String;
use cranos_net::http::{HttpRequestContext, query_param};

impl NetStack {
    pub(super) fn try_dispatch_vtx_probes(
        &mut self,
        conn_idx: usize,
        ctx: &HttpRequestContext<'_>,
    ) -> bool {
        let &HttpRequestContext {
            method,
            path,
            path_base,
            hdr_part: _,
            body_part,
        } = ctx;

        if method != "POST" {
            return false;
        }

        if path_base == "/vm/probe" {
            if !crate::svm::is_supported() && crate::vtx::is_supported() {
                let (status, body) = crate::vtx::run_vtx_probe();
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            } else {
                match crate::svm::run_vmrun_probe() {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err_squote(conn_idx, "501 Not Implemented", &err)
                    }
                }
            }
            return true;
        }

        if path_base == "/vm/vtx_boot_linux" {
            let img_path = query_param(path, "path")
                .unwrap_or_else(|| String::from(crate::build_service::DEFAULT_LINUX_KERNEL));
            let initrd_path = query_param(path, "initrd");
            let mem_mib = query_param(path, "mem_mib")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(128);
            let max_exits = query_param(path, "max_exits")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(50_000);
            let cmdline = crate::tools::extract_json_str(body_part.trim(), "cmdline");
            let (status, body) = crate::vtx::boot_linux_bzimage_vtx(
                &img_path,
                initrd_path.as_deref(),
                mem_mib,
                max_exits,
                cmdline.as_deref(),
            );
            self.send_api_http_response(conn_idx, status, "application/json", &body);
            return true;
        }

        let probe_result = match path_base {
            "/vm/vtx_probe" => crate::vtx::run_vtx_probe(),
            "/vm/vtx_ondemand_guest" => crate::vtx::run_vtx_ondemand_guest_cycle(),
            "/vm/vtx_snapshot_probe" => crate::vtx::run_vtx_snapshot_probe(),
            "/vm/vtx_device_probe" => crate::vtx::run_vtx_device_probe(),
            "/vm/vtx_virtio_probe" => crate::vtx::run_vtx_virtio_probe(),
            "/vm/vtx_smp_probe" => crate::vtx::run_vtx_smp_probe(),
            "/vm/vtx_zygote_probe" => crate::vtx::run_vtx_zygote_probe(),
            "/vm/vtx_net_fb_probe" => crate::vtx::run_vtx_net_fb_probe(),
            "/vm/vtx_container_probe" => crate::vtx::run_vtx_container_probe(),
            "/vm/vtx_pool_probe" => crate::vtx::run_vtx_pool_probe(),
            "/vm/vtx_mp_snd_probe" => crate::vtx::run_vtx_mp_snd_probe(),
            "/vm/vtx_gpu_snap_probe" => crate::vtx::run_vtx_gpu_snap_probe(),
            "/vm/vtx_smp_huge_probe" => crate::vtx::run_vtx_smp_huge_probe(),
            "/vm/vtx_pci_smp_linux_probe" => crate::vtx::run_vtx_pci_smp_linux_probe(),
            "/vm/vtx_uefi_ovmf_probe" => crate::vtx::run_vtx_uefi_ovmf_probe(),
            "/vm/vtx_ovmf_platform_probe" => crate::vtx::run_vtx_ovmf_platform_probe(),
            "/vm/vtx_ovmf_zygote_probe" => crate::vtx::run_vtx_ovmf_zygote_probe(),
            "/vm/vtx_virtio_dual_os_probe" => crate::vtx::run_vtx_virtio_dual_os_probe(),
            "/vm/vtx_linux_zygote_probe" => crate::vtx::run_vtx_linux_zygote_probe(),
            "/vm/vtx_media_balloon_probe" => crate::vtx::run_vtx_media_balloon_probe(),
            "/vm/vtx_venus_v2_nested_probe" => crate::vtx::run_vtx_venus_v2_nested_probe(),
            "/vm/vtx_host_services_dualos_probe" => {
                crate::vtx::run_vtx_host_services_dualos_probe()
            }
            "/vm/vtx_vtd_pci_lifecycle_probe" => crate::vtx::run_vtx_vtd_pci_lifecycle_probe(),
            "/vm/vtx_ipc_build_budget_probe" => crate::vtx::run_vtx_ipc_build_budget_probe(),
            "/vm/vtx_bootstrap_driver_sandbox_probe" => {
                crate::vtx::run_vtx_bootstrap_driver_sandbox_probe()
            }
            "/vm/vtx_gpu_shared_arbiter_capture_probe" => {
                crate::vtx::run_vtx_gpu_shared_arbiter_capture_probe()
            }
            "/vm/vtx_multiwindow_clipboard_intent_audio_probe" => {
                crate::vtx::run_vtx_multiwindow_clipboard_intent_audio_probe()
            }
            "/vm/vtx_vr_zygote_dual_workload_probe" => {
                crate::vtx::run_vtx_vr_zygote_dual_workload_probe()
            }
            "/vm/vtx_autonomous_loop_updates_tray_probe" => {
                crate::vtx::run_vtx_autonomous_loop_updates_tray_probe()
            }
            "/vm/vtx_multidisplay_vfs_bootgate_probe" => {
                crate::vtx::run_vtx_multidisplay_vfs_bootgate_probe()
            }
            "/vm/vtx_idle_power_warm_display_probe" => {
                crate::vtx::run_vtx_idle_power_warm_display_probe()
            }
            "/vm/vtx_live_sleep_zerocopy_autoprep_probe" => {
                crate::vtx::run_vtx_live_sleep_zerocopy_autoprep_probe()
            }
            "/vm/vtx_direct_blk_eject_glx_gpuidle_probe" => {
                crate::vtx::run_vtx_direct_blk_eject_glx_gpuidle_probe()
            }
            "/vm/vtx_ap_handback_wait_hiber_probe" => {
                crate::vtx::run_vtx_ap_handback_wait_hiber_probe()
            }
            "/vm/vtx_rcu_wait_cache_wake_probe" => crate::vtx::run_vtx_rcu_wait_cache_wake_probe(),
            "/vm/vtx_vkinit_cmdline_id_multiprotocol_probe" => {
                crate::vtx::run_vtx_vkinit_cmdline_id_multiprotocol_probe()
            }
            "/vm/vtx_async_wl_warm_vk_idle_ap_probe" => {
                crate::vtx::run_vtx_async_wl_warm_vk_idle_ap_probe()
            }
            "/vm/vtx_readahead_hint_driver_warmup_probe" => {
                crate::vtx::run_vtx_readahead_hint_driver_warmup_probe()
            }
            "/vm/vtx_halted_sleep_start_pages_probe" => {
                crate::vtx::run_vtx_halted_sleep_start_pages_probe()
            }
            _ => return false,
        };

        let (status, body) = probe_result;
        self.send_api_http_response(conn_idx, status, "application/json", &body);
        true
    }
}
