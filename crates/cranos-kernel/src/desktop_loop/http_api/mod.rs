mod desktop_cmd;
mod llm_and_tools;
mod openai_watchdog;
mod system_and_apps;
mod vr_and_vm;

use crate::{
    app_installer, boot_slots, cpu, dev_loop, net, session_end, storage_bridge, tools_look,
    triage_look, vr_captures, warm_handoff,
};

use super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(super) fn drain_http_actions(&mut self, pass: &mut PassState) {
        // Dispatch deferred bare-metal HTTP rescue/tool/script/PCAP/model actions safely outside NET_STATE borrow.
        while let Some(http_act) = net::take_pending_http_action() {
            self.watchdog_activity_ns = cpu::now_nanos();
            match http_act {
                net::PendingHttpAction::Triage { conn_idx } => {
                    triage_look::start_http_triage(conn_idx);
                }
                net::PendingHttpAction::Bundle { conn_idx } => {
                    triage_look::start_http_bundle(conn_idx);
                }
                net::PendingHttpAction::BootSlots { conn_idx, op } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        boot_slots::start_http(client, op);
                    }
                }
                net::PendingHttpAction::WarmReboot { conn_idx, req } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        warm_handoff::start_http(client, req);
                    }
                }
                net::PendingHttpAction::DevKernelOp {
                    conn_idx,
                    caller,
                    body,
                } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        dev_loop::start_kernel_op_http(client, caller, body);
                    }
                }
                net::PendingHttpAction::Pcap {
                    conn_idx,
                    duration_ms,
                } => {
                    llm_and_tools::handle_http_pcap(conn_idx, duration_ms);
                }
                net::PendingHttpAction::Tool {
                    conn_idx,
                    name,
                    payload,
                    as_llm,
                } => {
                    self.handle_http_tool(conn_idx, name, payload, as_llm);
                }
                net::PendingHttpAction::Script {
                    conn_idx,
                    code,
                    arg,
                } => {
                    self.handle_http_script(conn_idx, code, arg);
                }
                net::PendingHttpAction::Sandbox {
                    conn_idx,
                    code,
                    a0,
                    a1,
                    a2,
                    a3,
                    timeout_ms,
                } => {
                    llm_and_tools::handle_http_sandbox(conn_idx, code, a0, a1, a2, a3, timeout_ms);
                }
                net::PendingHttpAction::LoadModel {
                    conn_idx,
                    selector,
                    backend,
                    fallback,
                    open_chat,
                } => {
                    self.handle_http_load_model(conn_idx, selector, backend, fallback, open_chat);
                }
                net::PendingHttpAction::DemoMode {
                    conn_idx,
                    open,
                    tab,
                    gpu,
                } => {
                    self.handle_http_demo_mode(conn_idx, open, tab, gpu);
                }
                net::PendingHttpAction::RemoteWindow { conn_idx, cmd } => {
                    self.handle_http_remote_window(conn_idx, cmd);
                }
                net::PendingHttpAction::UnloadModel { conn_idx } => {
                    self.handle_http_unload_model(conn_idx);
                }
                net::PendingHttpAction::WebSearch {
                    conn_idx,
                    query,
                    limit,
                    engine,
                } => {
                    self.net_tasks
                        .spawn_http_web_search(conn_idx, query, limit, engine);
                }
                net::PendingHttpAction::WebFetch {
                    conn_idx,
                    url,
                    max_chars,
                } => {
                    self.net_tasks
                        .spawn_http_web_fetch(conn_idx, url, max_chars);
                }
                net::PendingHttpAction::SearchIndex {
                    conn_idx,
                    path,
                    max_files,
                    max_mb,
                } => {
                    tools_look::http_search_index(conn_idx, path, max_files, max_mb);
                }
                net::PendingHttpAction::SaveCaptures { conn_idx } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        vr_captures::retry_unsaved(client);
                    }
                }
                net::PendingHttpAction::StopStorageService { conn_idx } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        storage_bridge::start_http_eject(client);
                    }
                    self.shared.borrow_mut().notify();
                }
                net::PendingHttpAction::WriteText {
                    conn_idx,
                    path,
                    text,
                } => {
                    self.net_tasks
                        .spawn_http(conn_idx, storage_bridge::write_text(path, text));
                }
                net::PendingHttpAction::Files {
                    conn_idx,
                    action,
                    path,
                    dst,
                } => {
                    self.net_tasks
                        .spawn_http(conn_idx, storage_bridge::host_vfs_op(action, path, dst));
                }
                net::PendingHttpAction::ZimList { conn_idx, rescan } => {
                    tools_look::http_zim_list(conn_idx, rescan);
                }
                net::PendingHttpAction::ListModels { conn_idx, rescan } => {
                    self.active_model_load
                        .start_http_list(conn_idx, rescan, &self.shared);
                }
                net::PendingHttpAction::ZimSearch {
                    conn_idx,
                    query,
                    archive,
                    mode,
                    limit,
                } => {
                    tools_look::http_zim_search(conn_idx, query, archive, mode, limit);
                }
                net::PendingHttpAction::ZimRead {
                    conn_idx,
                    archive,
                    path,
                    max_chars,
                    offset,
                    raw,
                } => {
                    tools_look::http_zim_read(conn_idx, archive, path, max_chars, offset, raw);
                }
                net::PendingHttpAction::Desktop { conn_idx, payload } => {
                    self.handle_http_desktop(pass, conn_idx, payload);
                }
                net::PendingHttpAction::DesktopControls { conn_idx } => {
                    self.handle_http_desktop_controls(conn_idx);
                }
                net::PendingHttpAction::VrPairApprove { conn_idx, code } => {
                    self.handle_http_vr_pair_approve(conn_idx, code);
                }
                net::PendingHttpAction::VrPairDeny { conn_idx } => {
                    self.handle_http_vr_pair_deny(conn_idx);
                }
                net::PendingHttpAction::VrSetStream { conn_idx, payload } => {
                    self.handle_http_vr_set_stream(conn_idx, payload);
                }
                net::PendingHttpAction::VrMenu { conn_idx } => {
                    vr_and_vm::handle_http_vr_menu(conn_idx);
                }
                net::PendingHttpAction::VrMenuRequest { conn_idx, payload } => {
                    self.handle_http_vr_menu_request(conn_idx, payload);
                }
                net::PendingHttpAction::VmSnapshotCapture { conn_idx, payload } => {
                    self.handle_http_vm_snapshot_capture(conn_idx, payload);
                }
                net::PendingHttpAction::VmSnapshotRestore { conn_idx, payload } => {
                    self.handle_http_vm_snapshot_restore(conn_idx, payload);
                }
                net::PendingHttpAction::VmUefiBoot { conn_idx, payload } => {
                    self.handle_http_vm_uefi_boot(conn_idx, payload);
                }
                net::PendingHttpAction::ConfigStatus { conn_idx } => {
                    self.net_tasks.spawn_config_status(conn_idx);
                }
                net::PendingHttpAction::SystemConfig { conn_idx, payload } => {
                    self.handle_http_system_config(conn_idx, payload);
                }
                net::PendingHttpAction::EndSession { conn_idx, request } => {
                    let body = session_end::remote(request);
                    net::finish_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        body.as_bytes(),
                    );
                }
                net::PendingHttpAction::ContainersConfig { conn_idx, payload } => {
                    self.handle_http_containers_config(conn_idx, payload);
                }
                net::PendingHttpAction::IntentsDefault { conn_idx, payload } => {
                    self.handle_http_intents_default(conn_idx, payload);
                }
                net::PendingHttpAction::FilesOpen { conn_idx, payload } => {
                    self.handle_http_files_open(conn_idx, payload);
                }
                net::PendingHttpAction::AppSearch { conn_idx, query } => {
                    self.net_tasks.spawn_http_app_search(conn_idx, query);
                }
                net::PendingHttpAction::AppInstall { conn_idx, payload } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        app_installer::http_install(client, &payload);
                        self.shared.borrow_mut().notify();
                    }
                }
                net::PendingHttpAction::AppInstallStatus { conn_idx } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        app_installer::answer_status(client);
                    }
                }
                net::PendingHttpAction::AppInstallCancel { conn_idx, payload } => {
                    self.handle_http_app_install_cancel(conn_idx, payload);
                }
                net::PendingHttpAction::DisplaySetMode { conn_idx, payload } => {
                    self.handle_http_display_set_mode(conn_idx, payload);
                }
                net::PendingHttpAction::VrLaunchGame { conn_idx, payload } => {
                    self.handle_http_vr_launch_game(conn_idx, payload);
                }
            }
        }

        self.poll_openai_and_peripherals();
    }
}
