//! Native bare-metal tool calling for Inkling-2 inside CranOS.
//!
//! Combines fast hardware/GPU inspection, read-only ext4 SSD browsing, `/ram` workspace,
//! the in-kernel `CranScript` systems VM (with live GOP framebuffer canvas + hardware
//! bindings), fault-trapped Ring-0 native x86_64 JIT execution, live OS self-tuning
//! (`os_tune`), and self-registered dynamic tools (`register_tool`).

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;
use cranos_llm::LoopCdMode;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::kernel_pass3_drv_script_tools_cfg_hotpath::append_raw_json_array_into;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    IndexFilesSummaryView, ToolResultSliceView, append_space_surface_id_into,
    parse_driver_top_fields_into, parse_write_file_payload_into, validate_json_object_action_into,
    write_acpi_found_display_into, write_acpi_missing_into, write_app_surface_into,
    write_audio_melody_outcome_into, write_audio_tone_outcome_into, write_build_ram_arena_err_into,
    write_build_simple_err_into, write_calc_ok_outcome_into, write_dev_exec_err_outcome_into,
    write_exec_sandbox_ok_display_into, write_exec_sandbox_trap_display_into,
    write_exec_x86_ok_outcome_into, write_focused_surface_into, write_grep_hits_display_into,
    write_grep_no_matches_into, write_index_files_outcome_into, write_list_files_display_into,
    write_list_files_raw_err_into, write_net_pcap_summary_into, write_nvme_selftest_display_into,
    write_pci_bdf_display_into, write_pci_list_display_into, write_prefixed_str_into,
    write_ram_not_found_outcome_into, write_read_file_lines_display_into,
    write_register_tool_not_found_into, write_register_tool_outcome_into, write_rust_app_tag_into,
    write_search_hits_display_into, write_session_queued_into, write_shared_home_copied_err_into,
    write_surface_id_only_into, write_task_err_display_into, write_task_ok_display_into,
    write_tool_arg_bracket_err_into, write_tool_arg_ok_len_into, write_tool_arg_status_err_into,
    write_tool_arg_u64_suffix_into, write_tool_bracket_err_into, write_tool_result_err_into,
    write_tool_result_outcome_into, write_tool_u64_suffix_into, write_unknown_action_err_into,
    write_unknown_tool_outcome_into, write_vm_exec_pinned_body_into,
    write_vm_exec_queued_body_into, write_vm_exec_running_body_into, write_vm_exec_tag_into,
    write_vm_exec_unpinned_body_into, write_web_fetch_outcome_into, write_web_search_display_into,
    write_web_search_err_into, write_write_file_ok_outcome_into, write_zygote_queued_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    SysInfoView, UsbDiskLineView, ZimArticleJsonView, format_vm_exec_cancelled,
    parse_port_scan_list, push_os_tune_accent, push_os_tune_fans, push_os_tune_sep,
    truncate_chars_in_place, write_build_arena_err_into, write_error_prefixed_into,
    write_sandbox_elf_run_json_into, write_slash_prefixed_into, write_sys_info_into,
    write_tool_arg_display_into, write_tool_arg_err_display_into, write_tool_display_into,
    write_usb_disk_line_into, write_vm_exec_report_into, write_zim_read_outcome_into,
};
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::sticks::{self, End};
use cranos_runtime::tool_completion::{
    ContinuationAction, HubError, InvocationTicket, ToolCompletionEvent, ToolCompletionHub,
    ToolUiEffect, plan_continuation,
};
use cranos_runtime::tool_json_hotpath::{
    contains_ascii_case_insensitive, extract_json_bool as rt_extract_json_bool,
    extract_json_str_cow, extract_json_u64 as rt_extract_json_u64,
    extract_json_usize as rt_extract_json_usize, parse_hex16_trimmed, parse_subsys_hex,
    parse_underscored_u64_radix, write_custom_tool_schema_into,
};
use cranos_runtime::tools_script_mload_hotpath::{
    EspRescueAction, NetDiagAction, NvmeSmartAction, WifiToolAction, parse_esp_rescue_action,
    parse_net_diag_action, parse_nvme_smart_action, parse_optional_json_str_field_into,
    parse_wifi_tool_action, write_dir_entry_line_into, write_hex_dump_rows_into,
    write_omitted_footer_into, write_pci_device_line_into, write_ram_entry_line_into,
    write_script_outcome_body_into, write_script_outcome_display_into, write_usb_device_line_into,
    write_usb_endpoints_line_into, write_usb_interfaces_line_into,
};

use crate::acpi;
use crate::cpu;
use crate::cranscript;
use crate::ext4;
use crate::fat32;
use crate::forensics;
use crate::hda;
use crate::mem;
use crate::net;
use crate::ntfs;
use crate::nvme;
use crate::power::{self, PowerProfile};
use crate::ring0;
use crate::sandbox;
use crate::smp;
use crate::svm::{OpenHandoff, StorageGuest};
use crate::xhci;

const BUILTIN_TOOLS_ENTRIES: &[&str] = &[
    r#"{"description":"Route native apps and monitors by handle. Use list to discover handles, run IDs and surfaces. Open attaches a view. Start runs in the background. Close needs the current run and surface. Stop needs the current run. Metrics reports process scheduling for a handle and current run. Invoke requires the current run, surface and a listed control. Supply input for text. Refresh the surface after input.","name":"application","parameters":{"properties":{"action":{"enum":["list","open","start","close","stop","invoke","metrics"],"type":"string"},"handle":{"type":"integer"},"run":{"type":"integer"},"surface":{"type":"integer"},"control":{"type":"string"},"input":{"type":"string"}},"required":["action"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Build native Rust controls. For an editable text field start the source with @field 2 then a newline. Each button returns &str from state or input. Example: @field 2\nApply: input\nRevert: state. Pass input for a programmatic press. For a stopwatch, timer or counter use the following format. build creates or replaces all buttons. append adds only new buttons to the same name. Both open the window and retain state. Source has 1 to 4 lines, each Label: Rust statements. Use real newlines and short labels. Mutable variables are running (bool), ms (u64 elapsed time automatically advancing when running), count (u64). Example: Add: count+=1;\nReset: running=false; ms=0; count=0; The Reset button must clear all three fields. Only set counter when adding a counter button. It labels count, e.g. Laps. Optional backend for build/append: auto (default), linux_guest, or native_process. Use save(name) to persist the source, executable, undo and data in the launcher across boots. Use list to find the name. Unpin keeps a temporary copy. Never simulate clicks unless asked.","name":"rust_app","parameters":{"properties":{"action":{"enum":["build","append","query","list","press","close","open","undo","save","unpin","remove"],"type":"string"},"backend":{"enum":["auto","linux_guest","native_process"],"type":"string"},"name":{"type":"string"},"source":{"type":"string"},"button":{"type":"string"},"input":{"type":"string"},"counter":{"type":"string"}},"required":["action"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Generate a background telemetry task. sources reports sensor availability. run(id,source) starts or revises it. The source gpu_c 1000 60 1 line keeps one minute at one sample per second. The fields are sensor (cpu_c|gpu_c|cpu_mhz|cpu_w|cpu_fan_pct|gpu_fan_pct), period ms 250..60000, count 2..600, moving average width 1..count, line|bars. Use width 1 for raw readings unless the user asks for smoothing. Use the current result for smoothing. Only plotted_average is smoothed. The latest reading and peak are always raw, even on a bar graph. The window holds valid readings and gaps. The readings count since start can exceed the window. Use list to find existing ids. Use open for a graph. Query returns latest and peak. pin saves the definition for manual start on reboot.","name":"task","parameters":{"properties":{"action":{"enum":["sources","run","start","query","list","open","close","undo","pin","unpin","stop","remove"],"type":"string"},"id":{"type":"string"},"source":{"type":"string"}},"required":["action"],"type":"object"},"type":"function"}"#,
    r#"{"description":"List firmware ACPI tables (including DSDT and indexed SSDTs) with checksum audit, or hex-dump up to 2 KiB of a named 4-character table (sig, optional index for repeated SSDTs, optional byte offset).","name":"acpi_tables","parameters":{"properties":{"index":{"type":"integer"},"offset":{"type":"integer"},"sig":{"type":"string"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Play polyphonic chords, drums (K/S/H/P/T), and melodies on Intel HDA speakers or freq+ms+wave.","name":"audio_play","parameters":{"properties":{"freq":{"type":"number"},"melody":{"type":"string"},"ms":{"type":"integer"},"wave":{"type":"string"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Manage kernel updates and inspect crash logs. Actions include status and last_crash. arm_last stages a candidate with tries=1..5 and requires build_id and artifact matching kernel_output. promote saves the current healthy trial as Stable. clear requests Recovery A.","name":"boot_slots","parameters":{"properties":{"action":{"type":"string"},"artifact":{"type":"string"},"build_id":{"type":"integer"},"tries":{"type":"integer"}},"required":["action"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Evaluate math (+,-,*,/,%,^,**,sqrt,abs,sin,cos,tan,ln,log10,exp,floor,ceil,pi,e,0x,0b).","name":"calc","parameters":{"properties":{"expr":{"type":"string"}},"required":["expr"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Build general Cranpose GUI apps. Use rust_app for stopwatches and timers. Use compose_app studio (action: docs, run(name,code), check(code), undo(name), query(name), list, open(name), remove(name), spawn(name,title?), invoke(control,instance?,surface?,input?), actions, invoke_action(action_id)).","name":"compose_app","parameters":{"properties":{"action":{"type":"string"},"action_id":{"type":"integer"},"code":{"type":"string"},"control":{"type":"string"},"input":{"type":"string"},"instance":{"type":"integer"},"name":{"type":"string"},"surface":{"type":"integer"},"title":{"type":"string"}},"required":["action"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Structured autonomous development loop API (Stage 5) with kernel-issued SHA-256 hash-chained receipts and user-authorized autonomy policy. op: hardware.inspect, source.search (query, optional snapshot_id/limit), source.patch (files map, optional parent_id), build.submit (snapshot_id or source_sha256, optional backend/layout/kernel_output), build.status (build_id), test.run (build_id or elf or test_id, optional kind: worker|kernel_guest), driver.trial (manifest fields), driver.install (name), kernel.trial (build_id+artifact), kernel.promote, rollback (target: driver|kernel, name).","name":"dev","parameters":{"properties":{"args":{"type":"array"},"artifact":{"type":"string"},"artifact_sha256":{"type":"string"},"backend":{"type":"string"},"build_id":{"type":"integer"},"capabilities":{"type":"array"},"device":{"type":"object"},"dma_budget_bytes":{"type":"integer"},"elf":{"type":"string"},"files":{"type":"object"},"kernel_output":{"type":"string"},"kind":{"type":"string"},"launch_mode":{"type":"string"},"layout":{"type":"string"},"limit":{"type":"integer"},"name":{"type":"string"},"op":{"enum":["hardware.inspect","source.search","source.patch","build.submit","build.status","test.run","driver.trial","driver.install","kernel.trial","kernel.promote","rollback"],"type":"string"},"parent_id":{"type":"integer"},"query":{"type":"string"},"revision":{"type":"integer"},"snapshot_id":{"type":"integer"},"source_sha256":{"type":"string"},"target":{"type":"string"},"test_id":{"type":"integer"},"tries":{"type":"integer"}},"required":["op"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Manage isolated capability-based Ring-3 native drivers (Stage 4: sim, usb_hid, usb_interface control/bulk, pci). action: status (default, lists sim_devices, usb_hid_devices, usb_interface_devices, installed), receipts, trial (name, device, capabilities, elf or build_id+artifact, optional revision/args/fault_rounds/source_sha256), job_status (id), cancel (id), install (name), rollback (name), uninstall (name), fault (device_id, fault_action, mode). Kernel enforces IOMMU isolation for PCI DMA and requires a passing kernel trial receipt before installation.","name":"driver","parameters":{"properties":{"action":{"enum":["status","receipts","trial","job_status","cancel","install","rollback","uninstall","fault"],"type":"string"},"args":{"type":"array"},"artifact":{"type":"string"},"build_id":{"type":"integer"},"capabilities":{"type":"array"},"device":{"type":"object"},"device_id":{"type":"integer"},"dma_budget_bytes":{"type":"integer"},"elf":{"type":"string"},"fault_action":{"type":"string"},"fault_rounds":{"type":"integer"},"id":{"type":"integer"},"mode":{"type":"string"},"name":{"type":"string"},"revision":{"type":"integer"},"rollback_revision":{"type":"integer"},"source_sha256":{"type":"string"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Inspect or safely repair files on the FAT32 EFI System Partition (auto .BAK backup on write; writes need F8 unlock) and list UEFI boot entries. action: list(path), read(path), write(path,content), boot_entries.","name":"esp_rescue","parameters":{"properties":{"action":{"type":"string"},"content":{"type":"string"},"path":{"type":"string"}},"required":["action"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Assemble and run x86_64 asm or hex in hardware Ring-3 W^X+NX sandbox (r8=64KiB scratch, r9=65536, 4 guard pages, preemptive timeout; always usable without F8 unlock).","name":"exec_sandbox","parameters":{"properties":{"a0":{"type":"integer"},"a1":{"type":"integer"},"a2":{"type":"integer"},"a3":{"type":"integer"},"code":{"type":"string"},"timeout_ms":{"type":"integer"}},"required":["code"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Assemble and run Ring-0 x86_64 asm or hex/byte list in JIT_CODE_ARENA with fault trapping (needs F8 unlock).","name":"exec_x86","parameters":{"properties":{"a0":{"type":"integer"},"a1":{"type":"integer"},"a2":{"type":"integer"},"a3":{"type":"integer"},"code":{"type":"string"}},"required":["code"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Discover extra built-in and custom saved tools (categories: hw, storage, net, web, zim, system, ui, vm, audio, boot, custom). Pass query, category, names (comma-separated for exact JSON schemas), or all=true. Any discovered tool can be called directly by name.","name":"find_tools","parameters":{"properties":{"all":{"type":"boolean"},"category":{"type":"string"},"names":{"type":"string"},"query":{"type":"string"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Read CMOS RTC UTC time and uptime.","name":"get_time","parameters":{"properties":{},"type":"object"},"type":"function"}"#,
    r#"{"description":"Inspect PCIe GPUs (BAR0/1/3, live NVIDIA PMC/THERM/VRAM/Falcon status, and SSD firmware blobs).","name":"gpu_info","parameters":{"properties":{},"type":"object"},"type":"function"}"#,
    r#"{"description":"Search filenames or full-text grep UTF-8 configs/logs under an ext4 directory (e.g. /etc, /var/log, /boot).","name":"grep_files","parameters":{"properties":{"mode":{"type":"string"},"path":{"type":"string"},"pattern":{"type":"string"}},"required":["path","pattern"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Audit CPU MCA crash banks, PCIe link/AER health, SMBIOS DIMM inventory, ACPI checksums, and optional multi-core DDR torture (memtest_mb=8..4096).","name":"hw_diag","parameters":{"properties":{"memtest_mb":{"type":"integer"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Query standard pci.ids or usb.ids databases from mounted storage by hex vendor/device/subsys or substring query (bus: pci or usb; optional vendor, device, subsys 'vvvv:dddd', query, limit).","name":"hw_lookup","parameters":{"properties":{"bus":{"type":"string"},"device":{"type":"string"},"limit":{"type":"integer"},"query":{"type":"string"},"subsys":{"type":"string"},"vendor":{"type":"string"}},"required":["bus"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Build or refresh the RAM-resident trigram and Okapi BM25 search index over an ext4 or Windows NTFS directory (e.g. /home, /etc, /ntfs0/Users).","name":"index_files","parameters":{"properties":{"max_files":{"type":"integer"},"max_mb":{"type":"integer"},"path":{"type":"string"}},"required":["path"],"type":"object"},"type":"function"}"#,
    r#"{"description":"List directory entries on mounted ext4 SSDs, NTFS (/ntfs0/...), exFAT/Ventoy USB (/exfat0/...), ISO 9660 (/iso0/...), or /ram workspace.","name":"list_files","parameters":{"properties":{"path":{"type":"string"}},"required":["path"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Raw bare-metal Ethernet tool (RTL8168/e1000). action: info, dhcp, dhcp_audit, ping(target), arp_scan, port_scan(target,ports), sniff(ms), pcap(ms), wol(target), http_get(target).","name":"net_diag","parameters":{"properties":{"action":{"type":"string"},"ms":{"type":"integer"},"ports":{"type":"string"},"target":{"type":"string"}},"required":["action"],"type":"object"},"type":"function"}"#,
    r#"{"description":"NVMe forensics across all SSDs. action: smart (default), error_log (Admin Page 0x01 failing LBAs), self_test_short, self_test_ext, self_test_log (Admin Page 0x06); optional ctrl index.","name":"nvme_smart","parameters":{"properties":{"action":{"type":"string"},"ctrl":{"type":"integer"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Open fullscreen Cranpose desktop-demo (tabs: counter, guide, controls-ui, shaders, shader-rect, liquid-ui, glass-tiles, glass-feed, music, room, xr, backrooms, explainer; Esc exits). Uses RTX 2070 GPU when no LLM fills VRAM.","name":"open_demo","parameters":{"properties":{"gpu":{"type":"boolean"},"tab":{"type":"string"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Live-modify OS settings: power_mode, temp_target(80..96), fan_cpu/fan_gpu(0=auto,35..255), prefill_cores, decode_cores, loopcd, accent_color, max_tokens.","name":"os_tune","parameters":{"properties":{"accent_color":{"type":"string"},"decode_cores":{"type":"integer"},"fan_cpu":{"type":"integer"},"fan_gpu":{"type":"integer"},"loopcd":{"type":"string"},"max_tokens":{"type":"integer"},"power_mode":{"type":"string"},"prefill_cores":{"type":"integer"},"temp_target":{"type":"integer"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"List PCI/PCIe devices with names resolved dynamically from installed pci.ids (all=true includes bridges), or inspect full BAR0..BAR5 and capability linked list for one device via bdf (e.g. '00:1f.0').","name":"pci_list","parameters":{"properties":{"all":{"type":"boolean"},"bdf":{"type":"string"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Read UTF-8 text lines from ext4 SSD, NTFS (/ntfs0/...), exFAT/Ventoy USB (/exfat0/...), ISO 9660 (/iso0/...), or /ram file.","name":"read_file","parameters":{"properties":{"max_lines":{"type":"integer"},"path":{"type":"string"},"start_line":{"type":"integer"}},"required":["path"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Register or remove a CranScript program as a persistent callable tool saved to /esp/CRANOS.DAT. Pass name+script (and description), or name+remove=true.","name":"register_tool","parameters":{"properties":{"description":{"type":"string"},"name":{"type":"string"},"remove":{"type":"boolean"},"script":{"type":"string"}},"required":["name"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Boot an on-demand disposable bare-metal AMD SVM Linux micro-VM (zero Linux runs at rest; 100% guest RAM reclaimed on exit). preset: wayland (CRANOSWL.CPO bridge demo), builder (CRANOSBL.CPO + slotb_builder.img offline rustc/Slot-B staging), or custom (kernel, initrd, blk, cmdline, mem_mib, max_exits).","name":"run_linux_vm","parameters":{"properties":{"blk":{"type":"string"},"cmdline":{"type":"string"},"gpu_passthrough":{"type":"boolean"},"initrd":{"type":"string"},"kernel":{"type":"string"},"max_exits":{"type":"integer"},"mem_mib":{"type":"integer"},"preset":{"type":"string"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Run CranScript (code or /ram path) with canvas, audio, ext4, Ring-0 PCI/MMIO/mem/IO/MSR/ACPI/DMA, raw xHCI USB, and ELF builtins. Pass arg='hw_docs' with no code for full hardware primitive signatures.","name":"run_script","parameters":{"properties":{"arg":{"type":"string"},"code":{"type":"string"},"path":{"type":"string"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Test and persist Ring-3 W^X ELF64 binaries compiled by vm_exec. action: list, run_last(a0..a3), install_last(name,a0,a1,expect_rax), run(name,a0,a1), remove(name). Specify build_id and artifact for multiple outputs.","name":"sandbox_elf","parameters":{"properties":{"a0":{"type":"integer"},"a1":{"type":"integer"},"a2":{"type":"integer"},"a3":{"type":"integer"},"action":{"type":"string"},"artifact":{"type":"string"},"build_id":{"type":"integer"},"expect_rax":{"type":"integer"},"name":{"type":"string"}},"required":["action"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Query the RAM-resident NVMe search index built by index_files. mode: bm25 (default ranked words) or substr (trigram exact substring).","name":"search_index","parameters":{"properties":{"limit":{"type":"integer"},"mode":{"type":"string"},"query":{"type":"string"}},"required":["query"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Read live CPU/GPU temps, fans, P-state, RAM/arena, NVMe, ESP, USB, HDA audio, Ethernet IP/API, Ring-0 lock, model info.","name":"sys_info","parameters":{"properties":{},"type":"object"},"type":"function"}"#,
    r#"{"description":"Read a character slice from a stored oversized tool result by handle id (id, optional offset, optional limit<=8192) without rerunning the tool.","name":"tool_result","parameters":{"properties":{"id":{"type":"integer"},"limit":{"type":"integer"},"offset":{"type":"integer"}},"required":["id"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Run a full non-destructive bare-metal triage sweep (NVMe SMART + Error Logs, CPU MCA, PCIe links/AER, SMBIOS DIMMs, ACPI, GPU, Network, UEFI Boot Entries).","name":"triage","parameters":{"properties":{},"type":"object"},"type":"function"}"#,
    r#"{"description":"List all USB devices detected across active xHCI root ports with VID:PID, class/subclass/protocol, interface descriptors, and endpoints resolved dynamically from usb.ids.","name":"usb_list","parameters":{"properties":{},"type":"object"},"type":"function"}"#,
    r#"{"description":"Inspect bare-metal USB ADB connection status (attached Android/Quest headset VID:PID, serial, composite NCM state, RSA key source, and session banner).","name":"adb_status","parameters":{"properties":{},"type":"object"},"type":"function"}"#,
    r#"{"description":"Run a native bare-metal USB ADB command on the attached Android/Quest device: pass cmd for `adb shell <cmd>`, or args for full CLI (`devices`, `logcat -t 80`, `push <src> <dst>`, `install <apk>`, `launch <pkg>`, `reboot`).","name":"adb_shell","parameters":{"properties":{"args":{"type":"string"},"cmd":{"type":"string"},"timeout_ms":{"type":"integer"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Run a workspace build or disposable Linux guest. action=run waits, start detaches, window opens an interactive Linux guest (omit cmd for Linux sketch pad). status/cancel/pin/unpin require build_id; pinned lists pinned builds; backends lists available build backends. Optional backend: auto (default), linux_guest, or native_process (cmd: 'build', 'build --exec', 'build --sandbox', or 'build --frozen SHA256 [--exec]' with no RAM inputs). inputs: newline-separated relative /ram paths (default non-app /ram files; empty string imports none). Returns build_id and /work/out files with size, kind, and SHA256. Declare kernel_output only for an explicit kernel build.","name":"vm_exec","parameters":{"properties":{"action":{"type":"string","enum":["run","start","window","status","cancel","pin","unpin","pinned","backends"]},"backend":{"type":"string","enum":["auto","linux_guest","native_process"]},"build_id":{"type":"integer"},"blk":{"type":"string"},"cmd":{"type":"string"},"disk_mib":{"type":"integer"},"initrd":{"type":"string"},"inputs":{"type":"string"},"kernel":{"type":"string"},"kernel_output":{"type":"string"},"max_exits":{"type":"integer"},"mem_mib":{"type":"integer"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Fetch an http:// or https:// URL over bare-metal TLS 1.3 (Mozilla root CA verified) and extract clean Markdown text.","name":"web_fetch","parameters":{"properties":{"max_chars":{"type":"integer"},"url":{"type":"string"}},"required":["url"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Search the live web over bare-metal TLS 1.3. engine: auto (default), ddg, wikipedia, github, or searxng.","name":"web_search","parameters":{"properties":{"engine":{"type":"string"},"limit":{"type":"integer"},"query":{"type":"string"}},"required":["query"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Manage bare-metal Wi-Fi interface (Intel AX200). action: status (default), scan, connect (ssid with saved=true or open=true; WPA2 passphrases are entered via the masked Network Settings UI or POST /wifi/connect, never in LLM transcripts), disconnect, forget (ssid). Strictly redacted; never returns passphrases or keys.","name":"wifi","parameters":{"properties":{"action":{"type":"string","enum":["status","scan","connect","disconnect","forget"]},"auto_connect":{"type":"boolean"},"open":{"type":"boolean"},"save":{"type":"boolean"},"saved":{"type":"boolean"},"ssid":{"type":"string"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Create, overwrite, or append to a text/script/Rust file in /ram workspace (e.g. /ram/src/main.rs).","name":"write_file","parameters":{"properties":{"append":{"type":"boolean"},"content":{"type":"string"},"path":{"type":"string"}},"required":["path","content"],"type":"object"},"type":"function"}"#,
    r#"{"description":"List all offline Kiwix .zim archives discovered on mounted NVMe/SATA ext4 and NTFS disks.","name":"zim_list","parameters":{"properties":{"rescan":{"type":"boolean"}},"type":"object"},"type":"function"}"#,
    r#"{"description":"Read an article from an offline Kiwix .zim archive as clean Markdown (supports offset pagination, Zstd and XZ/LZMA2 decompression).","name":"zim_read","parameters":{"properties":{"archive":{"type":"string"},"max_chars":{"type":"integer"},"offset":{"type":"integer"},"path":{"type":"string"}},"required":["archive","path"],"type":"object"},"type":"function"}"#,
    r#"{"description":"Search offline Kiwix .zim archives (Wikipedia, StackOverflow, ArchWiki, medicine, math, etc.) via embedded Xapian Glass B-tree or title binary search. archive: name/substring like 'wikipedia', 'stackoverflow', 'archlinux', or 'all'. mode: auto (default), fulltext, or prefix.","name":"zim_search","parameters":{"properties":{"archive":{"type":"string"},"limit":{"type":"integer"},"mode":{"type":"string"},"query":{"type":"string"}},"required":["query"],"type":"object"},"type":"function"}"#,
];

const CORE_TOOL_NAMES: &[&str] = &[
    "compose_app",
    "rust_app",
    "task",
    "find_tools",
    "list_files",
    "read_file",
    "register_tool",
    "run_script",
    "sandbox_elf",
    "tool_result",
    "vm_exec",
    "write_file",
];

fn tool_category(name: &str) -> &'static str {
    match name {
        "acpi_tables" | "adb_shell" | "adb_status" | "driver" | "exec_x86" | "gpu_info"
        | "hw_diag" | "hw_lookup" | "nvme_smart" | "pci_list" | "triage" | "usb_list" => "hw",
        "grep_files" | "index_files" | "list_files" | "read_file" | "search_index"
        | "write_file" => "storage",
        "net_diag" => "net",
        "web_fetch" | "web_search" => "web",
        "zim_list" | "zim_read" | "zim_search" => "zim",
        "calc" | "dev" | "exec_sandbox" | "find_tools" | "get_time" | "os_tune"
        | "register_tool" | "run_script" | "sandbox_elf" | "sys_info" | "tool_result" => "system",
        "application" | "compose_app" | "rust_app" | "task" | "open_demo" => "ui",
        "run_linux_vm" | "vm_exec" => "vm",
        "audio_play" => "audio",
        "boot_slots" | "esp_rescue" => "boot",
        _ => "custom",
    }
}

fn all_tool_entries() -> Vec<(Cow<'static, str>, &'static str, Cow<'static, str>)> {
    let custom = cranscript::custom_tools();
    let mut entries: Vec<(Cow<'static, str>, &'static str, Cow<'static, str>)> =
        Vec::with_capacity(BUILTIN_TOOLS_ENTRIES.len() + custom.len());
    for &raw in BUILTIN_TOOLS_ENTRIES {
        let name = extract_json_str_cow(raw, "name").unwrap_or(Cow::Borrowed(""));
        let cat = tool_category(&name);
        entries.push((name, cat, Cow::Borrowed(raw)));
    }
    for ct in custom {
        let mut json = String::with_capacity(ct.description.len() + ct.name.len() + 128);
        write_custom_tool_schema_into(&mut json, &ct.name, &ct.description);
        entries.push((Cow::Owned(ct.name), "custom", Cow::Owned(json)));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries
}

fn join_tool_json_refs<'a>(items: impl ExactSizeIterator<Item = &'a str> + Clone) -> String {
    let cap: usize = items.clone().map(|s| s.len() + 1).sum::<usize>() + 2;
    let mut out = String::with_capacity(cap);
    append_raw_json_array_into(&mut out, items);
    out
}

/// Builds the full compact tool JSON array, merging built-ins and custom tools.
pub fn build_tools_declare_json() -> String {
    let entries = all_tool_entries();
    join_tool_json_refs(entries.iter().map(|(_, _, js)| js.as_ref()))
}

/// Builds the minimal core tool JSON array injected into LLM chat prompts by default.
pub fn build_core_tools_declare_json() -> String {
    let mut core = [("", ""); CORE_TOOL_NAMES.len()];
    let mut core_len = 0usize;
    for &raw in BUILTIN_TOOLS_ENTRIES {
        if let Some(Cow::Borrowed(name)) = extract_json_str_cow(raw, "name")
            && CORE_TOOL_NAMES.contains(&name)
            && core_len < core.len()
        {
            core[core_len] = (name, raw);
            core_len += 1;
        }
    }
    let slice = &mut core[..core_len];
    slice.sort_by(|a, b| a.0.cmp(b.0));
    join_tool_json_refs(slice.iter().map(|(_, js)| *js))
}

pub struct ToolContext<'a> {
    pub model_name: &'a str,
    pub model_size_mib: u64,
    pub kv_pos: usize,
    pub max_seq_len: usize,
    pub is_looped: bool,
    pub loopcd_label: &'static str,
    pub prefill_cores: usize,
    pub decode_cores: usize,
    pub caller: cranos_runtime::dev_loop::DevCaller,
}

pub struct PendingInvocation(Option<InvocationTicket>);

impl PendingInvocation {
    fn take(&mut self) -> Option<InvocationTicket> {
        self.0.take()
    }
}

impl Drop for PendingInvocation {
    fn drop(&mut self) {
        if let Some(ticket) = self.0.take() {
            let _ = completion_hub().cancel_invocation(ticket);
        }
    }
}

pub struct BuildReceipt {
    pub inner: crate::build_job::Receipt<(String, String)>,
    tool: &'static str,
    invocation: Option<PendingInvocation>,
}

impl BuildReceipt {
    pub fn attach_invocation(&mut self, inv: PendingInvocation) {
        self.invocation = Some(inv);
    }
}
type BuildSlot = crate::build_job::Slot<(String, String)>;
// Interactive application slots leave space for a compiler and GPU service.
// Compiler IDs and application instance IDs have independent namespaces.
pub const APP_SLOTS: usize = cranos_runtime::guest_memory::SLOTS - 2 - sticks::OPEN;
struct GuestJobs {
    build: BuildSlot,
    apps: [crate::build_job::Slot<()>; APP_SLOTS],
    picker: cranos_runtime::guest::TurnPicker,
}
static GUESTS: std::sync::Mutex<GuestJobs> = std::sync::Mutex::new(GuestJobs {
    build: BuildSlot::new(),
    apps: [const { crate::build_job::Slot::new() }; APP_SLOTS],
    picker: cranos_runtime::guest::TurnPicker::new(),
});
// Independent lock (ordered strictly below GUESTS) so an app future can spawn the on-demand
// GPU-service micro-VM during its poll slice without deadlocking `GUESTS`.
static GPU_SERVICE_SLOT: std::sync::Mutex<crate::build_job::Slot<()>> =
    std::sync::Mutex::new(crate::build_job::Slot::new());
static STORAGE_SERVICE_SLOTS: [std::sync::Mutex<crate::build_job::Slot<()>>; 1 + sticks::OPEN] =
    [const { std::sync::Mutex::new(crate::build_job::Slot::new()) }; 1 + sticks::OPEN];

fn guests() -> std::sync::MutexGuard<'static, GuestJobs> {
    GUESTS.lock().unwrap_or_else(|e| e.into_inner())
}

fn free_slot(jobs: &mut GuestJobs) -> Result<&mut crate::build_job::Slot<()>, &'static str> {
    crate::session_end::may_start()?;
    empty_slot(jobs)
}

fn empty_slot(jobs: &mut GuestJobs) -> Result<&mut crate::build_job::Slot<()>, &'static str> {
    jobs.apps
        .iter_mut()
        .find(|s| !s.busy())
        .ok_or(cranos_runtime::guest_room::TOO_MANY)
}

/// So many programs can start now.
pub fn free_places() -> usize {
    guests().apps.iter().filter(|slot| !slot.busy()).count()
}

/// Returns true while the compiler works for the desktop.
pub fn is_building() -> bool {
    guests().build.busy()
}

pub fn stop_build() {
    let mut guests = guests();
    if let Some(id) = guests.build.running_id() {
        guests.build.cancel(id, || cancelled(id));
    }
}

/// Ends the guests that prepare an image in the background. They hold nothing for the person.
pub fn stop_background_guests() {
    let mut shown = [0u64; APP_SLOTS];
    let mut shown_len = 0usize;
    for g in crate::live_window::running() {
        if shown_len < shown.len() {
            shown[shown_len] = g.id.instance;
            shown_len += 1;
        }
    }
    let shown = &shown[..shown_len];
    for slot in &mut guests().apps {
        // [`crate::prepare`] ends its guest in order.
        if let Some(id) = slot
            .running_id()
            .filter(|id| !shown.contains(id) && !crate::live_window::is_hidden_instance(*id))
        {
            slot.cancel(id, || ());
        }
    }
}

fn gpu_service_slot() -> std::sync::MutexGuard<'static, crate::build_job::Slot<()>> {
    GPU_SERVICE_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

fn storage_service_slot(
    index: usize,
) -> std::sync::MutexGuard<'static, crate::build_job::Slot<()>> {
    STORAGE_SERVICE_SLOTS[index]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Returns `true` while the isolated `storage-service` VM job slot is active.
pub fn is_storage_service_running() -> bool {
    storage_service_slot(0).busy()
}

/// Spawns the single isolated multi-FS `storage-service` micro-VM on the shared AP pool.
pub fn start_storage_service_vm() -> Result<(), String> {
    if storage_service_slot(0).busy() {
        return Ok(());
    }
    start_storage_guest(0, async {
        if let Err(err) = crate::svm::run_storage_service_vm(StorageGuest::Computer).await {
            crate::kprintln!("[storage-service] failed: {err}");
        }
    })
}

/// Starts the service at this place for the USB disk with this number. `crate::sticks::ended` gets
/// the end of the service.
pub fn start_stick_service(place: usize, number: usize) -> Result<(), String> {
    start_storage_guest(1 + place, async move {
        let result =
            crate::svm::run_storage_service_vm(StorageGuest::Stick { place, number }).await;
        if let Err(why) = &result {
            crate::kprintln!("[storage-service] no service for usb disk {number}: {why}");
        }
        let not_started = |why: String| {
            End::NotStarted(cranos_runtime::user_message::stick_not_opened(&why).into())
        };
        crate::sticks::ended(place, result.map_or_else(not_started, |()| End::Ran));
    })
}

fn start_storage_guest(
    index: usize,
    work: impl Future<Output = ()> + Send + 'static,
) -> Result<(), String> {
    crate::session_end::may_use_disks()?;
    let mut slot = storage_service_slot(index);
    let id = cranos_runtime::lifecycle::allocate_id();
    slot.start(|| (id, work)).map(|_| ()).map_err(String::from)
}

/// Advances the GPU-service micro-VM by one scheduler step when a host RPC waits on BSP.
pub fn tick_gpu_service_once() {
    if !crate::gpu_bridge::is_service_dedicated_ap() || crate::svm::gpu_service_ap_needs_bsp_tick()
    {
        let mut gpu = gpu_service_slot();
        if gpu.busy() {
            gpu.tick(cpu::now_nanos);
        }
    }
}

static GPU_SERVICE_SLOT_BUSY: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Returns `true` while the GPU-service VM task slot is still running or finishing FLR teardown.
#[inline]
pub fn is_gpu_service_slot_busy() -> bool {
    GPU_SERVICE_SLOT_BUSY.load(core::sync::atomic::Ordering::Acquire)
}

/// Spawns the single on-demand Linux GPU-service micro-VM in the reserved 4th arena slot.
pub fn start_gpu_service_vm(instance_id: u64) -> Result<(), String> {
    struct SlotBusyGuard;
    impl Drop for SlotBusyGuard {
        fn drop(&mut self) {
            GPU_SERVICE_SLOT_BUSY.store(false, core::sync::atomic::Ordering::Release);
        }
    }

    let mut slot = gpu_service_slot();
    if slot.busy() || GPU_SERVICE_SLOT_BUSY.load(core::sync::atomic::Ordering::Acquire) {
        return Err(String::from(
            "GPU-service VM slot is still finishing teardown",
        ));
    }
    GPU_SERVICE_SLOT_BUSY.store(true, core::sync::atomic::Ordering::Release);
    let id = cranos_runtime::lifecycle::allocate_id();
    let res = slot
        .start(|| {
            (id, async move {
                let _busy_guard = SlotBusyGuard;
                let res = crate::svm::run_gpu_service_vm(instance_id).await;
                crate::gpu_bridge::notify_service_vm_exited_for(instance_id, res.err());
            })
        })
        .map(|_| ())
        .map_err(String::from);
    if res.is_err() {
        GPU_SERVICE_SLOT_BUSY.store(false, core::sync::atomic::Ordering::Release);
    }
    res
}

// Poll one runnable job per desktop pass. An idle X11 client cannot suppress
// a compiler or another app. Every guest restores the host before yielding.
pub fn poll_guest() -> bool {
    use cranos_runtime::guest::{SlotState, Turn};

    crate::gpu_bridge::poll_waiting_fences();
    let dedicated_ap = crate::gpu_bridge::is_service_dedicated_ap();
    let mut serviced_ap_bsp = false;
    if dedicated_ap || crate::gpu_bridge::is_direct_gpu_active() {
        crate::gpu_bridge::drain_pending_fb_updates();
    }
    if dedicated_ap {
        if crate::svm::gpu_service_ap_needs_bsp_tick() {
            let mut gpu = gpu_service_slot();
            if gpu.busy() {
                gpu.tick(cpu::now_nanos);
                serviced_ap_bsp = true;
            }
        } else if !crate::gpu_bridge::is_service_ready() {
            serviced_ap_bsp = true;
        }
    }
    for (index, service) in crate::storage_bridge::services().iter().enumerate() {
        let mut storage = storage_service_slot(index);
        if storage.busy() && service.needs_poll() {
            storage.tick(cpu::now_nanos);
            serviced_ap_bsp = true;
        }
    }
    let (pending_smp, pending_count) = crate::svm_smp::smp_app_pending_instances();
    if pending_count > 0 {
        let mut jobs = guests();
        for &smp_id in &pending_smp[..pending_count] {
            for slot in jobs.apps.iter_mut() {
                if slot.running_id() == Some(smp_id) {
                    slot.tick(cpu::now_nanos);
                    serviced_ap_bsp = true;
                    break;
                }
            }
        }
    }
    let slot_ids = {
        let jobs = guests();
        let mut ids = [None; APP_SLOTS + 1];
        for (i, slot) in jobs.apps.iter().enumerate() {
            ids[i] = slot.running_id();
        }
        ids[APP_SLOTS] = jobs.build.running_id();
        ids
    };
    let mut slot_states = [SlotState::Idle; APP_SLOTS + 1];
    for (i, id) in slot_ids.into_iter().enumerate() {
        let Some(id) = id else { continue };
        let app = i < APP_SLOTS;
        if crate::live_window::sleeping(id, app) {
            continue;
        }
        slot_states[i] = if app && crate::gpu_bridge::guest_has_ready_reply_for_instance(id) {
            SlotState::GpuReplyReady
        } else {
            SlotState::Runnable
        };
    }
    let gpu_busy = gpu_service_slot().busy() && !dedicated_ap;
    let service_needs_poll = gpu_busy && crate::gpu_bridge::service_needs_poll();
    let service_has_urgent_tx = gpu_busy && crate::gpu_bridge::has_urgent_service_work();
    let turn = guests().picker.pick(
        gpu_busy,
        service_needs_poll,
        service_has_urgent_tx,
        &slot_states,
    );
    match turn {
        Some(Turn::GpuService) => {
            let mut gpu = gpu_service_slot();
            if gpu.busy() {
                gpu.tick(cpu::now_nanos);
                return true;
            }
            serviced_ap_bsp
        }
        Some(Turn::Guest(i)) => {
            let mut jobs = guests();
            if i < APP_SLOTS {
                let slot = &mut jobs.apps[i];
                slot.tick(cpu::now_nanos);
                // Only cancel a suspended guest. The regular slot drop releases
                // its NPT before the lease confirms any outstanding revocations.
                if let Some(id) = slot.running_id()
                    && let Some(hit) = crate::gpu_bridge::pending_cancel_probe(id)
                    && slot.cancel(id, || ())
                {
                    crate::gpu_bridge::record_probe_cancel(hit);
                }
            } else {
                jobs.build.tick(cpu::now_nanos);
            }
            true
        }
        None => serviced_ap_bsp,
    }
}

pub fn cancel_build(id: u64) {
    guests().build.cancel(id, || cancelled(id));
}

pub fn close_guest(id: u64, application: bool) {
    if application {
        for slot in &mut guests().apps {
            if slot.cancel(id, || ()) {
                break;
            }
        }
    } else {
        cancel_build(id);
    }
}

fn cancelled(id: u64) -> (String, String) {
    format_vm_exec_cancelled(id, mem::vm_arena_used_bytes())
}

static TOOL_COMPLETION_HUB: std::sync::Mutex<ToolCompletionHub> =
    std::sync::Mutex::new(ToolCompletionHub::new());

fn completion_hub() -> std::sync::MutexGuard<'static, ToolCompletionHub> {
    TOOL_COMPLETION_HUB
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Reserves an invocation ticket before executing a tool so its completion effects cannot be
/// silently evicted or replayed.
pub fn try_begin_invocation() -> Result<PendingInvocation, HubError> {
    completion_hub()
        .try_begin_invocation()
        .map(|ticket| PendingInvocation(Some(ticket)))
}

/// Commits an executed tool outcome's authoritative UI/desktop effects once under `inv`.
pub fn commit_outcome(mut inv: PendingInvocation, outcome: &ToolOutcome) -> Result<(), HubError> {
    let Some(ticket) = inv.take() else {
        return Err(HubError::UnknownInvocation);
    };
    let mut effects = Vec::new();
    if outcome.power_changed {
        effects.push(ToolUiEffect::PowerChanged);
    }
    if let Some(lcd) = outcome.loopcd_changed {
        effects.push(ToolUiEffect::LoopCdChanged { label: lcd.label() });
    }
    if let Some((r, g, b)) = outcome.accent_rgb_changed {
        effects.push(ToolUiEffect::AccentRgbChanged([r, g, b]));
    }
    if let Some(mt) = outcome.max_tokens_changed {
        effects.push(ToolUiEffect::MaxTokensChanged(mt));
    }
    if let Some((tab, gpu)) = outcome.open_demo.clone() {
        effects.push(ToolUiEffect::OpenDemo { tab, gpu });
    }
    if outcome.open_compose_app {
        effects.push(ToolUiEffect::OpenComposeApp);
    }
    if outcome.canvas_dirty {
        effects.push(ToolUiEffect::CanvasDirty {
            interactive: outcome.interactive_canvas,
        });
    }
    completion_hub().commit(ticket, &outcome.resolved_name, effects)
}

/// Plans model-context continuation for a committed tool outcome, storing oversized outputs in
/// the bounded result-handle ring so the model can inspect slices via `tool_result`.
pub fn plan_model_continuation<F>(
    max_seq_len: usize,
    kv_len: usize,
    full_delta_len: usize,
    outcome: &ToolOutcome,
    encode_receipt_len: F,
) -> ContinuationAction
where
    F: FnOnce(&str) -> usize,
{
    let mut hub = completion_hub();
    plan_continuation(
        max_seq_len,
        kv_len,
        full_delta_len,
        hub.results_mut(),
        &outcome.resolved_name,
        &outcome.result_text,
        encode_receipt_len,
    )
}

/// Drains committed once-only tool completion events for the desktop event loop.
pub fn drain_completions() -> Vec<ToolCompletionEvent> {
    completion_hub().drain_events()
}

pub fn is_build_complete(receipt: &BuildReceipt) -> bool {
    receipt.inner.result().is_some()
}

pub fn take_completed_build(mut receipt: BuildReceipt) -> Option<(PendingInvocation, ToolOutcome)> {
    let (display, body) = receipt.inner.result()?;
    let outcome = ToolOutcome::plain(receipt.tool.into(), display.clone(), body.clone());
    let inv = receipt.invocation.take()?;
    Some((inv, outcome))
}

fn completed_build(
    tool: &'static str,
    inner: &crate::build_job::Receipt<(String, String)>,
) -> Option<ToolOutcome> {
    let (display, body) = inner.result()?;
    Some(ToolOutcome::plain(
        tool.into(),
        display.clone(),
        body.clone(),
    ))
}

pub struct ToolOutcome {
    pub wait_for_build: Option<BuildReceipt>,
    pub resolved_name: String,
    pub display_line: String,
    pub result_text: String,
    pub power_changed: bool,
    pub loopcd_changed: Option<LoopCdMode>,
    pub prefill_cores_changed: Option<usize>,
    pub decode_cores_changed: Option<usize>,
    pub accent_rgb_changed: Option<(u8, u8, u8)>,
    pub max_tokens_changed: Option<usize>,
    pub canvas_dirty: bool,
    pub interactive_canvas: bool,
    pub open_demo: Option<(Option<String>, bool)>,
    pub open_compose_app: bool,
}

impl ToolOutcome {
    pub(crate) fn plain(resolved: String, display_line: String, result_text: String) -> Self {
        Self {
            wait_for_build: None,
            resolved_name: resolved,
            display_line,
            result_text,
            power_changed: false,
            loopcd_changed: None,
            prefill_cores_changed: None,
            decode_cores_changed: None,
            accent_rgb_changed: None,
            max_tokens_changed: None,
            canvas_dirty: false,
            interactive_canvas: false,
            open_demo: None,
            open_compose_app: false,
        }
    }
}

fn extract_optional_str_field(json: &str, key: &str) -> Result<Option<String>, &'static str> {
    let mut out = String::new();
    let mut key_scratch = String::new();
    if parse_optional_json_str_field_into(json, key, &mut out, &mut key_scratch)? {
        Ok(Some(out))
    } else {
        Ok(None)
    }
}

pub(crate) fn selected_output(payload: &str, kernel: bool) -> Result<(String, Vec<u8>), String> {
    let id = extract_json_u64(payload, "build_id");
    let name = extract_json_str_cow(payload, "artifact");
    if (payload.contains("\"build_id\"") && id.is_none())
        || (payload.contains("\"artifact\"") && name.is_none())
    {
        return Err(String::from("invalid build_id or artifact"));
    }
    crate::build_service::build_output(id, name.as_deref(), kernel)
}

fn parse_build_backend(json: &str) -> Result<cranos_runtime::builder::BuildBackend, String> {
    let raw = extract_optional_str_field(json, "backend")
        .map_err(|_| String::from("invalid 'backend' parameter: expected string"))?;
    cranos_runtime::builder::BuildBackend::resolve(
        raw.as_deref(),
        crate::build_service::default_backend(),
    )
}

pub(crate) fn extract_json_str(json: &str, key: &str) -> Option<String> {
    extract_json_str_cow(json, key).map(Cow::into_owned)
}

pub(crate) fn extract_json_u64(json: &str, key: &str) -> Option<u64> {
    rt_extract_json_u64(json, key)
}

pub(crate) fn extract_json_usize(json: &str, key: &str) -> Option<usize> {
    rt_extract_json_usize(json, key)
}

pub(crate) fn extract_json_bool(json: &str, key: &str) -> Option<bool> {
    rt_extract_json_bool(json, key)
}

fn outcome_with_display(
    resolved: String,
    body: String,
    cap: usize,
    fill_display: impl FnOnce(&mut String),
) -> ToolOutcome {
    let mut display = String::with_capacity(cap);
    fill_display(&mut display);
    ToolOutcome::plain(resolved, display, body)
}

fn outcome_pair(
    resolved: String,
    display_cap: usize,
    body_cap: usize,
    fill: impl FnOnce(&mut String, &mut String),
) -> ToolOutcome {
    let mut display = String::with_capacity(display_cap);
    let mut body = String::with_capacity(body_cap);
    fill(&mut display, &mut body);
    ToolOutcome::plain(resolved, display, body)
}

fn outcome_bracket_err(resolved: String, tool: &str, err: &str) -> ToolOutcome {
    outcome_pair(
        resolved,
        tool.len() + err.len() + 16,
        err.len() + 8,
        |display, body| write_tool_bracket_err_into(display, body, tool, err),
    )
}

fn outcome_arg_bracket_err(resolved: String, tool: &str, arg: &str, err: &str) -> ToolOutcome {
    outcome_pair(
        resolved,
        tool.len() + arg.len() + err.len() + 20,
        err.len() + 8,
        |display, body| write_tool_arg_bracket_err_into(display, body, tool, arg, err),
    )
}

fn outcome_arg_status_err(resolved: String, tool: &str, arg: &str, err: &str) -> ToolOutcome {
    outcome_pair(
        resolved,
        tool.len() + arg.len() + 24,
        err.len() + 8,
        |display, body| write_tool_arg_status_err_into(display, body, tool, arg, err),
    )
}

fn outcome_arg_ok(resolved: String, tool: &str, arg: &str, body: String) -> ToolOutcome {
    outcome_with_display(resolved, body, tool.len() + arg.len() + 20, |display| {
        write_tool_arg_display_into(display, tool, arg, "ok");
    })
}

fn parse_accent_color(s: &str) -> Option<(u8, u8, u8)> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix('#').or_else(|| t.strip_prefix("0x"))
        && hex.len() == 6
    {
        let v = u32::from_str_radix(hex, 16).ok()?;
        return Some((
            ((v >> 16) & 0xFF) as u8,
            ((v >> 8) & 0xFF) as u8,
            (v & 0xFF) as u8,
        ));
    }
    if t.eq_ignore_ascii_case("cyan") || t.eq_ignore_ascii_case("blue") {
        Some((56, 189, 248))
    } else if t.eq_ignore_ascii_case("green") || t.eq_ignore_ascii_case("emerald") {
        Some((34, 197, 94))
    } else if t.eq_ignore_ascii_case("amber")
        || t.eq_ignore_ascii_case("gold")
        || t.eq_ignore_ascii_case("orange")
    {
        Some((251, 191, 36))
    } else if t.eq_ignore_ascii_case("rose")
        || t.eq_ignore_ascii_case("red")
        || t.eq_ignore_ascii_case("pink")
    {
        Some((244, 63, 94))
    } else if t.eq_ignore_ascii_case("violet") || t.eq_ignore_ascii_case("purple") {
        Some((167, 139, 250))
    } else {
        None
    }
}

struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<f64, &'static str> {
        let mut lhs = self.parse_term()?;
        while let Some(op) = self.peek() {
            match op {
                b'+' => {
                    self.pos += 1;
                    lhs += self.parse_term()?;
                }
                b'-' => {
                    self.pos += 1;
                    lhs -= self.parse_term()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, &'static str> {
        let mut lhs = self.parse_power()?;
        while let Some(op) = self.peek() {
            match op {
                b'*' => {
                    if self.bytes.get(self.pos + 1) == Some(&b'*') {
                        break;
                    }
                    self.pos += 1;
                    lhs *= self.parse_power()?;
                }
                b'/' => {
                    self.pos += 1;
                    let rhs = self.parse_power()?;
                    if rhs == 0.0 {
                        return Err("division by zero");
                    }
                    lhs /= rhs;
                }
                b'%' => {
                    self.pos += 1;
                    let rhs = self.parse_power()?;
                    if rhs == 0.0 {
                        return Err("modulo by zero");
                    }
                    lhs %= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_power(&mut self) -> Result<f64, &'static str> {
        let base = self.parse_unary()?;
        match self.peek() {
            Some(b'^') => {
                self.pos += 1;
                let exp = self.parse_power()?;
                Ok(libm::pow(base, exp))
            }
            Some(b'*') if self.bytes.get(self.pos + 1) == Some(&b'*') => {
                self.pos += 2;
                let exp = self.parse_power()?;
                Ok(libm::pow(base, exp))
            }
            _ => Ok(base),
        }
    }

    fn parse_unary(&mut self) -> Result<f64, &'static str> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'-') => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, &'static str> {
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let v = self.parse_expr()?;
                if self.peek() != Some(b')') {
                    return Err("unclosed parenthesis");
                }
                self.pos += 1;
                Ok(v)
            }
            Some(b) if b.is_ascii_alphabetic() => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_alphanumeric()
                        || self.bytes[self.pos] == b'_')
                {
                    self.pos += 1;
                }
                let ident = core::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid identifier")?;
                if self.peek() == Some(b'(') {
                    self.pos += 1;
                    let arg = self.parse_expr()?;
                    if self.peek() != Some(b')') {
                        return Err("unclosed function call");
                    }
                    self.pos += 1;
                    if ident.eq_ignore_ascii_case("sqrt") {
                        if arg < 0.0 {
                            return Err("sqrt of negative");
                        }
                        Ok(libm::sqrt(arg))
                    } else if ident.eq_ignore_ascii_case("abs") {
                        Ok(libm::fabs(arg))
                    } else if ident.eq_ignore_ascii_case("sin") {
                        Ok(libm::sin(arg))
                    } else if ident.eq_ignore_ascii_case("cos") {
                        Ok(libm::cos(arg))
                    } else if ident.eq_ignore_ascii_case("tan") {
                        Ok(libm::tan(arg))
                    } else if ident.eq_ignore_ascii_case("ln") || ident.eq_ignore_ascii_case("log")
                    {
                        if arg <= 0.0 {
                            return Err("log of non-positive");
                        }
                        Ok(libm::log(arg))
                    } else if ident.eq_ignore_ascii_case("log10") {
                        if arg <= 0.0 {
                            return Err("log10 of non-positive");
                        }
                        Ok(libm::log10(arg))
                    } else if ident.eq_ignore_ascii_case("log2") {
                        if arg <= 0.0 {
                            return Err("log2 of non-positive");
                        }
                        Ok(libm::log2(arg))
                    } else if ident.eq_ignore_ascii_case("exp") {
                        Ok(libm::exp(arg))
                    } else if ident.eq_ignore_ascii_case("floor") {
                        Ok(libm::floor(arg))
                    } else if ident.eq_ignore_ascii_case("ceil") {
                        Ok(libm::ceil(arg))
                    } else if ident.eq_ignore_ascii_case("round") {
                        Ok(libm::round(arg))
                    } else {
                        Err("unknown function")
                    }
                } else if ident.eq_ignore_ascii_case("pi") {
                    Ok(core::f64::consts::PI)
                } else if ident.eq_ignore_ascii_case("e") {
                    Ok(core::f64::consts::E)
                } else {
                    Err("unknown constant")
                }
            }
            Some(b'0')
                if matches!(
                    self.bytes.get(self.pos + 1),
                    Some(b'x' | b'X' | b'b' | b'B')
                ) =>
            {
                let prefix = self.bytes[self.pos + 1];
                let radix = if matches!(prefix, b'x' | b'X') { 16 } else { 2 };
                self.pos += 2;
                let start = self.pos;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    let ok = if radix == 16 {
                        c.is_ascii_hexdigit() || c == b'_'
                    } else {
                        c == b'0' || c == b'1' || c == b'_'
                    };
                    if ok {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let raw = core::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid base literal")?;
                if raw.bytes().all(|b| b == b'_') {
                    return Err("empty base literal");
                }
                let val = parse_underscored_u64_radix(raw, radix).ok_or("base literal overflow")?;
                Ok(val as f64)
            }
            Some(b) if b.is_ascii_digit() || b == b'.' => {
                let start = self.pos;
                let mut seen_dot = false;
                while self.pos < self.bytes.len() {
                    let c = self.bytes[self.pos];
                    if c.is_ascii_digit() {
                        self.pos += 1;
                    } else if c == b'.' && !seen_dot {
                        seen_dot = true;
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let slice = core::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid number")?;
                slice.parse::<f64>().map_err(|_| "bad float")
            }
            _ => Err("unexpected token"),
        }
    }
}

fn eval_arithmetic(expr: &str) -> Result<f64, &'static str> {
    let mut p = ExprParser::new(expr);
    let val = p.parse_expr()?;
    if p.peek().is_some() {
        return Err("trailing characters");
    }
    if !val.is_finite() {
        return Err("non-finite result");
    }
    Ok(val)
}

fn format_script_result(
    label: &str,
    res: Result<cranscript::ScriptRunResult, cranscript::ScriptRunError>,
) -> ToolOutcome {
    match res {
        Ok(r) => {
            let mut body = String::with_capacity(r.output.len() + r.return_val.len() + 72);
            write_script_outcome_body_into(
                &mut body,
                &r.output,
                &r.return_val,
                r.steps,
                r.elapsed_us,
                r.drew_canvas,
            );
            let mut display = String::with_capacity(label.len() + r.return_val.len() + 56);
            write_script_outcome_display_into(
                &mut display,
                label,
                &r.return_val,
                r.steps,
                r.elapsed_us,
                r.drew_canvas,
            );
            let mut out = ToolOutcome::plain(String::from(label), display, body);
            out.canvas_dirty = r.drew_canvas;
            out.interactive_canvas = r.interactive_canvas;
            out
        }
        Err(e) => {
            let mut out = outcome_bracket_err(String::from(label), label, &e.message);
            out.canvas_dirty = e.drew_canvas;
            out.interactive_canvas = e.interactive_canvas || e.drew_canvas;
            out
        }
    }
}

pub fn execute_tool(header_name: &str, json_payload: &str, ctx: &ToolContext<'_>) -> ToolOutcome {
    let resolved = if !header_name.trim().is_empty() {
        String::from(header_name.trim())
    } else {
        extract_json_str(json_payload, "name").unwrap_or_else(|| String::from("unknown"))
    };

    match resolved.as_str() {
        "triage" => {
            let report = forensics::triage_report();
            let len = report.len() as u64;
            outcome_with_display(resolved, report, 56, |display| {
                write_tool_u64_suffix_into(display, "triage", "full bare-metal sweep (", len, "B)");
            })
        }
        "esp_rescue" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("list"));
            let path = extract_json_str_cow(json_payload, "path").unwrap_or(Cow::Borrowed("/"));
            let res: Result<String, &'static str> = match parse_esp_rescue_action(&action) {
                Some(EspRescueAction::BootEntries) => Ok(forensics::uefi_boot_entries_report()),
                Some(EspRescueAction::List) => fat32::list_dir(&path).map(|items| {
                    let visible_count = items
                        .iter()
                        .filter(|(name, _, _)| !crate::wifi::is_restricted_secret_path(name))
                        .count();
                    let mut out = String::with_capacity(32 + path.len() + visible_count * 36);
                    out.push_str("ESP ");
                    out.push_str(&path);
                    out.push_str(" (");
                    push_u64_dec(&mut out, visible_count as u64);
                    out.push_str(" entries):\n");
                    for (name, is_dir, sz) in items {
                        if !crate::wifi::is_restricted_secret_path(&name) {
                            write_dir_entry_line_into(&mut out, &name, is_dir, sz as u64, false);
                        }
                    }
                    out
                }),
                Some(EspRescueAction::Read) => {
                    if crate::wifi::is_restricted_secret_path(&path) {
                        Err("access denied: reserved credential file")
                    } else {
                        fat32::read_file(&path, 65536).map(|b| {
                            String::from_utf8(b).unwrap_or_else(|e| {
                                String::from_utf8_lossy(e.as_bytes()).into_owned()
                            })
                        })
                    }
                }
                Some(EspRescueAction::Write) => {
                    if crate::wifi::is_restricted_secret_write_path(&path) {
                        Err("access denied: reserved credential file")
                    } else if !ring0::is_write_unlocked() {
                        Err(
                            "ESP write locked (press F8 to unlock Ring-0 writes, or use POST /esp/write with confirm:true)",
                        )
                    } else {
                        let content = extract_json_str_cow(json_payload, "content")
                            .unwrap_or(Cow::Borrowed(""));
                        fat32::write_file_safe(&path, content.as_bytes())
                    }
                }
                None => Err("unknown esp_rescue action (use list|read|write|boot_entries)"),
            };
            match res {
                Ok(out) => {
                    let len = out.len();
                    outcome_with_display(resolved, out, 36 + action.len(), |display| {
                        write_tool_arg_ok_len_into(display, "esp_rescue", &action, len);
                    })
                }
                Err(e) => outcome_pair(
                    resolved,
                    36 + action.len() + e.len(),
                    8 + e.len(),
                    |display, body| {
                        write_tool_arg_err_display_into(display, "esp_rescue", &action, e);
                        write_error_prefixed_into(body, e);
                    },
                ),
            }
        }
        "dev" => exec_dev_tool(json_payload),
        "driver" => exec_driver_tool(json_payload, ctx.caller),
        "wifi" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("status"));
            let res: Result<String, String> = match parse_wifi_tool_action(&action) {
                Some(WifiToolAction::Status) => Ok(crate::wifi::status_json()),
                Some(WifiToolAction::Scan) => {
                    crate::wifi::request_scan().map(|()| crate::wifi::status_json())
                }
                Some(WifiToolAction::Connect) => {
                    let ssid =
                        extract_json_str_cow(json_payload, "ssid").unwrap_or(Cow::Borrowed(""));
                    let saved = extract_json_bool(json_payload, "saved").unwrap_or(false);
                    let open = extract_json_bool(json_payload, "open").unwrap_or(false);
                    let save = extract_json_bool(json_payload, "save").unwrap_or(false);
                    let auto_connect =
                        extract_json_bool(json_payload, "auto_connect").unwrap_or(false);
                    let op = if extract_json_str_cow(json_payload, "passphrase").is_some() {
                        Err(String::from(
                            "WPA2 passphrases are not accepted via the LLM wifi tool to avoid retaining secrets in model transcripts; use System Settings -> Network & Wi-Fi or POST /wifi/connect",
                        ))
                    } else if saved {
                        crate::wifi::connect_saved(&ssid)
                    } else if open {
                        crate::wifi::connect_open(&ssid, save, auto_connect)
                    } else {
                        Err(String::from(
                            "specify saved=true or open=true for wifi tool connect (use System Settings UI or POST /wifi/connect for WPA2 passphrases)",
                        ))
                    };
                    op.map(|()| crate::wifi::status_json())
                }
                Some(WifiToolAction::Disconnect) => {
                    crate::wifi::disconnect().map(|()| crate::wifi::status_json())
                }
                Some(WifiToolAction::Forget) => {
                    let ssid =
                        extract_json_str_cow(json_payload, "ssid").unwrap_or(Cow::Borrowed(""));
                    crate::wifi::forget_profile(&ssid).map(|removed| {
                        let status = crate::wifi::status_json();
                        let mut out = String::with_capacity(28 + status.len());
                        out.push_str("{\"removed\":");
                        out.push_str(if removed { "true" } else { "false" });
                        out.push_str(",\"status\":");
                        out.push_str(&status);
                        out.push('}');
                        out
                    })
                }
                None => Err(String::from(
                    "unknown wifi action (use status|scan|connect|disconnect|forget)",
                )),
            };
            match res {
                Ok(out) => outcome_arg_ok(resolved, "wifi", &action, out),
                Err(e) => outcome_arg_status_err(resolved, "wifi", &action, &e),
            }
        }
        "nvme_smart" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("smart"));
            let ctrl = extract_json_usize(json_payload, "ctrl");
            match parse_nvme_smart_action(&action) {
                NvmeSmartAction::ErrorLog => {
                    let report = nvme::error_log_report(ctrl);
                    let len = report.len() as u64;
                    outcome_with_display(resolved, report, 48, |display| {
                        write_tool_arg_u64_suffix_into(
                            display,
                            "nvme_smart",
                            "error_log",
                            len,
                            "B",
                        );
                    })
                }
                NvmeSmartAction::SelfTestShort => {
                    let c = ctrl.unwrap_or(0);
                    match nvme::run_device_self_test(c, false) {
                        Ok(msg) => outcome_with_display(resolved, msg, 48, |display| {
                            write_nvme_selftest_display_into(display, false, c);
                        }),
                        Err(e) => outcome_bracket_err(resolved, "nvme_smart", e),
                    }
                }
                NvmeSmartAction::SelfTestExt => {
                    let c = ctrl.unwrap_or(0);
                    match nvme::run_device_self_test(c, true) {
                        Ok(msg) => outcome_with_display(resolved, msg, 48, |display| {
                            write_nvme_selftest_display_into(display, true, c);
                        }),
                        Err(e) => outcome_bracket_err(resolved, "nvme_smart", e),
                    }
                }
                NvmeSmartAction::SelfTestLog => {
                    let report = nvme::self_test_log_report(ctrl);
                    let len = report.len() as u64;
                    outcome_with_display(resolved, report, 52, |display| {
                        write_tool_arg_u64_suffix_into(
                            display,
                            "nvme_smart",
                            "self_test_log",
                            len,
                            "B",
                        );
                    })
                }
                NvmeSmartAction::Smart => {
                    let report = nvme::smart_and_gpt_report();
                    let disks = nvme::disk_count() as u64;
                    outcome_with_display(resolved, report, 48, |display| {
                        write_tool_u64_suffix_into(
                            display,
                            "nvme_smart",
                            "",
                            disks,
                            " NVMe disk(s) audited",
                        );
                    })
                }
            }
        }
        "hw_diag" => {
            let (mca_txt, _, _) = forensics::mca_report();
            let (pcie_txt, _) = forensics::pcie_audit_report();
            let smbios_txt = forensics::smbios_report();
            let acpi_txt = acpi::audit_tables_report();
            let mem_mb = extract_json_usize(json_payload, "memtest_mb").unwrap_or(0);
            let torture_txt = (mem_mb > 0).then(|| forensics::ram_torture_report(mem_mb));
            let extra_cap = torture_txt.as_ref().map_or(0, |s| 1 + s.len());
            let mut out = String::with_capacity(
                mca_txt.len() + pcie_txt.len() + smbios_txt.len() + acpi_txt.len() + 3 + extra_cap,
            );
            out.push_str(&mca_txt);
            out.push('\n');
            out.push_str(&pcie_txt);
            out.push('\n');
            out.push_str(&smbios_txt);
            out.push('\n');
            out.push_str(&acpi_txt);
            if let Some(t) = torture_txt {
                out.push('\n');
                out.push_str(&t);
            }
            let display = if mem_mb > 0 {
                let mut d = String::with_capacity(72);
                d.push_str("[tool hw_diag -> MCA+PCIe+SMBIOS+ACPI + ");
                push_u64_dec(&mut d, mem_mb as u64);
                d.push_str(" MiB DDR torture]");
                d
            } else {
                String::from("[tool hw_diag -> MCA + PCIe/AER + SMBIOS + ACPI audited]")
            };
            ToolOutcome::plain(resolved, display, out)
        }
        "grep_files" => {
            let raw_path = extract_json_str_cow(json_payload, "path").unwrap_or(Cow::Borrowed("/"));
            let pattern = extract_json_str_cow(json_payload, "pattern")
                .or_else(|| extract_json_str_cow(json_payload, "query"))
                .unwrap_or(Cow::Borrowed(""));
            let mode = extract_json_str_cow(json_payload, "mode").unwrap_or(Cow::Borrowed("grep"));
            let trimmed_raw = raw_path.trim();
            let mut norm_buf = String::new();
            let norm: &str = if trimmed_raw.is_empty() {
                "/"
            } else if trimmed_raw.starts_with('/') || trimmed_raw.starts_with("vol") {
                trimmed_raw
            } else {
                write_slash_prefixed_into(&mut norm_buf, trimmed_raw);
                &norm_buf
            };
            if mode.eq_ignore_ascii_case("files") || mode.eq_ignore_ascii_case("name") {
                match ext4::search_files(norm, &pattern, 40) {
                    Ok(hits) => {
                        let hit_count = hits.len();
                        let out = if hits.is_empty() {
                            let mut s = String::with_capacity(32 + pattern.len() + norm.len());
                            write_grep_no_matches_into(&mut s, &pattern, norm);
                            s
                        } else {
                            hits.join("\n")
                        };
                        outcome_with_display(
                            resolved,
                            out,
                            48 + pattern.len() + norm.len(),
                            |display| {
                                write_grep_hits_display_into(
                                    display, true, &pattern, norm, hit_count,
                                );
                            },
                        )
                    }
                    Err(e) => outcome_bracket_err(resolved, "grep_files", e),
                }
            } else {
                match ext4::grep_dir(norm, &pattern, 32) {
                    Ok(out) => {
                        let lines = out.lines().count().saturating_sub(1);
                        outcome_with_display(
                            resolved,
                            out,
                            48 + pattern.len() + norm.len(),
                            |display| {
                                write_grep_hits_display_into(display, false, &pattern, norm, lines);
                            },
                        )
                    }
                    Err(e) => outcome_bracket_err(resolved, "grep_files", e),
                }
            }
        }
        "net_diag" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("info"));
            let target = extract_json_str_cow(json_payload, "target")
                .or_else(|| extract_json_str_cow(json_payload, "host"))
                .or_else(|| extract_json_str_cow(json_payload, "url"))
                .unwrap_or(Cow::Borrowed(""));
            let res: Result<String, &'static str> = match parse_net_diag_action(&action) {
                Some(NetDiagAction::Info) => Ok(net::info_report()),
                Some(NetDiagAction::Dhcp) => net::run_dhcp_refresh(),
                Some(NetDiagAction::Ping) => {
                    let t = if target.is_empty() {
                        "1.1.1.1"
                    } else {
                        target.as_ref()
                    };
                    net::ping(t, 4)
                }
                Some(NetDiagAction::ArpScan) => net::arp_scan_lan(),
                Some(NetDiagAction::PortScan) => {
                    let ports_s =
                        extract_json_str_cow(json_payload, "ports").unwrap_or(Cow::Borrowed(""));
                    let mut stack = [0u16; 64];
                    let mut overflow = Vec::new();
                    let count = parse_port_scan_list(&ports_s, &mut stack, &mut overflow);
                    let ports: &[u16] = if overflow.is_empty() {
                        &stack[..count]
                    } else {
                        &overflow
                    };
                    if target.is_empty() {
                        Err("port_scan requires 'target' IP or host")
                    } else {
                        net::tcp_port_scan(&target, ports)
                    }
                }
                Some(NetDiagAction::Sniff) => {
                    let ms = extract_json_u64(json_payload, "ms").unwrap_or(1000);
                    net::sniff_wire(ms)
                }
                Some(NetDiagAction::Pcap) => {
                    let ms = extract_json_u64(json_payload, "ms").unwrap_or(1500);
                    net::capture_pcap(ms).map(|(bytes, count)| {
                        let mut out = String::with_capacity(64);
                        write_net_pcap_summary_into(&mut out, count, bytes.len(), ms);
                        out
                    })
                }
                Some(NetDiagAction::Wol) => {
                    if target.is_empty() {
                        Err("wol requires 'target' MAC address (aa:bb:cc:dd:ee:ff)")
                    } else {
                        net::send_wol(&target)
                    }
                }
                Some(NetDiagAction::DhcpAudit) => {
                    let ms = extract_json_u64(json_payload, "ms").unwrap_or(1500);
                    net::detect_dhcp_servers(ms)
                }
                Some(NetDiagAction::HttpGet) => {
                    if target.is_empty() {
                        Err("http_get requires 'target' (e.g. 'http://192.168.50.1/')")
                    } else {
                        net::http_get(&target)
                    }
                }
                None => Err(
                    "unknown net_diag action (use info|dhcp|dhcp_audit|ping|arp_scan|port_scan|sniff|pcap|wol|http_get)",
                ),
            };
            match res {
                Ok(out) => {
                    let len = out.len();
                    outcome_with_display(resolved, out, 36 + action.len(), |display| {
                        write_tool_arg_ok_len_into(display, "net_diag", &action, len);
                    })
                }
                Err(e) => outcome_arg_bracket_err(resolved, "net_diag", &action, e),
            }
        }
        "web_search" => {
            let query = extract_json_str_cow(json_payload, "query")
                .or_else(|| extract_json_str_cow(json_payload, "q"))
                .unwrap_or(Cow::Borrowed(""));
            let limit = extract_json_u64(json_payload, "limit").unwrap_or(5) as usize;
            let engine = extract_json_str_cow(json_payload, "engine");
            match crate::web::web_search(&query, limit, engine.as_deref()) {
                Ok((results, note)) => {
                    let txt = crate::web::format_results_text(&query, &note, &results);
                    outcome_with_display(resolved, txt, 48 + query.len() + note.len(), |display| {
                        write_web_search_display_into(display, &query, results.len(), &note)
                    })
                }
                Err(e) => outcome_pair(
                    resolved,
                    36 + query.len() + e.len(),
                    16 + e.len(),
                    |display, body| write_web_search_err_into(display, body, &query, &e),
                ),
            }
        }
        "web_fetch" => {
            let url = extract_json_str_cow(json_payload, "url").unwrap_or(Cow::Borrowed(""));
            let max_chars = extract_json_u64(json_payload, "max_chars").unwrap_or(6000) as usize;
            match crate::web::web_fetch_markdown(&url, max_chars) {
                Ok((status, final_url, body)) => outcome_pair(
                    resolved,
                    48 + final_url.len(),
                    32 + final_url.len() + body.len(),
                    |display, out_body| {
                        write_web_fetch_outcome_into(display, out_body, status, &final_url, &body);
                    },
                ),
                Err(e) => outcome_arg_bracket_err(resolved, "web_fetch", &url, &e),
            }
        }
        "index_files" => {
            let path = extract_json_str_cow(json_payload, "path").unwrap_or(Cow::Borrowed("/"));
            let max_files = extract_json_u64(json_payload, "max_files").unwrap_or(8000) as usize;
            let max_mb = extract_json_u64(json_payload, "max_mb").unwrap_or(128) as usize;
            match crate::search_index::build_index(&path, max_files, max_mb) {
                Ok(st) => outcome_pair(
                    resolved,
                    64 + st.root.len(),
                    128 + st.root.len(),
                    |display, summary| {
                        write_index_files_outcome_into(
                            display,
                            summary,
                            &IndexFilesSummaryView {
                                docs: st.docs,
                                bytes: st.bytes as u64,
                                trigrams: st.trigrams,
                                terms: st.terms,
                                skipped: st.skipped,
                                root: &st.root,
                                elapsed_ms: st.elapsed_ms,
                            },
                        );
                    },
                ),
                Err(e) => outcome_bracket_err(resolved, "index_files", &e),
            }
        }
        "search_index" => {
            let query = extract_json_str_cow(json_payload, "query")
                .or_else(|| extract_json_str_cow(json_payload, "q"))
                .unwrap_or(Cow::Borrowed(""));
            let mode = extract_json_str_cow(json_payload, "mode").unwrap_or(Cow::Borrowed("bm25"));
            let limit = extract_json_u64(json_payload, "limit").unwrap_or(10) as usize;
            match crate::search_index::query(&query, &mode, limit) {
                Ok((hits, us)) => {
                    let txt = crate::search_index::format_hits_text(&query, &mode, us, &hits);
                    outcome_with_display(resolved, txt, 56 + query.len() + mode.len(), |display| {
                        write_search_hits_display_into(
                            display,
                            "search_index",
                            &query,
                            &mode,
                            hits.len(),
                            us,
                        );
                    })
                }
                Err(e) => outcome_bracket_err(resolved, "search_index", &e),
            }
        }
        "zim_list" => {
            let rescan = extract_json_bool(json_payload, "rescan").unwrap_or(false);
            let list = crate::zim::discover(rescan);
            let count = list.len() as u64;
            let txt = crate::zim::format_catalog_text(&list);
            outcome_with_display(resolved, txt, 40, |display| {
                write_tool_u64_suffix_into(display, "zim_list", "", count, " archive(s)");
            })
        }
        "zim_search" => {
            let query = extract_json_str_cow(json_payload, "query")
                .or_else(|| extract_json_str_cow(json_payload, "q"))
                .unwrap_or(Cow::Borrowed(""));
            let archive = extract_json_str_cow(json_payload, "archive");
            let mode = extract_json_str_cow(json_payload, "mode");
            let limit = extract_json_u64(json_payload, "limit").unwrap_or(8) as usize;
            match crate::zim::search(&query, archive.as_deref(), mode.as_deref(), limit) {
                Ok((hits, arch_used, us)) => {
                    let txt = crate::zim::format_hits_text(&query, &arch_used, us, &hits);
                    outcome_with_display(
                        resolved,
                        txt,
                        56 + query.len() + arch_used.len(),
                        |display| {
                            write_search_hits_display_into(
                                display,
                                "zim_search",
                                &query,
                                &arch_used,
                                hits.len(),
                                us,
                            );
                        },
                    )
                }
                Err(e) => outcome_bracket_err(resolved, "zim_search", &e),
            }
        }
        "zim_read" => {
            let archive =
                extract_json_str_cow(json_payload, "archive").unwrap_or(Cow::Borrowed(""));
            let path = extract_json_str_cow(json_payload, "path").unwrap_or(Cow::Borrowed(""));
            let max_chars = extract_json_u64(json_payload, "max_chars").unwrap_or(4500) as usize;
            let offset = extract_json_u64(json_payload, "offset").unwrap_or(0) as usize;
            match crate::zim::read_article(&archive, &path, max_chars, offset, false) {
                Ok((art, us)) => outcome_pair(
                    resolved,
                    64 + art.archive.len() + art.path.len(),
                    128 + art.title.len() + art.content.len(),
                    |display, txt| {
                        write_zim_read_outcome_into(
                            display,
                            txt,
                            &ZimArticleJsonView {
                                archive: &art.archive,
                                path: &art.path,
                                title: &art.title,
                                mime: &art.mime,
                                total_chars: art.total_chars,
                                offset: art.offset,
                                content: &art.content,
                            },
                            us,
                        );
                    },
                ),
                Err(e) => outcome_bracket_err(resolved, "zim_read", &e),
            }
        }
        "find_tools" => {
            let entries = all_tool_entries();
            let names_raw =
                extract_json_str_cow(json_payload, "names").unwrap_or(Cow::Borrowed(""));
            let query_raw =
                extract_json_str_cow(json_payload, "query").unwrap_or(Cow::Borrowed(""));
            let cat_raw =
                extract_json_str_cow(json_payload, "category").unwrap_or(Cow::Borrowed(""));
            let mut want_stack = [""; 16];
            let mut want_overflow: Vec<&str> = Vec::new();
            let mut want_count = 0usize;
            for part in names_raw
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if want_count < want_stack.len() {
                    want_stack[want_count] = part;
                } else {
                    if want_count == want_stack.len() {
                        want_overflow.reserve(32);
                        want_overflow.extend_from_slice(&want_stack);
                    }
                    want_overflow.push(part);
                }
                want_count += 1;
            }
            let want_names: &[&str] = if want_overflow.is_empty() {
                &want_stack[..want_count]
            } else {
                &want_overflow
            };
            let query = query_raw.trim();
            let cat_filter = cat_raw.trim();

            if !want_names.is_empty() {
                let mut count = 0usize;
                let mut schemas_bytes = 0usize;
                for (n, _, js) in &entries {
                    if want_names.iter().any(|w| w.eq_ignore_ascii_case(n)) {
                        count += 1;
                        schemas_bytes += js.len() + 1;
                    }
                }
                let body = if count == 0 {
                    String::from("No matching tools found.")
                } else {
                    let mut s = String::with_capacity(64 + schemas_bytes);
                    s.push_str("Matched ");
                    push_u64_dec(&mut s, count as u64);
                    s.push_str(" tool schema(s) (call directly by name):\n");
                    let mut first = true;
                    for (n, _, js) in &entries {
                        if want_names.iter().any(|w| w.eq_ignore_ascii_case(n)) {
                            if !first {
                                s.push('\n');
                            }
                            first = false;
                            s.push_str(js);
                        }
                    }
                    s
                };
                let mut display = String::with_capacity(40);
                display.push_str("[tool find_tools -> ");
                push_u64_dec(&mut display, count as u64);
                display.push_str(" schema(s)]");
                ToolOutcome::plain(resolved, display, body)
            } else if !cat_filter.is_empty() && !cat_filter.eq_ignore_ascii_case("all") {
                let mut count = 0usize;
                let mut schemas_bytes = 0usize;
                for (_, c, js) in &entries {
                    if c.eq_ignore_ascii_case(cat_filter) {
                        count += 1;
                        schemas_bytes += js.len() + 1;
                    }
                }
                let push_lower = |dst: &mut String, src: &str| {
                    for b in src.bytes() {
                        dst.push(b.to_ascii_lowercase() as char);
                    }
                };
                let body = if count == 0 {
                    let mut msg = String::with_capacity(128 + cat_filter.len());
                    msg.push_str("No tools in category '");
                    push_lower(&mut msg, cat_filter);
                    msg.push_str("'. Categories: hw, storage, net, web, zim, system, ui, vm, audio, boot, custom.");
                    msg
                } else {
                    let mut s = String::with_capacity(64 + cat_filter.len() + schemas_bytes);
                    s.push_str("Category '");
                    push_lower(&mut s, cat_filter);
                    s.push_str("' (");
                    push_u64_dec(&mut s, count as u64);
                    s.push_str(" tool(s), call directly by name):\n");
                    let mut first = true;
                    for (_, c, js) in &entries {
                        if c.eq_ignore_ascii_case(cat_filter) {
                            if !first {
                                s.push('\n');
                            }
                            first = false;
                            s.push_str(js);
                        }
                    }
                    s
                };
                let mut display = String::with_capacity(32 + cat_filter.len());
                display.push_str("[tool find_tools(");
                push_lower(&mut display, cat_filter);
                display.push_str(") -> ");
                push_u64_dec(&mut display, count as u64);
                display.push(']');
                ToolOutcome::plain(resolved, display, body)
            } else if !query.is_empty() {
                let mut idx_stack = [0usize; 8];
                let mut count = 0usize;
                let mut schemas_bytes = 0usize;
                for (idx, (n, c, js)) in entries.iter().enumerate() {
                    if contains_ascii_case_insensitive(n, query)
                        || contains_ascii_case_insensitive(c, query)
                        || contains_ascii_case_insensitive(js, query)
                    {
                        idx_stack[count] = idx;
                        count += 1;
                        schemas_bytes += js.len() + 1;
                        if count == 8 {
                            break;
                        }
                    }
                }
                let body = if count == 0 {
                    let mut msg = String::with_capacity(96 + query_raw.len());
                    msg.push_str("No tools matching '");
                    msg.push_str(&query_raw);
                    msg.push_str("'. Call find_tools with all=true to list every category.");
                    msg
                } else {
                    let mut s = String::with_capacity(64 + query_raw.len() + schemas_bytes);
                    s.push_str("Top ");
                    push_u64_dec(&mut s, count as u64);
                    s.push_str(" tool schema(s) for '");
                    s.push_str(&query_raw);
                    s.push_str("' (call directly by name):\n");
                    for (i, &idx) in idx_stack[..count].iter().enumerate() {
                        if i > 0 {
                            s.push('\n');
                        }
                        s.push_str(entries[idx].2.as_ref());
                    }
                    s
                };
                let mut display = String::with_capacity(32 + query_raw.len());
                display.push_str("[tool find_tools('");
                display.push_str(&query_raw);
                display.push_str("') -> ");
                push_u64_dec(&mut display, count as u64);
                display.push(']');
                ToolOutcome::plain(resolved, display, body)
            } else {
                const CATS: &[&str] = &[
                    "hw", "storage", "net", "web", "zim", "system", "ui", "vm", "audio", "boot",
                    "custom",
                ];
                let total = entries.len();
                let mut out = String::with_capacity(1024);
                out.push_str("Available tools (");
                push_u64_dec(&mut out, total as u64);
                out.push_str(" total; ");
                push_u64_dec(&mut out, CORE_TOOL_NAMES.len() as u64);
                out.push_str(
                    " core loaded). Pass query, category, or names='a,b' for full JSON schemas:\n",
                );
                for &cat in CATS {
                    let mut any = false;
                    for (n, c, _) in &entries {
                        if *c != cat {
                            continue;
                        }
                        if !any {
                            out.push_str("  ");
                            out.push_str(cat);
                            out.push_str(": ");
                            any = true;
                        } else {
                            out.push_str(", ");
                        }
                        out.push_str(n);
                    }
                    if any {
                        out.push('\n');
                    }
                }
                outcome_with_display(resolved, out, 40, |display| {
                    write_tool_u64_suffix_into(display, "find_tools", "", total as u64, " listed");
                })
            }
        }
        "audio_play" => {
            let wave_s =
                extract_json_str_cow(json_payload, "wave").unwrap_or(Cow::Borrowed("sine"));
            let wave = hda::WaveKind::parse(&wave_s);
            if let Some(melody) =
                extract_json_str_cow(json_payload, "melody").filter(|m| !m.trim().is_empty())
            {
                match hda::play_melody(&melody, wave) {
                    Ok((n, ms)) => {
                        let sum = hda::summary_line();
                        outcome_pair(resolved, 56, 64 + sum.len(), |display, body| {
                            write_audio_melody_outcome_into(display, body, n, ms, &sum);
                        })
                    }
                    Err(e) => outcome_bracket_err(resolved, "audio_play", e),
                }
            } else {
                let freq = extract_json_str_cow(json_payload, "freq")
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(440.0);
                let ms = extract_json_usize(json_payload, "ms").unwrap_or(280) as u32;
                match hda::play_tone_blocking(freq, ms, wave) {
                    Ok(dur) => outcome_pair(resolved, 56, 56, |display, body| {
                        write_audio_tone_outcome_into(
                            display,
                            body,
                            freq as u32,
                            dur as u32,
                            &wave,
                        );
                    }),
                    Err(e) => outcome_bracket_err(resolved, "audio_play", e),
                }
            }
        }
        "sys_info" => {
            let pwr = power::snapshot();
            let mst = mem::stats();
            let sata = crate::ahci::summary_line();
            let esp = fat32::summary_line();
            let ntfs_sum = ntfs::summary_line();
            let hda_sum = hda::summary_line();
            let net_sum = net::summary_line();
            let sbox_sum = sandbox::summary_line();
            outcome_pair(resolved, 72, 1024, |display, result| {
                write_sys_info_into(
                    display,
                    result,
                    &SysInfoView {
                        physical_cores: smp::physical_cores(),
                        online_cores: smp::online_cores(),
                        prefill_cores: ctx.prefill_cores,
                        decode_cores: ctx.decode_cores,
                        profile_label: pwr.profile.label(),
                        target_temp_c: pwr.target_temp_c,
                        cpu_temp_c: pwr.temp_c.map(i16::from),
                        gpu_temp_c: pwr.gpu_temp_c.map(i16::from),
                        has_pstate: pwr.has_pstate,
                        pstate: pwr.pstate,
                        pstate_mhz: pwr.pstate_mhz,
                        boost_enabled: pwr.boost_enabled,
                        fan_duty: pwr.fan_duty,
                        gpu_fan_duty: pwr.gpu_fan_duty,
                        total_mib: (mst.total_bytes / (1024 * 1024)) as u64,
                        allocated_mib: (mst.allocated_bytes / (1024 * 1024)) as u64,
                        arena_used_mib: (mst.model_arena_used / (1024 * 1024)) as u64,
                        arena_cap_mib: (mst.model_arena_cap / (1024 * 1024)) as u64,
                        nvme_disks: nvme::disk_count(),
                        ext4_volumes: ext4::volume_count(),
                        ntfs_volumes: ntfs::volume_count(),
                        sata_summary: &sata,
                        zims: crate::zim::archive_count(),
                        esp_summary: &esp,
                        ntfs_summary: &ntfs_sum,
                        usb_hid: xhci::hid_device_count(),
                        hda_summary: &hda_sum,
                        net_summary: &net_sum,
                        sandbox_summary: &sbox_sum,
                        ring0_unlocked: ring0::is_write_unlocked(),
                        jit_arena_phys: ring0::jit_arena_phys(),
                        model_name: ctx.model_name,
                        model_size_mib: ctx.model_size_mib,
                        loopcd_label: ctx.loopcd_label,
                        kv_pos: ctx.kv_pos,
                        max_seq_len: ctx.max_seq_len,
                        uptime_s: cpu::now_nanos() / 1_000_000_000,
                    },
                );
            })
        }
        "gpu_info" => {
            let report = ring0::gpu_report();
            let count = ring0::gpu_devices().len() as u64;
            outcome_with_display(resolved, report, 44, |display| {
                write_tool_u64_suffix_into(display, "gpu_info", "", count, " GPU(s) probed");
            })
        }
        "pci_list" => {
            if let Some(bdf) =
                extract_json_str_cow(json_payload, "bdf").filter(|s| !s.trim().is_empty())
            {
                return match crate::hwids::inspect_pci_bdf(&bdf) {
                    Ok(report) => {
                        outcome_with_display(resolved, report, 32 + bdf.len(), |display| {
                            write_pci_bdf_display_into(display, bdf.trim(), true);
                        })
                    }
                    Err(err) => {
                        outcome_pair(resolved, 32 + bdf.len(), 8 + err.len(), |display, body| {
                            write_pci_bdf_display_into(display, bdf.trim(), false);
                            write_error_prefixed_into(body, &err);
                        })
                    }
                };
            }
            let show_all = extract_json_bool(json_payload, "all").unwrap_or(false);
            let devs = crate::pci::devices();
            let filtered_len = devs.iter().filter(|d| show_all || d.class != 0x06).count();
            let db_src = crate::hwids::pci_db_source()
                .unwrap_or_else(|| String::from("none (place pci.ids in /cranos/refs/pci.ids)"));
            let mut out = String::with_capacity(64 + db_src.len() + filtered_len.min(48) * 76);
            out.push_str("PCI/PCIe (");
            push_u64_dec(&mut out, filtered_len as u64);
            out.push('/');
            push_u64_dec(&mut out, devs.len() as u64);
            out.push_str(" shown, db: ");
            out.push_str(&db_src);
            out.push_str("):\n");
            for d in devs.iter().filter(|d| show_all || d.class != 0x06).take(48) {
                let hdr =
                    ((crate::ring0::pci_read32(d.bus, d.dev, d.func, 0x0C) >> 16) & 0x7F) as u8;
                let subsys = if hdr == 0 {
                    let s = crate::ring0::pci_read32(d.bus, d.dev, d.func, 0x2C);
                    Some(((s & 0xFFFF) as u16, (s >> 16) as u16))
                } else {
                    None
                };
                let label = crate::hwids::lookup_pci(d.vendor, d.device, subsys);
                let cls_owned = crate::hwids::lookup_pci_class(d.class, d.subclass);
                let cls = cls_owned.as_deref().unwrap_or(d.class_name());
                write_pci_device_line_into(
                    &mut out,
                    d.bus,
                    d.dev,
                    d.func,
                    d.vendor,
                    d.device,
                    label.as_deref(),
                    cls,
                    d.bar0,
                );
            }
            outcome_with_display(resolved, out, 44, |display| {
                write_pci_list_display_into(display, filtered_len.min(48), devs.len());
            })
        }
        "usb_list" => {
            let devs = crate::xhci::list_devices();
            let db_src = crate::hwids::usb_db_source()
                .unwrap_or_else(|| String::from("none (place usb.ids in /cranos/refs/usb.ids)"));
            let mut out = String::with_capacity(80 + db_src.len() + devs.len() * 192);
            out.push_str("USB (");
            push_u64_dec(&mut out, devs.len() as u64);
            out.push_str(" device(s) across ");
            push_u64_dec(&mut out, crate::xhci::controller_count() as u64);
            out.push_str(" xHCI controller(s), db: ");
            out.push_str(&db_src);
            out.push_str("):\n");
            let mut iface_scratch = String::new();
            for d in &devs {
                let port_str = crate::xhci::format_port(d.port, d.route);
                let name = crate::hwids::lookup_usb(d.vendor, d.product);
                let dcls = crate::hwids::lookup_usb_class(d.dev_class, d.dev_subclass);
                write_usb_device_line_into(
                    &mut out,
                    d.controller_pci.0,
                    d.controller_pci.1,
                    d.controller_pci.2,
                    &port_str,
                    d.speed,
                    d.bcd_usb,
                    d.vendor,
                    d.product,
                    name.as_deref(),
                    dcls.as_deref(),
                    d.dev_class,
                    d.dev_subclass,
                    d.dev_proto,
                );
                write_usb_interfaces_line_into(
                    &mut out,
                    &d.interfaces,
                    |c, s, dst| {
                        if let Some(t) = crate::hwids::lookup_usb_class(c, s) {
                            dst.push_str(&t);
                            true
                        } else {
                            false
                        }
                    },
                    &mut iface_scratch,
                );
                write_usb_endpoints_line_into(&mut out, &d.endpoints);
            }
            let hid_lines = crate::xhci::hid_status_lines();
            if !hid_lines.is_empty() {
                out.push_str("HID rings:\n");
                for line in hid_lines {
                    out.push_str(&line);
                    out.push('\n');
                }
            }
            if crate::xhci::attached_count() > 0 {
                out.push_str("USB disks:\n");
                for ui in 0..crate::xhci::disk_count() {
                    if let Some(d) = crate::xhci::disk_info(ui) {
                        let gib = d.total_sectors.saturating_mul(d.sector_size as u64)
                            / (1024 * 1024 * 1024);
                        let port_str = crate::xhci::format_port(d.port, d.route);
                        write_usb_disk_line_into(
                            &mut out,
                            &UsbDiskLineView {
                                idx: ui,
                                bus: d.controller_pci.0,
                                dev: d.controller_pci.1,
                                func: d.controller_pci.2,
                                port: &port_str,
                                vendor_product: &d.vendor_product,
                                gib,
                                total_sectors: d.total_sectors,
                                sector_size: d.sector_size as u32,
                            },
                        );
                    }
                }
            }
            let count = devs.len() as u64;
            outcome_with_display(resolved, out, 44, |display| {
                write_tool_u64_suffix_into(display, "usb_list", "", count, " USB device(s)");
            })
        }
        "adb_status" => {
            let status = crate::adb::status_json();
            ToolOutcome::plain(resolved, String::from("[tool adb_status -> ok]"), status)
        }
        "adb_shell" => {
            let timeout_ms = extract_json_u64(json_payload, "timeout_ms")
                .unwrap_or(15_000)
                .clamp(500, 120_000);
            let res = if let Some(args) =
                extract_json_str_cow(json_payload, "args").filter(|s| !s.trim().is_empty())
            {
                crate::adb::exec_cli(args.trim())
            } else if let Some(cmd) =
                extract_json_str_cow(json_payload, "cmd").filter(|s| !s.trim().is_empty())
            {
                crate::adb::shell(cmd.trim(), timeout_ms)
            } else {
                Err(String::from("provide `cmd` or `args`"))
            };
            match res {
                Ok(out) => {
                    let len = out.len() as u64;
                    outcome_with_display(resolved, out, 44, |display| {
                        write_tool_u64_suffix_into(display, "adb_shell", "", len, " bytes");
                    })
                }
                Err(err) => {
                    let mut body = String::with_capacity(11 + err.len());
                    write_prefixed_str_into(&mut body, "ADB error: ", &err);
                    ToolOutcome::plain(resolved, String::from("[tool adb_shell -> error]"), body)
                }
            }
        }
        "acpi_tables" => {
            if let Some(sig) =
                extract_json_str_cow(json_payload, "sig").filter(|s| s.trim().len() == 4)
            {
                let s = sig.trim().as_bytes();
                let tag = [s[0], s[1], s[2], s[3]];
                let index = extract_json_usize(json_payload, "index").unwrap_or(0);
                let offset = extract_json_usize(json_payload, "offset").unwrap_or(0);
                return match crate::acpi::find_table_bytes_nth(&tag, index) {
                    Some(bytes) => {
                        let start = offset.min(bytes.len());
                        let end = start.saturating_add(2048).min(bytes.len());
                        let span = end.saturating_sub(start);
                        let rows = span.div_ceil(16);
                        let mut out = String::with_capacity(64 + rows * 56);
                        out.push_str("ACPI '");
                        out.push_str(sig.trim());
                        out.push_str("'[");
                        push_u64_dec(&mut out, index as u64);
                        out.push_str("] (");
                        push_u64_dec(&mut out, bytes.len() as u64);
                        out.push_str(" bytes, showing ");
                        push_u64_dec(&mut out, start as u64);
                        out.push_str("..");
                        push_u64_dec(&mut out, end as u64);
                        out.push_str("):\n");
                        write_hex_dump_rows_into(&mut out, &bytes[start..end], start);
                        outcome_with_display(resolved, out, 56, |display| {
                            write_acpi_found_display_into(display, sig.trim(), index, bytes.len());
                        })
                    }
                    None => outcome_pair(resolved, 44, 44, |display, body| {
                        write_acpi_missing_into(display, body, sig.trim());
                    }),
                };
            }
            let report = crate::acpi::audit_tables_report();
            ToolOutcome::plain(resolved, String::from("[tool acpi_tables -> ok]"), report)
        }
        "hw_lookup" => {
            let bus = extract_json_str_cow(json_payload, "bus").unwrap_or(Cow::Borrowed("pci"));
            let vendor = extract_json_str_cow(json_payload, "vendor")
                .as_deref()
                .and_then(parse_hex16_trimmed);
            let device = extract_json_str_cow(json_payload, "device")
                .as_deref()
                .and_then(parse_hex16_trimmed);
            let subsys = extract_json_str_cow(json_payload, "subsys")
                .as_deref()
                .and_then(parse_subsys_hex);
            let query = extract_json_str_cow(json_payload, "query");
            let limit = extract_json_usize(json_payload, "limit").unwrap_or(15);
            let text =
                crate::hwids::query_ids(&bus, vendor, device, subsys, query.as_deref(), limit);
            outcome_arg_ok(resolved, "hw_lookup", &bus, text)
        }
        "application" => match crate::applications::tool(json_payload) {
            Ok(value) => ToolOutcome::plain(resolved, String::from("[application ok]"), value),
            Err(e) => {
                let mut body = String::with_capacity(8 + e.len());
                write_error_prefixed_into(&mut body, &e);
                ToolOutcome::plain(resolved, String::from("[application error]"), body)
            }
        },
        "rust_app" => rust_app(json_payload),
        "vm_exec" => submit_build(json_payload),
        "sandbox_elf" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("list"));
            let a0 = extract_json_u64(json_payload, "a0").unwrap_or(0);
            let a1 = extract_json_u64(json_payload, "a1").unwrap_or(0);
            let a2 = extract_json_u64(json_payload, "a2").unwrap_or(0);
            let a3 = extract_json_u64(json_payload, "a3").unwrap_or(0);
            let res = match action.as_ref() {
                "list" => Ok(crate::elf_store::list_json()),
                "run_last" => match selected_output(json_payload, false) {
                    Ok((name, bytes)) => crate::elf_loader::exec_elf64(&bytes, a0, a1, a2, a3, 250)
                        .map(|r| {
                            let mut out = String::with_capacity(96 + name.len());
                            write_sandbox_elf_run_json_into(
                                &mut out,
                                &name,
                                bytes.len(),
                                r.rax,
                                r.code_bytes,
                                r.elapsed_ns,
                            );
                            out
                        })
                        .map_err(|e| format_debug_err("", &e)),
                    Err(err) => Err(err),
                },
                "install_last" => match (
                    extract_json_str_cow(json_payload, "name"),
                    selected_output(json_payload, false),
                ) {
                    (Some(name), Ok((_, bytes))) => {
                        let expect = extract_json_u64(json_payload, "expect_rax");
                        crate::elf_store::install_verified(&name, &bytes, a0, a1, expect)
                    }
                    (None, _) => Err(String::from("missing 'name'")),
                    (_, Err(err)) => Err(err),
                },
                "run" => match extract_json_str_cow(json_payload, "name") {
                    Some(name) => crate::elf_store::run_module(&name, a0, a1),
                    None => Err(String::from("missing 'name'")),
                },
                "remove" => match extract_json_str_cow(json_payload, "name") {
                    Some(name) => crate::elf_store::remove_module(&name),
                    None => Err(String::from("missing 'name'")),
                },
                other => {
                    let mut msg = String::with_capacity(20 + other.len());
                    write_unknown_action_err_into(&mut msg, other);
                    Err(msg)
                }
            };
            match res {
                Ok(body) => outcome_arg_ok(resolved, "sandbox_elf", &action, body),
                Err(err) => outcome_arg_status_err(resolved, "sandbox_elf", &action, &err),
            }
        }
        "boot_slots" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("status"));
            let policy_res = if matches!(ctx.caller, cranos_runtime::dev_loop::DevCaller::Llm) {
                crate::dev_loop::authorize_llm_boot_slot_action(&action)
            } else {
                Ok(())
            };
            let res = match policy_res {
                Err(err) => Err(err),
                Ok(()) => match action.as_ref() {
                    "status" => Ok(crate::boot_slots::status_json()),
                    "last_crash" => Ok(crate::crash_log::read_last()),
                    "arm_last" => {
                        let tries = extract_json_usize(json_payload, "tries").unwrap_or(1) as u32;
                        match selected_output(json_payload, true) {
                            Ok((_, bytes)) => {
                                crate::boot_slots::stage_and_arm_slot_b(&bytes, tries)
                            }
                            Err(err) => Err(err),
                        }
                    }
                    "promote" => crate::boot_slots::promote_slot_b(),
                    "clear" => crate::boot_slots::clear_slot_b(),
                    other => {
                        let mut msg = String::with_capacity(20 + other.len());
                        write_unknown_action_err_into(&mut msg, other);
                        Err(msg)
                    }
                },
            };
            match res {
                Ok(body) => outcome_arg_ok(resolved, "boot_slots", &action, body),
                Err(err) => outcome_arg_status_err(resolved, "boot_slots", &action, &err),
            }
        }
        "task" => {
            let action = extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed(""));
            let id = extract_json_str_cow(json_payload, "id").unwrap_or(Cow::Borrowed(""));
            let source = extract_json_str_cow(json_payload, "source").unwrap_or(Cow::Borrowed(""));
            match crate::tasks::handle(&action, &id, &source) {
                Ok(report) => outcome_with_display(
                    resolved,
                    report,
                    32 + action.len() + id.len(),
                    |display| {
                        write_task_ok_display_into(display, &action, &id);
                    },
                ),
                Err(e) => {
                    outcome_pair(resolved, 28 + action.len(), 8 + e.len(), |display, body| {
                        write_task_err_display_into(display, &action);
                        write_error_prefixed_into(body, e);
                    })
                }
            }
        }
        "compose_app" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("list"));
            let name = extract_json_str_cow(json_payload, "name");
            let code = extract_json_str_cow(json_payload, "code");
            let title = extract_json_str_cow(json_payload, "title");
            let control = extract_json_str_cow(json_payload, "control");
            let input = extract_json_str_cow(json_payload, "input");
            let instance = extract_json_u64(json_payload, "instance");
            let surface = extract_json_u64(json_payload, "surface");
            let action_id = extract_json_u64(json_payload, "action_id");
            if action.as_ref() == "compile_leaf" {
                let backend = match parse_build_backend(json_payload) {
                    Ok(b) => b,
                    Err(e) => return outcome_arg_status_err(resolved, "compose_app", &action, &e),
                };
                let arg_count = input
                    .as_deref()
                    .and_then(|s| s.trim().parse::<u8>().ok())
                    .unwrap_or(0);
                let prepared = match crate::compose_rt::prepare_leaf_compile(
                    name.as_deref().unwrap_or(""),
                    control.as_deref().unwrap_or(""),
                    code.as_deref().unwrap_or(""),
                    arg_count,
                ) {
                    Ok(p) => p,
                    Err(e) => return outcome_arg_status_err(resolved, "compose_app", &action, &e),
                };
                let mut jobs = guests();
                let receipt = match jobs.build.start(|| {
                    let id = crate::build_service::begin_build();
                    (id, async move {
                        match crate::compose_rt::compile_and_promote_leaf(id, backend, prepared)
                            .await
                        {
                            Ok(report) => (String::from("[compose_app:compile_leaf ok]"), report),
                            Err(err) => (String::from("[compose_app:compile_leaf rejected]"), err),
                        }
                    })
                }) {
                    Ok(r) => r,
                    Err(e) => return outcome_arg_status_err(resolved, "compose_app", &action, e),
                };
                let mut out = ToolOutcome::plain(
                    String::from("compose_app"),
                    String::from("[compose_app:compile_leaf compiling]"),
                    String::new(),
                );
                out.wait_for_build = Some(BuildReceipt {
                    tool: "compose_app",
                    inner: receipt,
                    invocation: None,
                });
                return out;
            }
            let (result, open_win) = crate::compose_rt::handle_tool(crate::compose_rt::ToolCall {
                action: &action,
                name: name.as_deref(),
                code: code.as_deref(),
                title: title.as_deref(),
                control: control.as_deref(),
                input: input.as_deref(),
                instance,
                surface,
                action_id,
            });
            match result {
                Ok(body) => {
                    let mut out = outcome_arg_ok(resolved, "compose_app", &action, body);
                    out.open_compose_app = open_win;
                    out
                }
                Err(err) => outcome_arg_status_err(resolved, "compose_app", &action, &err),
            }
        }
        "get_time" => {
            let uptime_s = cpu::now_nanos() / 1_000_000_000;
            let ts = crate::local_time::utc_text();
            let mut result = String::with_capacity(28 + ts.len());
            result.push_str("utc=");
            result.push_str(&ts);
            result.push_str("; uptime_seconds=");
            push_u64_dec(&mut result, uptime_s);
            let mut display = String::with_capacity(32 + ts.len());
            display.push_str("[tool get_time -> ");
            display.push_str(&ts);
            display.push_str(" (uptime ");
            push_u64_dec(&mut display, uptime_s);
            display.push_str("s)]");
            ToolOutcome::plain(resolved, display, result)
        }
        "calc" => {
            let expr = extract_json_str_cow(json_payload, "expr")
                .or_else(|| extract_json_str_cow(json_payload, "expression"))
                .unwrap_or(Cow::Borrowed(""));
            outcome_pair(
                resolved,
                32 + expr.len(),
                32 + expr.len(),
                |display, result| match eval_arithmetic(&expr) {
                    Ok(v) => write_calc_ok_outcome_into(result, display, &expr, v),
                    Err(e) => write_tool_arg_bracket_err_into(display, result, "calc", &expr, e),
                },
            )
        }
        "list_files" => {
            let raw_path = extract_json_str_cow(json_payload, "path")
                .or_else(|| extract_json_str_cow(json_payload, "dir"))
                .or_else(|| extract_json_str_cow(json_payload, "directory"))
                .unwrap_or(Cow::Borrowed("/"));
            let trimmed = raw_path.trim();
            if trimmed == "/ram" || trimmed == "/ram/" || trimmed == "ram" {
                let files = cranscript::ram_list();
                let count = files.len() as u64;
                let mut out = String::with_capacity(28 + files.len() * 36);
                out.push_str("dir /ram (");
                push_u64_dec(&mut out, count);
                out.push_str(" files):\n");
                for (p, sz) in &files {
                    write_ram_entry_line_into(&mut out, p, *sz);
                }
                return outcome_with_display(resolved, out, 44, |display| {
                    write_tool_arg_u64_suffix_into(display, "list_files", "/ram", count, " files");
                });
            }
            if trimmed.starts_with("/exfat")
                || trimmed.starts_with("exfat")
                || trimmed.starts_with("/iso")
                || trimmed.starts_with("iso")
            {
                let is_iso = trimmed.starts_with("/iso") || trimmed.starts_with("iso");
                let label = if is_iso { "ISO" } else { "exFAT" };
                let fmt_ok = |total: usize, items: &mut dyn Iterator<Item = (&str, bool, u64)>| {
                    let mut out = String::with_capacity(
                        40 + label.len() + trimmed.len() + total.min(60) * 36,
                    );
                    out.push_str(label);
                    out.push_str(" dir ");
                    out.push_str(trimmed);
                    out.push_str(" (");
                    push_u64_dec(&mut out, total as u64);
                    out.push_str(" entries):\n");
                    for (name, is_dir, size) in items.take(60) {
                        write_dir_entry_line_into(&mut out, name, is_dir, size, true);
                    }
                    if total > 60 {
                        write_omitted_footer_into(&mut out, total - 60);
                    }
                    let mut display = String::with_capacity(44 + trimmed.len());
                    write_list_files_display_into(&mut display, trimmed, total, Some(label));
                    (display, out)
                };
                let fmt_err = |e: &'static str| {
                    let mut display = String::with_capacity(32 + trimmed.len() + e.len());
                    let mut body = String::with_capacity(8 + e.len());
                    write_tool_arg_bracket_err_into(
                        &mut display,
                        &mut body,
                        "list_files",
                        trimmed,
                        e,
                    );
                    (display, body)
                };
                let (display, body) = if is_iso {
                    match crate::iso9660::list_dir(trimmed) {
                        Ok(entries) => fmt_ok(
                            entries.len(),
                            &mut entries.iter().map(|e| (e.name.as_str(), e.is_dir, e.size)),
                        ),
                        Err(e) => fmt_err(e),
                    }
                } else {
                    match crate::exfat::list_dir(trimmed) {
                        Ok(entries) => fmt_ok(
                            entries.len(),
                            &mut entries.iter().map(|e| (e.name.as_str(), e.is_dir, e.size)),
                        ),
                        Err(e) => fmt_err(e),
                    }
                };
                return ToolOutcome::plain(resolved, display, body);
            }
            if trimmed.starts_with("/ntfs") || trimmed.starts_with("ntfs") {
                return match ntfs::list_dir(trimmed) {
                    Ok(entries) => {
                        let total = entries.len();
                        let mut out =
                            String::with_capacity(40 + trimmed.len() + total.min(50) * 36);
                        out.push_str("NTFS dir ");
                        out.push_str(trimmed);
                        out.push_str(" (");
                        push_u64_dec(&mut out, total as u64);
                        out.push_str(" entries):\n");
                        for e in entries.iter().take(50) {
                            write_dir_entry_line_into(&mut out, &e.name, e.is_dir, e.size, true);
                        }
                        if total > 50 {
                            write_omitted_footer_into(&mut out, total - 50);
                        }
                        outcome_with_display(resolved, out, 48 + trimmed.len(), |display| {
                            write_list_files_display_into(display, trimmed, total, Some("NTFS"));
                        })
                    }
                    Err(e) => outcome_arg_bracket_err(resolved, "list_files", trimmed, e),
                };
            }
            let mut norm_buf = String::new();
            let norm: &str = if trimmed.is_empty() {
                "/"
            } else if trimmed.starts_with('/') || trimmed.starts_with("vol") {
                trimmed
            } else {
                write_slash_prefixed_into(&mut norm_buf, trimmed);
                &norm_buf
            };
            match ext4::list_dir(norm) {
                Ok(entries) => {
                    let total = entries.len();
                    let mut out = String::with_capacity(32 + norm.len() + total.min(40) * 36);
                    out.push_str("dir ");
                    out.push_str(norm);
                    out.push_str(" (");
                    push_u64_dec(&mut out, total as u64);
                    out.push_str(" entries):\n");
                    for e in entries.iter().take(40) {
                        write_dir_entry_line_into(&mut out, &e.name, e.is_dir, e.size, true);
                    }
                    if total > 40 {
                        write_omitted_footer_into(&mut out, total - 40);
                    }
                    outcome_with_display(resolved, out, 44 + norm.len(), |display| {
                        write_list_files_display_into(display, norm, total, None);
                    })
                }
                Err(e) => outcome_pair(
                    resolved,
                    36 + norm.len() + e.len(),
                    48 + norm.len() + e.len() + json_payload.len().min(128),
                    |display, body| {
                        write_tool_arg_err_display_into(display, "list_files", norm, e);
                        write_list_files_raw_err_into(body, e, norm, json_payload);
                    },
                ),
            }
        }
        "read_file" => {
            let raw_path = extract_json_str_cow(json_payload, "path")
                .or_else(|| extract_json_str_cow(json_payload, "file"))
                .unwrap_or(Cow::Borrowed(""));
            let trimmed = raw_path.trim();
            if trimmed.starts_with("/ram/") || trimmed.starts_with("ram/") {
                return match cranscript::ram_read(trimmed) {
                    Some(body) => {
                        let len = body.len() as u64;
                        outcome_with_display(resolved, body, 36 + trimmed.len(), |display| {
                            write_tool_arg_u64_suffix_into(
                                display,
                                "read_file",
                                trimmed,
                                len,
                                " B",
                            );
                        })
                    }
                    None => outcome_pair(
                        resolved,
                        40 + trimmed.len(),
                        36 + trimmed.len(),
                        |display, body| {
                            write_ram_not_found_outcome_into(
                                display,
                                body,
                                "read_file",
                                trimmed,
                                "",
                            );
                        },
                    ),
                };
            }
            if trimmed.starts_with("/exfat")
                || trimmed.starts_with("exfat")
                || trimmed.starts_with("/iso")
                || trimmed.starts_with("iso")
            {
                let start_line = extract_json_usize(json_payload, "start_line").unwrap_or(1);
                let max_lines = extract_json_usize(json_payload, "max_lines").unwrap_or(60);
                let is_iso = trimmed.starts_with("/iso") || trimmed.starts_with("iso");
                let label = if is_iso { "ISO" } else { "exFAT" };
                let res = if is_iso {
                    crate::iso9660::read_text_file(trimmed, start_line, max_lines, 4096)
                } else {
                    crate::exfat::read_text_file(trimmed, start_line, max_lines, 4096)
                };
                return match res {
                    Ok(text) => {
                        let lines = text.lines().count();
                        outcome_with_display(resolved, text, 52 + trimmed.len(), |display| {
                            write_read_file_lines_display_into(
                                display,
                                trimmed,
                                start_line,
                                lines,
                                Some(label),
                            );
                        })
                    }
                    Err(e) => outcome_arg_bracket_err(resolved, "read_file", trimmed, e),
                };
            }
            if trimmed.starts_with("/ntfs") || trimmed.starts_with("ntfs") {
                let start_line = extract_json_usize(json_payload, "start_line").unwrap_or(1);
                let max_lines = extract_json_usize(json_payload, "max_lines").unwrap_or(60);
                return match ntfs::read_text_file(trimmed, start_line, max_lines, 2400) {
                    Ok(text) => {
                        let lines = text.lines().count();
                        outcome_with_display(resolved, text, 52 + trimmed.len(), |display| {
                            write_read_file_lines_display_into(
                                display,
                                trimmed,
                                start_line,
                                lines,
                                Some("NTFS"),
                            );
                        })
                    }
                    Err(e) => outcome_arg_bracket_err(resolved, "read_file", trimmed, e),
                };
            }
            let mut norm_buf = String::new();
            let norm: &str = if trimmed.starts_with('/') || trimmed.starts_with("vol") {
                trimmed
            } else {
                write_slash_prefixed_into(&mut norm_buf, trimmed);
                &norm_buf
            };
            let start_line = extract_json_usize(json_payload, "start_line").unwrap_or(1);
            let max_lines = extract_json_usize(json_payload, "max_lines").unwrap_or(60);
            match ext4::read_text_file(norm, start_line, max_lines, 2400) {
                Ok(text) => {
                    let lines = text.lines().count();
                    outcome_with_display(resolved, text, 48 + norm.len(), |display| {
                        write_read_file_lines_display_into(display, norm, start_line, lines, None);
                    })
                }
                Err(e) => outcome_arg_bracket_err(resolved, "read_file", norm, e),
            }
        }
        "write_file" => exec_write_file_tool(json_payload),
        "run_script" => {
            let arg = extract_json_str_cow(json_payload, "arg");
            let code = if let Some(c) =
                extract_json_str_cow(json_payload, "code").filter(|c| !c.trim().is_empty())
            {
                c
            } else if let Some(p) = extract_json_str_cow(json_payload, "path") {
                match cranscript::ram_read(&p) {
                    Some(c) => Cow::Owned(c),
                    None => {
                        return outcome_pair(
                            resolved,
                            44 + p.len(),
                            44 + p.len(),
                            |display, body| {
                                write_ram_not_found_outcome_into(
                                    display,
                                    body,
                                    "run_script",
                                    &p,
                                    "script ",
                                );
                            },
                        );
                    }
                }
            } else if arg.as_deref().map(str::trim) == Some("hw_docs") {
                return ToolOutcome::plain(
                    resolved,
                    String::from("[tool run_script(hw_docs)]"),
                    String::from(cranscript::HW_PRIMITIVES_DOCS),
                );
            } else {
                return ToolOutcome::plain(
                    resolved,
                    String::from("[tool run_script -> missing code or path]"),
                    String::from("error: pass 'code', '/ram/...' 'path', or arg='hw_docs'"),
                );
            };
            format_script_result("run_script", cranscript::run_script(&code, arg.as_deref()))
        }
        "exec_sandbox" => {
            let code = extract_json_str_cow(json_payload, "code")
                .or_else(|| extract_json_str_cow(json_payload, "asm"))
                .unwrap_or(Cow::Borrowed(""));
            let a0 = extract_json_u64(json_payload, "a0").unwrap_or(0);
            let a1 = extract_json_u64(json_payload, "a1").unwrap_or(0);
            let a2 = extract_json_u64(json_payload, "a2").unwrap_or(0);
            let a3 = extract_json_u64(json_payload, "a3").unwrap_or(0);
            let timeout_ms =
                extract_json_u64(json_payload, "timeout_ms").unwrap_or(sandbox::DEFAULT_TIMEOUT_MS);
            let res = sandbox::exec_x86_ring3(&code, a0, a1, a2, a3, timeout_ms);
            let json = sandbox::format_result_json(&res);
            outcome_with_display(resolved, json, 80, |display| match res {
                Ok(r) => {
                    write_exec_sandbox_ok_display_into(display, r.rax, r.elapsed_ns, r.code_bytes)
                }
                Err(sandbox::SandboxError::Fault(f)) => write_exec_sandbox_trap_display_into(
                    display,
                    f.fault.vector_name(),
                    f.code_offset,
                    f.fault.cr2,
                ),
                Err(sandbox::SandboxError::Assemble(e)) => {
                    write_tool_display_into(display, "exec_sandbox", "asm error: ");
                    display.pop();
                    display.push_str(&e);
                    display.push(']');
                }
                Err(sandbox::SandboxError::NotReady(e)) => {
                    write_tool_display_into(display, "exec_sandbox", e);
                }
            })
        }
        "exec_x86" => {
            let code = extract_json_str_cow(json_payload, "code")
                .or_else(|| extract_json_str_cow(json_payload, "asm"))
                .unwrap_or(Cow::Borrowed(""));
            let a0 = extract_json_u64(json_payload, "a0").unwrap_or(0);
            let a1 = extract_json_u64(json_payload, "a1").unwrap_or(0);
            let a2 = extract_json_u64(json_payload, "a2").unwrap_or(0);
            let a3 = extract_json_u64(json_payload, "a3").unwrap_or(0);
            match ring0::exec_x86(&code, a0, a1, a2, a3) {
                Ok((rax, ns, len)) => outcome_pair(resolved, 72, 96, |display, body| {
                    write_exec_x86_ok_outcome_into(display, body, rax, ns, len);
                }),
                Err(e) => outcome_pair(resolved, 24 + e.len(), 8 + e.len(), |display, body| {
                    write_tool_display_into(display, "exec_x86", &e);
                    write_error_prefixed_into(body, &e);
                }),
            }
        }
        "register_tool" => {
            let name = extract_json_str_cow(json_payload, "name").unwrap_or(Cow::Borrowed(""));
            let remove = extract_json_str_cow(json_payload, "remove")
                .map(|s| s.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            if remove {
                return outcome_pair(
                    resolved,
                    48 + name.len(),
                    96 + name.len(),
                    |display, body| {
                        if cranscript::remove_custom_tool(&name) {
                            let persist_res = crate::persist::save_ram_state();
                            write_register_tool_outcome_into(
                                display,
                                body,
                                &name,
                                true,
                                persist_res.as_ref().map(|s| s.bytes),
                                cranscript::custom_tools().len(),
                            );
                        } else {
                            write_register_tool_not_found_into(display, body, &name);
                        }
                    },
                );
            }
            let desc =
                extract_json_str_cow(json_payload, "description").unwrap_or(Cow::Borrowed(""));
            let script = extract_json_str_cow(json_payload, "script")
                .or_else(|| extract_json_str_cow(json_payload, "code"))
                .unwrap_or(Cow::Borrowed(""));
            match cranscript::register_custom_tool(&name, &desc, &script) {
                Ok(()) => {
                    let persist_res = crate::persist::save_ram_state();
                    outcome_pair(
                        resolved,
                        48 + name.len(),
                        96 + name.len(),
                        |display, body| {
                            write_register_tool_outcome_into(
                                display,
                                body,
                                &name,
                                false,
                                persist_res.as_ref().map(|s| s.bytes),
                                cranscript::custom_tools().len(),
                            );
                        },
                    )
                }
                Err(e) => outcome_bracket_err(resolved, "register_tool", &e),
            }
        }
        "os_tune" => {
            const RESULT_PREFIX: &str = "applied live OS changes: ";
            let mut result_text = String::with_capacity(96);
            result_text.push_str(RESULT_PREFIX);
            let mut out = ToolOutcome::plain(resolved, String::new(), result_text);
            let base_len = RESULT_PREFIX.len();
            if let Some(m) = extract_json_str_cow(json_payload, "power_mode")
                && let Some(prof) = PowerProfile::from_str_name(&m)
            {
                power::set_profile(prof);
                out.power_changed = true;
                push_os_tune_sep(&mut out.result_text, base_len);
                out.result_text.push_str("power_mode=");
                out.result_text.push_str(prof.label());
            }
            if let Some(t) = extract_json_usize(json_payload, "temp_target") {
                let applied = power::set_temp_target(t.min(255) as u8);
                out.power_changed = true;
                push_os_tune_sep(&mut out.result_text, base_len);
                out.result_text.push_str("temp_target=");
                push_u64_dec(&mut out.result_text, u64::from(applied));
                out.result_text.push('C');
            }
            let fan_cpu = extract_json_usize(json_payload, "fan_cpu").map(|v| v.min(255) as u8);
            let fan_gpu = extract_json_usize(json_payload, "fan_gpu").map(|v| v.min(255) as u8);
            if fan_cpu.is_some() || fan_gpu.is_some() {
                power::set_manual_fan_override(fan_cpu, fan_gpu);
                out.power_changed = true;
                push_os_tune_sep(&mut out.result_text, base_len);
                push_os_tune_fans(&mut out.result_text, fan_cpu, fan_gpu);
            }
            if let Some(c) = extract_json_usize(json_payload, "prefill_cores") {
                let clamped = c.clamp(1, smp::physical_cores().max(1));
                out.prefill_cores_changed = Some(clamped);
                push_os_tune_sep(&mut out.result_text, base_len);
                out.result_text.push_str("prefill_cores=");
                push_u64_dec(&mut out.result_text, clamped as u64);
            }
            if let Some(c) = extract_json_usize(json_payload, "decode_cores") {
                let clamped = c.clamp(1, smp::physical_cores().max(1));
                out.decode_cores_changed = Some(clamped);
                push_os_tune_sep(&mut out.result_text, base_len);
                out.result_text.push_str("decode_cores=");
                push_u64_dec(&mut out.result_text, clamped as u64);
            }
            if let Some(l) = extract_json_str_cow(json_payload, "loopcd")
                && ctx.is_looped
            {
                let parsed = if l.eq_ignore_ascii_case("off") {
                    Some(LoopCdMode::Off)
                } else if l.eq_ignore_ascii_case("hidden") {
                    Some(LoopCdMode::hidden_default())
                } else if l.eq_ignore_ascii_case("adaptive") || l.eq_ignore_ascii_case("logits") {
                    Some(LoopCdMode::logits_adaptive_default())
                } else {
                    None
                };
                if let Some(m) = parsed {
                    out.loopcd_changed = Some(m);
                    push_os_tune_sep(&mut out.result_text, base_len);
                    out.result_text.push_str("loopcd=");
                    out.result_text.push_str(m.label());
                }
            }
            if let Some(col) = extract_json_str_cow(json_payload, "accent_color")
                && let Some(rgb) = parse_accent_color(&col)
            {
                out.accent_rgb_changed = Some(rgb);
                push_os_tune_sep(&mut out.result_text, base_len);
                push_os_tune_accent(&mut out.result_text, rgb);
            }
            if let Some(mt) = extract_json_usize(json_payload, "max_tokens") {
                let clamped = mt.clamp(64, 2048);
                out.max_tokens_changed = Some(clamped);
                push_os_tune_sep(&mut out.result_text, base_len);
                out.result_text.push_str("max_tokens=");
                push_u64_dec(&mut out.result_text, clamped as u64);
            }
            if out.power_changed {
                power::tick(true);
            }
            if out.result_text.len() == base_len {
                out.display_line = String::from("[tool os_tune -> no recognized parameters]");
                out.result_text.clear();
                out.result_text
                    .push_str("error: no valid os_tune parameters supplied");
            } else {
                write_tool_display_into(
                    &mut out.display_line,
                    "os_tune",
                    &out.result_text[base_len..],
                );
            }
            out
        }
        "open_demo" => {
            let tab = extract_json_str_cow(json_payload, "tab").filter(|s| !s.is_empty());
            let want_gpu = extract_json_bool(json_payload, "gpu").unwrap_or(true);
            #[cfg(feature = "desktop-demo")]
            {
                let label = tab.as_deref().unwrap_or("counter");
                let gpu_free = crate::nvgpu_exec::is_compute_ready()
                    && crate::vram_arbiter::mode()
                        == crate::vram_arbiter::VramPoolMode::DesktopOnly;
                let use_gpu = want_gpu && gpu_free;
                let note = if want_gpu && !gpu_free && crate::nvgpu_exec::is_compute_ready() {
                    " (CPU renderer because active LLM holds VRAM; unload model for RTX GPU shaders)"
                } else if use_gpu {
                    " (RTX 2070 wgpu::custom 0xC597)"
                } else {
                    " (CPU PixelsRenderer)"
                };
                let mut out = outcome_pair(
                    resolved,
                    48 + label.len() + note.len(),
                    48 + label.len() + note.len(),
                    |display, body| {
                        cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::write_open_demo_outcome_into(
                            display,
                            body,
                            label,
                            note,
                        );
                    },
                );
                out.open_demo = Some((tab.map(Cow::into_owned), use_gpu));
                out
            }
            #[cfg(not(feature = "desktop-demo"))]
            {
                let _ = (tab, want_gpu);
                ToolOutcome::plain(
                    resolved,
                    String::from("[tool open_demo -> unavailable]"),
                    String::from("This EFI was built without desktop-demo,wgpu-custom features."),
                )
            }
        }
        "tool_result" => {
            let Some(id) = extract_json_u64(json_payload, "id") else {
                return ToolOutcome::plain(
                    resolved,
                    String::from("[tool tool_result -> missing id]"),
                    String::from("error: required integer parameter 'id' missing"),
                );
            };
            let offset = extract_json_usize(json_payload, "offset").unwrap_or(0);
            let limit = extract_json_usize(json_payload, "limit").unwrap_or(1_200);
            match completion_hub().results().read_slice(id, offset, limit) {
                Ok(slice) => outcome_pair(
                    resolved,
                    64 + slice.tool_name.len(),
                    96 + slice.tool_name.len() + slice.text.len(),
                    |display, body| {
                        write_tool_result_outcome_into(
                            display,
                            body,
                            &ToolResultSliceView {
                                id: slice.id,
                                tool_name: &slice.tool_name,
                                offset: slice.offset,
                                returned_chars: slice.returned_chars,
                                total_chars: slice.total_chars,
                                original_chars: slice.original_chars,
                                truncated: slice.truncated,
                                has_more: slice.has_more,
                                text: &slice.text,
                            },
                        );
                    },
                ),
                Err(err) => outcome_pair(resolved, 56, 48, |display, body| {
                    write_tool_result_err_into(display, body, id, &err);
                }),
            }
        }
        "run_linux_vm" => {
            let preset =
                extract_json_str_cow(json_payload, "preset").unwrap_or(Cow::Borrowed("wayland"));
            let gpu_pt = extract_json_bool(json_payload, "gpu_passthrough").unwrap_or(false);
            if gpu_pt && crate::nvgpu_llm::is_active() {
                return ToolOutcome::plain(
                    resolved,
                    String::from("[tool run_linux_vm -> blocked (LLM active on GPU)]"),
                    String::from(
                        "Cannot pass the RTX GPU through while a model is loaded in VRAM. Call with gpu_passthrough=false or unload the model first.",
                    ),
                );
            }
            let (def_initrd, def_blk, def_mem, def_exits, def_cmd) = match preset.as_ref() {
                "builder" => (
                    Some("/EFI/cranos/CRANOSBL.CPO"),
                    Some("vol0:/cranos/slotb_builder.img"),
                    768usize,
                    4_000_000u32,
                    Some("console=ttyS0 earlycon=uart,io,0x3f8 quiet panic=-1 printk.devkmsg=on"),
                ),
                "custom" => (None, None, 256usize, 200_000u32, None),
                _ => (
                    Some("/EFI/cranos/CRANOSWL.CPO"),
                    None,
                    256usize,
                    200_000u32,
                    Some("console=ttyS0 quiet panic=-1"),
                ),
            };
            let kernel = extract_json_str_cow(json_payload, "kernel")
                .unwrap_or(Cow::Borrowed(crate::build_service::DEFAULT_LINUX_KERNEL));
            let initrd =
                extract_json_str_cow(json_payload, "initrd").or(def_initrd.map(Cow::Borrowed));
            let blk = extract_json_str_cow(json_payload, "blk").or(def_blk.map(Cow::Borrowed));
            let cmdline =
                extract_json_str_cow(json_payload, "cmdline").or(def_cmd.map(Cow::Borrowed));
            let mem_mib = extract_json_usize(json_payload, "mem_mib")
                .unwrap_or(def_mem)
                .clamp(64, 2048);
            let max_exits = (extract_json_usize(json_payload, "max_exits")
                .unwrap_or(def_exits as usize) as u32)
                .clamp(1_000, 4_000_000);
            match crate::svm::boot_linux_bzimage_from_ext4(
                &kernel,
                initrd.as_deref(),
                blk.as_deref(),
                mem_mib,
                max_exits,
                cmdline.as_deref(),
                if gpu_pt {
                    crate::svm::TestCard::Given
                } else {
                    crate::svm::TestCard::None
                },
                None,
            ) {
                Ok(mut json_res) => {
                    truncate_chars_in_place(&mut json_res, 1800);
                    outcome_arg_ok(resolved, "run_linux_vm", &preset, json_res)
                }
                Err(err) => outcome_arg_status_err(resolved, "run_linux_vm", &preset, &err),
            }
        }
        other => {
            if let Some(ct) = cranscript::find_custom_tool(other) {
                let arg = extract_json_str_cow(json_payload, "arg")
                    .unwrap_or(Cow::Borrowed(json_payload));
                return format_script_result(
                    &ct.name,
                    cranscript::run_script(&ct.script, Some(&arg)),
                );
            }
            let name_len = resolved.len();
            let mut display = String::with_capacity(28 + name_len);
            let mut body = String::with_capacity(32 + name_len);
            write_unknown_tool_outcome_into(&mut display, &mut body, &resolved);
            ToolOutcome::plain(resolved, display, body)
        }
    }
}

fn exec_write_file_tool(json_payload: &str) -> ToolOutcome {
    let resolved = String::from("write_file");
    let mut path = String::with_capacity(64);
    let mut content = String::new();
    let append = match parse_write_file_payload_into(json_payload, &mut path, &mut content) {
        Ok(v) => v,
        Err(e) => {
            return outcome_pair(resolved, 28 + e.len(), 8 + e.len(), |display, body| {
                write_error_prefixed_into(body, e);
                write_tool_display_into(display, "write_file", body);
            });
        }
    };
    let op = if append {
        cranscript::ram_append(&path, &content)
    } else {
        cranscript::ram_write(&path, &content)
    };
    match op {
        Ok(n) => outcome_pair(
            resolved,
            44 + path.len(),
            44 + path.len(),
            |display, body| {
                write_write_file_ok_outcome_into(display, body, &path, n, append);
            },
        ),
        Err(e) => outcome_arg_bracket_err(resolved, "write_file", &path, e),
    }
}

fn exec_dev_tool(json_payload: &str) -> ToolOutcome {
    let resolved = String::from("dev");
    let op = extract_json_str_cow(json_payload, "op").unwrap_or(Cow::Borrowed("unknown"));
    match crate::dev_loop::exec_op_json(cranos_runtime::dev_loop::DevCaller::Llm, json_payload) {
        Ok(body) => outcome_arg_ok(resolved, "dev", &op, body),
        Err((code, err)) => {
            outcome_pair(resolved, 36 + op.len(), 40 + err.len(), |display, body| {
                write_dev_exec_err_outcome_into(display, body, &op, code, &err);
            })
        }
    }
}

fn exec_driver_tool(
    json_payload: &str,
    caller: cranos_runtime::dev_loop::DevCaller,
) -> ToolOutcome {
    let resolved = String::from("driver");
    let mut action = String::with_capacity(24);
    let mut top_name_buf = String::new();
    let (has_name, top_id) =
        match parse_driver_top_fields_into(json_payload, &mut action, &mut top_name_buf) {
            Ok(v) => v,
            Err(err) => {
                let mut body = String::with_capacity(8 + err.len());
                write_error_prefixed_into(&mut body, err);
                return ToolOutcome::plain(resolved, String::from("[tool driver -> error]"), body);
            }
        };
    let top_name = if has_name {
        Some(top_name_buf.as_str())
    } else {
        None
    };
    let mut norm_buf = [0u8; 32];
    let trimmed_action = action.trim();
    let action_norm: &str = if trimmed_action.len() <= norm_buf.len() {
        for (dst, &b) in norm_buf[..trimmed_action.len()]
            .iter_mut()
            .zip(trimmed_action.as_bytes())
        {
            *dst = b.to_ascii_lowercase();
        }
        core::str::from_utf8(&norm_buf[..trimmed_action.len()]).unwrap_or("")
    } else {
        ""
    };
    // Route LLM driver lifecycle mutations through `dev_loop` so no tool path can bypass
    // authoritative source-provenance verification, verified trial/test receipts, or CRNDEV01
    // hash-chained receipt issuance.
    if matches!(caller, cranos_runtime::dev_loop::DevCaller::Llm)
        && matches!(action_norm, "trial" | "install" | "rollback")
    {
        return match crate::dev_loop::exec_llm_driver_tool(action_norm, json_payload) {
            Ok(out) => outcome_arg_ok(resolved, "driver", &action, out),
            Err(e) => outcome_arg_status_err(resolved, "driver", &action, &e),
        };
    }
    let policy_res = if matches!(caller, cranos_runtime::dev_loop::DevCaller::Llm) {
        crate::dev_loop::authorize_llm_driver_action(action_norm, top_name)
    } else {
        Ok(())
    };
    let res: Result<String, String> = match policy_res {
        Err(err) => Err(err),
        Ok(()) => match action_norm {
            "status" | "inspect" => Ok(crate::driver_host::status_json()),
            "receipts" => Ok(crate::driver_host::receipts_json()),
            "job_status" => Ok(crate::driver_host::job_status_json(top_id.unwrap_or(0))),
            "trial" => crate::driver_host::trial_json(json_payload),
            "cancel" => Ok(crate::driver_host::cancel_json(top_id.unwrap_or(0))),
            "install" => crate::driver_host::install_json(json_payload),
            "rollback" => crate::driver_host::rollback_json(json_payload),
            "uninstall" => crate::driver_host::uninstall_json(json_payload),
            "fault" => crate::driver_host::fault_json(json_payload),
            "service_start" => crate::driver_service::start_json(json_payload),
            "service_stop" => crate::driver_service::stop_json(json_payload),
            "service_call" => crate::driver_service::call_json(json_payload),
            "service_reply" => match top_name {
                Some(name) => Ok(crate::driver_service::reply_json(name, top_id.unwrap_or(0))),
                None => Err(String::from("'name' string required")),
            },
            "service_cancel_call" => crate::driver_service::cancel_call_json(json_payload),
            _ => Err(String::from(
                "unknown driver action (use status|receipts|trial|job_status|cancel|install|rollback|uninstall|fault|service_start|service_stop|service_call|service_reply|service_cancel_call)",
            )),
        },
    };
    match res {
        Ok(out) => outcome_arg_ok(resolved, "driver", &action, out),
        Err(e) => outcome_arg_status_err(resolved, "driver", &action, &e),
    }
}

// Terminal shares the build slot and completion tickets with HTTP and chat.
// Report only the command and status here. The full reply belongs in Terminal.
pub(crate) fn terminal_result(outcome: ToolOutcome) -> (u8, String) {
    let failed = outcome.result_text.starts_with("error:");
    crate::kprintln!(
        "[terminal] {} {}",
        outcome.resolved_name,
        if failed { "error" } else { "ok" }
    );
    (if failed { 3 } else { 2 }, outcome.result_text)
}

pub(crate) fn terminal_command(
    line: &str,
    pending: &mut Option<BuildReceipt>,
) -> Option<(u8, String)> {
    let (name, args) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let args = args.trim();
    match name {
        "toolchain" => {
            return Some(match crate::toolchain::terminal(args) {
                Ok(body) => (2, body),
                Err(e) => {
                    let mut msg = String::with_capacity(8 + e.len());
                    write_error_prefixed_into(&mut msg, e);
                    (3, msg)
                }
            });
        }
        "write_file" => {
            let Ok(inv) = try_begin_invocation() else {
                return Some((3, "tool queue full".into()));
            };
            let outcome = exec_write_file_tool(args);
            let _ = commit_outcome(inv, &outcome);
            return Some(terminal_result(outcome));
        }
        "driver" => {
            let Ok(inv) = try_begin_invocation() else {
                return Some((3, "tool queue full".into()));
            };
            let outcome = exec_driver_tool(args, cranos_runtime::dev_loop::DevCaller::User);
            let _ = commit_outcome(inv, &outcome);
            return Some(terminal_result(outcome));
        }
        "rust_app" | "vm_exec" => {}
        _ => return None,
    }
    let mut action = String::new();
    if let Err(err) = validate_json_object_action_into(args, &mut action) {
        return Some((3, String::from(err)));
    }
    if pending.is_some() && matches!(action.as_str(), "run" | "build" | "append") {
        return Some((3, "terminal build pending".into()));
    }
    let Ok(inv) = try_begin_invocation() else {
        return Some((3, "tool queue full".into()));
    };
    let mut outcome = if name == "rust_app" {
        rust_app(args)
    } else {
        submit_build(args)
    };
    if let Some(mut receipt) = outcome.wait_for_build.take() {
        receipt.attach_invocation(inv);
        *pending = Some(receipt);
        return Some((2, outcome.display_line));
    }
    let _ = commit_outcome(inv, &outcome);
    Some(terminal_result(outcome))
}

fn rust_app(json: &str) -> ToolOutcome {
    let action = extract_json_str_cow(json, "action").unwrap_or(Cow::Borrowed(""));
    let name = extract_json_str_cow(json, "name").unwrap_or(Cow::Borrowed(""));
    let finish = |result: Result<String, String>| match result {
        Ok(report) => ToolOutcome::plain("rust_app".into(), "[rust_app ok]".into(), report),
        Err(msg) => {
            let mut body = String::with_capacity(8 + msg.len());
            write_error_prefixed_into(&mut body, &msg);
            ToolOutcome::plain("rust_app".into(), "[rust_app error]".into(), body)
        }
    };
    if !matches!(action.as_ref(), "build" | "append") {
        let button = extract_json_str_cow(json, "button").unwrap_or(Cow::Borrowed(""));
        let input = extract_json_str_cow(json, "input");
        return finish(crate::interactive::action_with_input(
            &action,
            &name,
            &button,
            input.as_deref(),
        ));
    }
    let backend = match parse_build_backend(json) {
        Ok(backend) => backend,
        Err(msg) => return finish(Err(msg)),
    };
    let source = extract_json_str_cow(json, "source").unwrap_or(Cow::Borrowed(""));
    let counter = extract_json_str_cow(json, "counter");
    let candidate = match crate::interactive::prepare(
        &name,
        action.as_ref() == "append",
        &source,
        counter.as_deref(),
    ) {
        Ok(candidate) => candidate,
        Err(e) => return finish(Err(e)),
    };
    let mut jobs = guests();
    let slot = &mut jobs.build;
    let receipt = match slot.start(|| {
        let id = crate::build_service::begin_build();
        (id, async move {
            match crate::interactive::install(id, backend, candidate).await {
                Ok(report) => {
                    let mut tag = String::with_capacity(32);
                    write_rust_app_tag_into(&mut tag, id, "opened");
                    (tag, report)
                }
                Err(mut e) => {
                    truncate_chars_in_place(&mut e, 1200);
                    crate::kprintln!("[rust_app] rejected build={id} {e}");
                    let mut body = String::with_capacity(28 + e.len());
                    body.push_str("error: build_id=");
                    push_u64_dec(&mut body, id);
                    body.push(' ');
                    body.push_str(&e);
                    let mut tag = String::with_capacity(32);
                    write_rust_app_tag_into(&mut tag, id, "rejected");
                    (tag, body)
                }
            }
        })
    }) {
        Ok(receipt) => receipt,
        Err(e) => return finish(Err(e.into())),
    };
    crate::kprintln!(
        "[tool] rust_app({}) -> queued build_id={}",
        backend.as_str(),
        receipt.id
    );
    let mut display = String::with_capacity(36);
    write_rust_app_tag_into(&mut display, receipt.id, "compiling");
    let mut out = ToolOutcome::plain("rust_app".into(), display, String::new());
    out.wait_for_build = Some(BuildReceipt {
        tool: "rust_app",
        inner: receipt,
        invocation: None,
    });
    out
}

/// The text for the person when `answer` of [`start_guest`] is an error.
pub fn start_error(entry: Option<usize>, answer: &str) -> Option<String> {
    let reason = answer.strip_prefix("error:")?;
    let cat = entry.map(|_| crate::live_window::catalog());
    let label = entry
        .and_then(|index| cat.as_deref()?.get(index))
        .map_or("", |e| e.label.as_str());
    let text = cranos_runtime::user_message::did_not_start(label, reason);
    crate::kprintln!("[guest-app] {text}");
    Some(text)
}

pub fn start_guest(entry: Option<usize>, temporary: bool) -> String {
    start_guest_with_file(entry, temporary, None)
}

pub fn start_guest_with_grant(
    entry: Option<usize>,
    temporary: bool,
    grant: crate::vfs_ro::PendingGrant,
) -> String {
    start_guest_inner(
        entry,
        temporary,
        Some(OpenHandoff::LiveGrant(grant)),
        Vec::new(),
        None,
    )
}

/// Starts a closed program that must end now, also before a restart. See [`crate::kept_cards`].
pub fn wake_guest(entry: usize) -> String {
    start_guest_as(Some(entry), false, None, Vec::new(), None, true)
}

/// Starts a program that opens this address first.
pub fn start_guest_with_link(entry: usize, temporary: bool, address: String) -> String {
    start_guest_inner(
        Some(entry),
        temporary,
        Some(OpenHandoff::Link(address)),
        Vec::new(),
        None,
    )
}

fn copied(open_file: Option<(String, Vec<u8>)>) -> Option<OpenHandoff> {
    open_file.map(|(rel, bytes)| OpenHandoff::CopiedFile(rel, bytes))
}

pub fn start_guest_with_file(
    entry: Option<usize>,
    temporary: bool,
    open_file: Option<(String, Vec<u8>)>,
) -> String {
    start_guest_inner(entry, temporary, copied(open_file), Vec::new(), None)
}

pub fn start_guest_with_file_for_profile(
    entry: Option<usize>,
    temporary: bool,
    open_file: Option<(String, Vec<u8>)>,
    profile_id: Option<String>,
) -> String {
    start_guest_inner(entry, temporary, copied(open_file), Vec::new(), profile_id)
}

pub fn start_guest_with_file_and_mounts(
    entry: Option<usize>,
    temporary: bool,
    open_file: Option<(String, Vec<u8>)>,
    extra_mounts: Vec<cranos_runtime::vfs_bridge::ContainerMount>,
) -> String {
    start_guest_inner(entry, temporary, copied(open_file), extra_mounts, None)
}

/// Starts the package builder with its job. The guest holds `running` until it ends.
pub fn start_builder_guest(
    target: cranos_runtime::linux_app::Entry,
    job: (String, Vec<u8>),
    running: crate::app_installer::BuilderRun,
) -> String {
    start_entry(target, true, copied(Some(job)), None, Some(running))
}

/// Launches a synthesized [`cranos_runtime::linux_app::Entry`] tagged with its resolved
/// `profile_id`, routing into a ready warm shared Zygote host when `share_group` matches.
pub fn start_custom_guest_entry_for_profile(
    target: cranos_runtime::linux_app::Entry,
    temporary: bool,
    open_file: Option<(String, Vec<u8>)>,
    profile_id: Option<String>,
) -> String {
    start_entry(target, temporary, copied(open_file), profile_id, None)
}

const GROUP_HOME_MARKER: &str = "cran-group-home-v1";

async fn has_group_home(target: &cranos_runtime::linux_app::Entry) -> bool {
    let disk = target.disk();
    crate::read_later::read_later(|| {
        crate::ext4::container_image_has_root_file(&disk, GROUP_HOME_MARKER)
    })
    .await
}

fn start_with_shared_home(
    target: cranos_runtime::linux_app::Entry,
    index: Option<usize>,
    handoff: Option<OpenHandoff>,
    profile_id: Option<String>,
    wakes: bool,
) -> Result<String, String> {
    if matches!(handoff, Some(OpenHandoff::CopiedFile(..))) {
        let mut msg = String::with_capacity(64 + target.label.len());
        write_shared_home_copied_err_into(&mut msg, &target.label);
        return Err(msg);
    }
    let mut jobs = guests();
    if let Some((host, running)) = crate::zygote_bridge::find_home_host(&target) {
        if crate::live_window::is_closing(host) {
            return Err("The container closes now. Try again in a few seconds.".into());
        }
        if running && handoff.is_none() {
            let launches = crate::zygote_bridge::launches_of(host, target.program());
            let _ = crate::live_window::show_program(host, &launches);
            let mut msg = String::with_capacity(32);
            write_focused_surface_into(&mut msg, host.surface);
            return Ok(msg);
        }
        let open_file = add_to_running(host, handoff.as_ref()).map_err(|reason| {
            if reason.contains("no active VFS lease") {
                String::from("The container still starts. Open the file again in a few seconds.")
            } else {
                reason
            }
        })?;
        let (_, app_id) = crate::zygote_bridge::enqueue_spawn_entry_on_binding(
            host,
            index,
            &target,
            open_file.as_deref(),
        )?;
        // A program that runs already can open the file in a window behind another program.
        let launches = crate::zygote_bridge::launches_of(host, target.program());
        let _ = crate::live_window::show_program(host, &launches);
        let mut msg = String::with_capacity(48);
        write_app_surface_into(&mut msg, u64::from(app_id), host.surface);
        return Ok(msg);
    }

    let host = target.group_host().ok_or("The container is not shared.")?;
    let slot = if wakes {
        empty_slot(&mut jobs)?
    } else {
        free_slot(&mut jobs)?
    };
    let id = cranos_runtime::lifecycle::allocate_id();
    let mut lease = crate::live_window::Lease::shared_group(id, host.label.clone(), true)?;
    let binding = lease.0;
    crate::clipboard::register_container(binding, host.label.clone(), host.clipboard_policy);
    let group = crate::zygote_bridge::register_group_vm(
        target.share_group.as_deref().unwrap_or_default(),
        target.image(),
        binding,
        cranos_runtime::zygote::ZygoteHostCaps::from_entry(&host),
        true,
        false,
    )?;
    let open_file = match &handoff {
        Some(OpenHandoff::LiveGrant(grant)) => Some(grant.guest_path()),
        Some(OpenHandoff::Link(address)) => Some(address.clone()),
        _ => None,
    };
    let (_, app_id) =
        crate::zygote_bridge::enqueue_first_spawn(binding, index, &target, open_file.as_deref())?;
    if wakes {
        crate::zygote_bridge::wake_with(binding, app_id);
    }
    slot.start(|| {
        (id, async move {
            let mut programs: Option<Vec<(String, Option<cranos_runtime::linux_app::Entry>)>> =
                None;
            let result = async {
                crate::storage_bridge::ensure_service_ready().await?;
                if has_group_home(&target).await {
                    // The command for the application holds the link. The supervisor must not
                    // give it to the next applications.
                    let first = handoff
                        .as_ref()
                        .filter(|h| !matches!(h, OpenHandoff::Link(_)));
                    let result =
                        crate::svm::run_installed_with_handoff(&host, binding, first).await;
                    let catalog = crate::live_window::catalog();
                    if crate::live_window::has_shown(binding, None) {
                        // A program that ended before the guest has its own panel.
                        programs = Some(
                            crate::zygote_bridge::programs_of(&catalog, binding)
                                .into_iter()
                                .map(|(_, name, app)| {
                                    (name, app.and_then(|app| catalog.get(app).cloned()))
                                })
                                .collect(),
                        );
                    }
                    drop(group);
                    return result;
                }
                // An older image runs one application at a time. The lease of the home refuses the
                // next one.
                group.give_to(app_id, &target.label);
                lease.set_application(index, &target, profile_id);
                crate::clipboard::register_container(
                    binding,
                    target.label.clone(),
                    target.clipboard_policy,
                );
                crate::svm::run_installed_with_handoff(&target, binding, handoff.as_ref()).await
            }
            .await;
            if let Err(reason) = result {
                crate::ended_programs::log_error(binding, &target.label, &reason);
                let programs = programs.unwrap_or_else(|| {
                    let label = target.label.clone();
                    alloc::vec![(label, Some(target))]
                });
                lease.ended(programs, &reason);
            }
        })
    })?;
    let mut msg = String::with_capacity(56);
    write_session_queued_into(&mut msg, id, Some(u64::from(app_id)), binding.surface);
    Ok(msg)
}

fn add_to_running(
    host: cranos_runtime::surface::Binding,
    handoff: Option<&OpenHandoff>,
) -> Result<Option<String>, String> {
    match handoff {
        Some(OpenHandoff::LiveGrant(grant)) => crate::vfs_ro::add_live_grant(host, grant).map(Some),
        Some(OpenHandoff::Link(address)) => Ok(Some(address.clone())),
        _ => Ok(None),
    }
}

fn start_entry(
    mut target: cranos_runtime::linux_app::Entry,
    temporary: bool,
    handoff: Option<OpenHandoff>,
    profile_id: Option<String>,
    builder: Option<crate::app_installer::BuilderRun>,
) -> String {
    let ephemeral = cranos_runtime::app_model::is_ephemeral_session(&target, temporary);
    if temporary {
        target.home = None;
        target.home_dir = None;
    }
    if builder.is_none() {
        crate::prepare::note_opened(&target);
    }
    if crate::app_registry::shares_home(&target) {
        return start_with_shared_home(target, None, handoff, profile_id, false).unwrap_or_else(
            |reason| {
                let mut msg = String::with_capacity(8 + reason.len());
                write_error_prefixed_into(&mut msg, &reason);
                msg
            },
        );
    }
    if let Some(ref group) = target.share_group
        && let Some(host_binding) = crate::zygote_bridge::find_ready_group_matching(
            group,
            target.image(),
            &target,
            handoff.is_some(),
        )
        && let Ok((binding, app_id)) =
            crate::zygote_bridge::enqueue_spawn_entry_on_binding(host_binding, None, &target, None)
    {
        let _ = crate::live_window::focus_surface(binding.surface);
        let mut msg = String::with_capacity(56 + group.len());
        write_zygote_queued_into(&mut msg, group, u64::from(app_id), binding.surface);
        return msg;
    }
    let mut jobs = guests();
    let slot = match free_slot(&mut jobs) {
        Ok(slot) => slot,
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            return msg;
        }
    };
    let id = cranos_runtime::lifecycle::allocate_id();
    let lease = match profile_id {
        Some(pid) => crate::live_window::Lease::profile_app(
            id,
            target.label.clone(),
            pid,
            String::from(target.program()),
            target.has_persistent_home(),
        ),
        None => crate::live_window::Lease::shared_group(
            id,
            target.label.clone(),
            target.has_persistent_home(),
        ),
    };
    let mut lease = match lease {
        Ok(lease) => lease,
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            return msg;
        }
    };
    let surface = lease.0.surface;
    if let Some(ref b) = builder {
        b.attach_session(id);
    }
    let result = slot.start(|| {
        (id, async move {
            let mut builder = builder;
            let run = crate::svm::run_installed_with_handoff_mode(
                &target,
                lease.0,
                handoff.as_ref(),
                ephemeral,
            );
            if let Err(reason) = run.await {
                crate::ended_programs::log_error(lease.0, &target.label, &reason);
                if builder.is_some() {
                    lease.failed(&cranos_runtime::user_message::app_launch_failure(
                        &target.label,
                        &reason,
                    ));
                } else {
                    let label = target.label.clone();
                    lease.ended(alloc::vec![(label, Some(target))], &reason);
                }
            }
            if let Some(ref mut b) = builder {
                b.mark_exited();
            }
        })
    });
    match result {
        Ok(_) => {
            let mut msg = String::with_capacity(48);
            write_session_queued_into(&mut msg, id, None, surface);
            msg
        }
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            msg
        }
    }
}

/// Older clients pass the image name. The common system has no app disk.
pub fn warm_base_container(_image: &str) -> Result<String, String> {
    if !crate::svm::is_supported() || crate::svm::GUEST_TOOLS.is_empty() || template_size().1 < 2 {
        return Err(String::from(
            "Linux checkpoints require SVM, two guest processors and guest tools",
        ));
    }
    if prepare_linux_base(true) {
        let mut msg = String::with_capacity(24 + cranos_runtime::linux_base::KEY.len());
        msg.push_str("preparing ");
        msg.push_str(cranos_runtime::linux_base::KEY);
        msg.push_str(" in background");
        Ok(msg)
    } else {
        Err(String::from("no room to prepare Linux"))
    }
}

pub(crate) fn template_size() -> (usize, u8) {
    let (_, arena_cap) = crate::mem::model_arena_cap_range();
    let avail_aps = crate::smp::guest_aps();
    // The checkpoint must cover explicit game profiles even when the default app
    // would use fewer processors. Each clone sets its own initial affinity.
    let max = cranos_runtime::mp_table::MAX_VM_VCPUS as u8;
    let sized =
        cranos_runtime::frame_pool::auto_guest_resources(arena_cap, avail_aps, true, 0, max);
    (sized.virtual_ram_mib, sized.vcpus)
}

/// Uses an ordinary cancellable guest slot. A full machine retries once it has room.
pub fn prepare_linux_base(asked: bool) -> bool {
    let (mem_mib, vcpus) = template_size();
    if vcpus < 2 || !crate::svm::is_supported() || crate::svm::GUEST_TOOLS.is_empty() {
        return true;
    }
    if crate::mem::free_guest_ram_bytes() < 1 << 30 {
        return false;
    }
    let mut jobs = guests();
    let Ok(slot) = free_slot(&mut jobs) else {
        return false;
    };
    let Some(preparation) = crate::svm::linux_base::Preparation::begin() else {
        return true;
    };
    let id = cranos_runtime::lifecycle::allocate_id();
    slot.start(|| {
        (id, async move {
            if let Err(reason) = preparation.run(mem_mib, vcpus).await {
                crate::kprintln!("[linux-base] preparation skipped: {reason}");
                if asked {
                    let mut msg = String::with_capacity(36 + reason.len());
                    write_prefixed_str_into(&mut msg, "CranOS could not prepare Linux. ", &reason);
                    crate::cranpose_services_host::show_toast(msg);
                }
            }
        })
    })
    .is_ok()
}

/// Boots a warm Shared Container Host VM for `share_group` (e.g. `desktop`) running `/mnt/cranos_zygote`.
pub fn start_zygote_group_vm(
    group: &str,
    image: &str,
    venus: bool,
    web: bool,
) -> Result<u64, String> {
    if !cranos_runtime::linux_app::valid_share_group(group) {
        return Err(String::from("invalid zygote share group name"));
    }
    if let Some(existing) = crate::zygote_bridge::find_ready_group(group, image) {
        return Ok(existing.surface);
    }
    let mut jobs = guests();
    let slot = free_slot(&mut jobs)?;
    let id = cranos_runtime::lifecycle::allocate_id();
    let mut shared_title = String::with_capacity(8 + group.len());
    write_prefixed_str_into(&mut shared_title, "Shared: ", group);
    let mut lease =
        crate::live_window::Lease::shared_group(id, shared_title, false).map_err(String::from)?;
    let surface = lease.0.surface;
    let group_s = String::from(group);
    let image_s = String::from(image);
    slot.start(|| {
        (id, async move {
            if let Err(err) =
                crate::svm::run_zygote_group_vm(&group_s, &image_s, venus, web, lease.0).await
            {
                crate::kprintln!("[zygote] group '{group_s}' failed: {err}");
                lease.ended(alloc::vec![(group_s, None)], &err);
            }
        })
    })
    .map_err(String::from)?;
    Ok(surface)
}

/// Starts a program that no person asked for. Returns its instance and its surface.
pub fn prepare_guest(
    index: usize,
    target: cranos_runtime::linux_app::Entry,
) -> Result<(u64, u64), String> {
    let host = target
        .group_host()
        .filter(|_| crate::app_registry::shares_home(&target));
    let mut jobs = guests();
    let slot = free_slot(&mut jobs)?;
    let id = cranos_runtime::lifecycle::allocate_id();
    let title = host.as_ref().map(|host| host.label.clone());
    let mut lease =
        crate::live_window::Lease::hidden(id, index, target.has_persistent_home(), title)?;
    let (binding, surface) = (lease.0, lease.0.surface);
    let group = match &host {
        Some(host) => {
            let group = crate::zygote_bridge::register_group_vm(
                host.share_group.as_deref().unwrap_or_default(),
                host.image(),
                binding,
                cranos_runtime::zygote::ZygoteHostCaps::from_entry(host),
                true,
                true,
            )?;
            crate::zygote_bridge::enqueue_spawn_entry_on_binding(
                binding,
                Some(index),
                &target,
                None,
            )?;
            Some(group)
        }
        None => None,
    };
    slot.start(|| {
        (id, async move {
            let _group = group;
            let result = async {
                if host.is_some() && !has_group_home(&target).await {
                    return Err("The container image is too old for two applications.".into());
                }
                crate::svm::run_installed_with_handoff(
                    host.as_ref().unwrap_or(&target),
                    binding,
                    None,
                )
                .await
            };
            if let Err(reason) = result.await {
                crate::ended_programs::log_error(binding, &target.label, &reason);
                if !crate::live_window::is_hidden(surface) {
                    let label = target.label.clone();
                    lease.ended(alloc::vec![(label, Some(target))], &reason);
                }
            }
        })
    })?;
    Ok((id, surface))
}

fn start_guest_inner(
    entry: Option<usize>,
    temporary: bool,
    handoff: Option<OpenHandoff>,
    extra_mounts: Vec<cranos_runtime::vfs_bridge::ContainerMount>,
    profile_id: Option<String>,
) -> String {
    start_guest_as(entry, temporary, handoff, extra_mounts, profile_id, false)
}

fn start_guest_as(
    entry: Option<usize>,
    temporary: bool,
    handoff: Option<OpenHandoff>,
    extra_mounts: Vec<cranos_runtime::vfs_bridge::ContainerMount>,
    profile_id: Option<String>,
    wakes: bool,
) -> String {
    let Some(index) = entry else {
        return submit_build(r#"{"action":"window","inputs":""}"#).result_text;
    };
    let Some(mut target) = crate::live_window::catalog().get(index).cloned() else {
        return "error: unknown Linux application".into();
    };
    let ephemeral = cranos_runtime::app_model::is_ephemeral_session(&target, temporary);
    if temporary {
        target.home = None;
        target.home_dir = None;
    }
    let catalog_target = extra_mounts.is_empty();
    for mount in extra_mounts {
        let already_mounted = target
            .mounts
            .iter()
            .any(|m| m.host_path.trim_end_matches('/') == mount.host_path.trim_end_matches('/'));
        if !already_mounted
            && target.mounts.len() < cranos_runtime::vfs_bridge::MAX_CONTAINER_MOUNTS
            && !target.mounts.iter().any(|m| m.alias == mount.alias)
        {
            target.mounts.push(mount);
        }
    }
    if !ephemeral
        && handoff.is_none()
        && profile_id.is_none()
        && catalog_target
        && let Some(surface) = crate::prepare::click(index, &target)
    {
        let mut msg = String::with_capacity(24);
        write_surface_id_only_into(&mut msg, surface);
        return msg;
    }
    if !wakes {
        crate::prepare::note_opened(&target);
    }
    if crate::app_registry::shares_home(&target) {
        return start_with_shared_home(target, Some(index), handoff, profile_id, wakes)
            .unwrap_or_else(|reason| {
                let mut msg = String::with_capacity(8 + reason.len());
                write_error_prefixed_into(&mut msg, &reason);
                msg
            });
    }
    if let Some(ref group) = target.share_group
        && let Some(host_binding) = crate::zygote_bridge::find_ready_group_matching(
            group,
            target.image(),
            &target,
            matches!(handoff, Some(OpenHandoff::CopiedFile(..))),
        )
    {
        match add_to_running(host_binding, handoff.as_ref()) {
            Ok(grant_path) => {
                if let Ok((binding, app_id)) = crate::zygote_bridge::enqueue_spawn_entry_on_binding(
                    host_binding,
                    Some(index),
                    &target,
                    grant_path.as_deref(),
                ) {
                    let launches = crate::zygote_bridge::launches_of(binding, target.program());
                    let _ = crate::live_window::show_program(binding, &launches);
                    let mut msg = String::with_capacity(56 + group.len());
                    write_zygote_queued_into(&mut msg, group, u64::from(app_id), binding.surface);
                    return msg;
                }
            }
            Err(reason) => {
                // Fail closed on policy/path denial (never enqueue an empty spawn without the
                // requested document); only fall back to cold launch when the warm host exited
                // mid-flight and no longer holds a VFS lease.
                if !reason.contains("no active VFS lease") {
                    let mut msg = String::with_capacity(8 + reason.len());
                    write_error_prefixed_into(&mut msg, &reason);
                    return msg;
                }
            }
        }
    }
    let mut jobs = guests();
    let slot = if wakes {
        empty_slot(&mut jobs)
    } else {
        free_slot(&mut jobs)
    };
    let slot = match slot {
        Ok(slot) => slot,
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            return msg;
        }
    };
    let id = cranos_runtime::lifecycle::allocate_id();
    let mut lease = match crate::live_window::Lease::application_for_profile(
        id,
        index,
        target.has_persistent_home(),
        profile_id,
    ) {
        Ok(lease) => lease,
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            return msg;
        }
    };
    let surface = lease.0.surface;
    let result = slot.start(|| {
        (id, async move {
            let run = crate::svm::run_installed_with_handoff_mode(
                &target,
                lease.0,
                handoff.as_ref(),
                ephemeral,
            );
            if let Err(reason) = run.await {
                crate::ended_programs::log_error(lease.0, &target.label, &reason);
                let label = target.label.clone();
                lease.ended(alloc::vec![(label, Some(target))], &reason);
            }
        })
    });
    match result {
        Ok(_) => {
            let mut msg = String::with_capacity(48);
            write_session_queued_into(&mut msg, id, None, surface);
            msg
        }
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            msg
        }
    }
}

fn submit_build(json: &str) -> ToolOutcome {
    let action = extract_json_str_cow(json, "action").unwrap_or(Cow::Borrowed("run"));
    let error = |msg: &str| {
        let mut body = String::with_capacity(8 + msg.len());
        write_error_prefixed_into(&mut body, msg);
        ToolOutcome::plain("vm_exec".into(), "[vm_exec error]".into(), body)
    };
    let mut jobs = guests();
    let slot = &mut jobs.build;
    match action.as_ref() {
        "backends" => ToolOutcome::plain(
            "vm_exec".into(),
            String::from("[vm_exec backends]"),
            crate::build_service::backends_report(),
        ),
        "pinned" => ToolOutcome::plain(
            "vm_exec".into(),
            String::from("[vm_exec pinned]"),
            crate::build_service::pinned_builds_report(),
        ),
        "pin" => {
            let Some(id) = extract_json_u64(json, "build_id") else {
                return error("expected build_id");
            };
            match crate::build_service::pin_build(id) {
                Ok(count) => {
                    let mut display = String::with_capacity(32);
                    let mut body = String::with_capacity(48);
                    write_vm_exec_tag_into(&mut display, id, "pinned");
                    write_vm_exec_pinned_body_into(&mut body, id, count);
                    ToolOutcome::plain("vm_exec".into(), display, body)
                }
                Err(msg) => error(&msg),
            }
        }
        "unpin" => {
            let Some(id) = extract_json_u64(json, "build_id") else {
                return error("expected build_id");
            };
            match crate::build_service::unpin_build(id) {
                Ok(()) => {
                    let mut display = String::with_capacity(32);
                    let mut body = String::with_capacity(40);
                    write_vm_exec_tag_into(&mut display, id, "unpinned");
                    write_vm_exec_unpinned_body_into(&mut body, id);
                    ToolOutcome::plain("vm_exec".into(), display, body)
                }
                Err(msg) => error(&msg),
            }
        }
        "cancel" | "status" => {
            let Some(id) = extract_json_u64(json, "build_id") else {
                return error("expected build_id");
            };
            if action.as_ref() == "cancel" {
                slot.cancel(id, || cancelled(id));
            }
            let Some(ticket) = slot.lookup(id) else {
                return error("unknown or expired build_id");
            };
            completed_build("vm_exec", ticket).unwrap_or_else(|| {
                let mut display = String::with_capacity(32);
                let mut body = String::with_capacity(64);
                write_vm_exec_tag_into(&mut display, id, "running");
                write_vm_exec_running_body_into(&mut body, id, slot.polls, slot.longest_ns / 1000);
                ToolOutcome::plain("vm_exec".into(), display, body)
            })
        }
        "run" | "start" | "window" => {
            if slot.busy() {
                return error("builder busy");
            }
            if let Err(reason) = crate::session_end::may_start() {
                return error(reason);
            }
            let interactive = action.as_ref() == "window";
            let backend = match parse_build_backend(json) {
                Ok(backend) => backend,
                Err(msg) => return error(&msg),
            };
            if let Err(msg) = backend.validate_mode(interactive) {
                return error(msg);
            }
            if interactive && crate::live_window::surface() != 0 {
                return error("guest window busy");
            }
            let declared_inputs = match extract_optional_str_field(json, "inputs") {
                Ok(v) => v,
                Err(_) => return error("invalid 'inputs' parameter: expected string"),
            };
            if extract_optional_str_field(json, "kernel_output").is_err() {
                return error("invalid 'kernel_output' parameter: expected string");
            }
            let id = crate::build_service::begin_build();
            let mut lease = if interactive {
                match crate::live_window::Lease::attach(id, None) {
                    Ok(lease) => Some(lease),
                    Err(reason) => return error(reason),
                }
            } else {
                None
            };
            let receipt = match slot.start(|| {
                let payload = String::from(json);
                let files = if interactive && declared_inputs.is_none() {
                    Vec::new()
                } else {
                    crate::cranscript::ram_snapshot()
                };
                (id, async move {
                    let binding = lease.as_ref().map(|producer| producer.0);
                    let result = run_build(id, backend, &payload, files, binding).await;
                    if let Some(producer) = &mut lease
                        && result.result_text.starts_with("error:")
                    {
                        producer.failed(&result.result_text);
                    }
                    (result.display_line, result.result_text)
                })
            }) {
                Ok(r) => r,
                Err(msg) => return error(msg),
            };
            crate::kprintln!(
                "[tool] vm_exec({}) -> queued build_id={}",
                backend.as_str(),
                receipt.id
            );
            let mut display = String::with_capacity(32);
            let mut body = String::with_capacity(64);
            write_vm_exec_tag_into(&mut display, receipt.id, "queued");
            write_vm_exec_queued_body_into(&mut body, receipt.id);
            if interactive {
                append_space_surface_id_into(&mut body, crate::live_window::surface());
            }
            let mut accepted = ToolOutcome::plain("vm_exec".into(), display, body);
            if action.as_ref() == "run" {
                accepted.wait_for_build = Some(BuildReceipt {
                    tool: "vm_exec",
                    inner: receipt,
                    invocation: None,
                });
            }
            accepted
        }
        _ => error("expected run, start, window, status, cancel, pin, unpin, pinned or backends"),
    }
}

fn build_arena_err_outcome(
    resolved: String,
    build_id: u64,
    err: &str,
    arena_bytes: usize,
) -> ToolOutcome {
    let mut msg = String::with_capacity(64 + err.len());
    write_build_arena_err_into(&mut msg, build_id, err, arena_bytes);
    ToolOutcome::plain(resolved, String::from("[tool vm_exec -> error]"), msg)
}

async fn run_build(
    build_id: u64,
    backend: cranos_runtime::builder::BuildBackend,
    json_payload: &str,
    snap: Vec<(String, String)>,
    surface: Option<cranos_runtime::surface::Binding>,
) -> ToolOutcome {
    let resolved = String::from("vm_exec");
    let kernel_output = match extract_optional_str_field(json_payload, "kernel_output") {
        Ok(v) => v,
        Err(_) => {
            return build_arena_err_outcome(
                resolved,
                build_id,
                "invalid 'kernel_output' parameter: expected string",
                mem::vm_arena_used_bytes(),
            );
        }
    };
    let inputs = match extract_optional_str_field(json_payload, "inputs") {
        Ok(v) => v,
        Err(_) => {
            return build_arena_err_outcome(
                resolved,
                build_id,
                "invalid 'inputs' parameter: expected string",
                mem::vm_arena_used_bytes(),
            );
        }
    };
    let command = extract_json_str_cow(json_payload, "cmd");
    let sketch = surface.is_some() && command.is_none();
    let command = command.or(sketch.then_some(Cow::Borrowed(
        "rustc --edition 2024 --sysroot /mnt/rust -C panic=abort -C opt-level=2 \
         -C relocation-model=static -C linker=ld -C link-arg=-static \
         linux_sketch.rs -o sketch && ./sketch",
    )));
    let Some(cmd) = command.filter(|s| !s.trim().is_empty()) else {
        return ToolOutcome::plain(
            resolved,
            String::from("[tool vm_exec -> error]"),
            String::from("error: missing required 'cmd' string"),
        );
    };
    let native_spec = if backend == cranos_runtime::builder::BuildBackend::NativeProcess {
        if crate::build_service::backend_status(backend)
            != cranos_runtime::builder::BackendStatus::Available
        {
            return build_arena_err_outcome(
                resolved,
                build_id,
                backend.unavailable_error(),
                mem::vm_arena_used_bytes(),
            );
        }
        match cranos_runtime::builder::NativeBuildSpec::parse_command(&cmd) {
            Ok(spec) => spec,
            Err(msg) => {
                return build_arena_err_outcome(
                    resolved,
                    build_id,
                    &msg,
                    mem::vm_arena_used_bytes(),
                );
            }
        }
    } else {
        cranos_runtime::builder::NativeBuildSpec::default()
    };
    let kernel_output = if backend == cranos_runtime::builder::BuildBackend::NativeProcess {
        match native_spec.resolve_kernel_output(kernel_output) {
            Ok(v) => v,
            Err(msg) => {
                return build_arena_err_outcome(
                    resolved,
                    build_id,
                    &msg,
                    mem::vm_arena_used_bytes(),
                );
            }
        }
    } else {
        kernel_output
    };
    let kernel = extract_json_str_cow(json_payload, "kernel")
        .unwrap_or(Cow::Borrowed(crate::build_service::DEFAULT_LINUX_KERNEL));
    let initrd = extract_json_str_cow(json_payload, "initrd")
        .unwrap_or(Cow::Borrowed(crate::build_service::DEFAULT_LINUX_INITRD));
    let blk = extract_json_str_cow(json_payload, "blk")
        .or(Some(Cow::Borrowed(crate::build_service::DEFAULT_LINUX_BLK)));
    let cache_blk = extract_json_str_cow(json_payload, "cache_blk");
    let toolchain_blk = extract_json_str_cow(json_payload, "toolchain_blk");
    let mem_mib = extract_json_usize(json_payload, "mem_mib")
        .unwrap_or(crate::build_service::DEFAULT_LINUX_MEM_MIB);
    let disk_mib = extract_json_usize(json_payload, "disk_mib")
        .unwrap_or(crate::build_service::DEFAULT_LINUX_DISK_MIB);
    let max_exits = extract_json_usize(json_payload, "max_exits")
        .unwrap_or(crate::build_service::DEFAULT_LINUX_MAX_EXITS as usize)
        as u32;
    let reserved: &[&str] = if backend == cranos_runtime::builder::BuildBackend::NativeProcess {
        cranos_runtime::builder::NativeBuildSpec::RESERVED_INPUT_PATHS
    } else if sketch {
        &["linux_sketch.rs"]
    } else {
        &[]
    };
    // A frozen build never inherits the caller's ambient /ram snapshot.
    let inputs = if native_spec.frozen.is_some() && inputs.is_none() {
        Some(String::new())
    } else {
        inputs
    };
    let scoped = match cranos_runtime::builder::select_workspace_inputs(
        &snap,
        inputs.as_deref(),
        surface.is_some(),
        reserved,
    ) {
        Ok(entries) => entries,
        Err(msg) => {
            return build_arena_err_outcome(resolved, build_id, &msg, mem::vm_arena_used_bytes());
        }
    };
    let mut owned_entries: Vec<(String, Vec<u8>)> = Vec::with_capacity(scoped.len() + 2);
    if backend == cranos_runtime::builder::BuildBackend::LinuxGuest {
        let mut script_bytes = Vec::with_capacity(17 + cmd.len());
        script_bytes.extend_from_slice(b"#!/usr/bin/bash\n");
        script_bytes.extend_from_slice(cmd.as_bytes());
        script_bytes.push(b'\n');
        owned_entries.push((String::from(".cmd.sh"), script_bytes));
        if sketch {
            owned_entries.push((
                "linux_sketch.rs".into(),
                include_bytes!("../../../scripts/linux_sketch.rs").to_vec(),
            ));
        }
    }
    owned_entries.extend(scoped);
    let file_refs: Vec<(&str, &[u8])> = owned_entries
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_slice()))
        .collect();
    let request = crate::build_service::WorkspaceRequest {
        backend,
        files: &file_refs,
        surface: surface.map(cranos_runtime::guest::Window::Job),
        linux: crate::build_service::LinuxGuestConfig {
            kernel: &kernel,
            initrd: &initrd,
            blk: blk.as_deref(),
            cache_blk: cache_blk.as_deref(),
            toolchain_blk: toolchain_blk.as_deref(),
            mem_mib,
            disk_mib,
            max_exits,
        },
        native: native_spec,
    };
    match crate::build_service::run_workspace(request).await {
        Ok(exec) => {
            let prepared = cranos_runtime::builder::prepare_build_outputs(
                &exec.out_files,
                kernel_output.as_deref(),
            );
            if let Err(err) = crate::cranscript::ram_preflight_batch(&prepared.pending_ram_writes) {
                let mut msg = String::with_capacity(80 + err.len());
                write_build_ram_arena_err_into(
                    &mut msg,
                    build_id,
                    "/ram/out save failed",
                    err,
                    exec.arena_bytes_after,
                );
                return ToolOutcome::plain(resolved, String::from("[tool vm_exec -> error]"), msg);
            }
            if let Err(err) = crate::build_service::publish_build(
                build_id,
                exec.backend,
                exec.out_files,
                kernel_output,
            ) {
                return build_arena_err_outcome(resolved, build_id, err, exec.arena_bytes_after);
            }
            if let Err(err) = crate::cranscript::ram_commit_batch(&prepared.pending_ram_writes) {
                let _ = crate::build_service::begin_build();
                let mut msg = String::with_capacity(80 + err.len());
                write_build_ram_arena_err_into(
                    &mut msg,
                    build_id,
                    "/ram/out commit failed",
                    err,
                    exec.arena_bytes_after,
                );
                return ToolOutcome::plain(resolved, String::from("[tool vm_exec -> error]"), msg);
            }
            let out_text = prepared
                .log_tail
                .filter(|s| !s.is_empty())
                .unwrap_or(exec.fallback_log);
            let status_str = prepared.exit_status.as_str();
            outcome_pair(
                resolved,
                48,
                160 + prepared.artifact_lines.len() * 48 + out_text.len(),
                |display, report| {
                    write_vm_exec_report_into(
                        display,
                        report,
                        build_id,
                        status_str,
                        &exec.metrics,
                        &prepared.artifact_lines,
                        &out_text,
                    );
                },
            )
        }
        Err(err) => {
            let mut msg = String::with_capacity(48 + err.len());
            write_build_simple_err_into(&mut msg, build_id, &err);
            ToolOutcome::plain(resolved, String::from("[tool vm_exec -> error]"), msg)
        }
    }
}
