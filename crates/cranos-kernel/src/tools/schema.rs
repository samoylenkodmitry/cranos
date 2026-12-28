// Built-in tool schema declarations, `ToolContext`, `ToolOutcome`, and JSON/formatting helpers.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_llm::LoopCdMode;
use cranos_runtime::kernel_pass3_drv_script_tools_cfg_hotpath::append_raw_json_array_into;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_tool_arg_bracket_err_into, write_tool_arg_status_err_into, write_tool_bracket_err_into,
    write_tool_u64_suffix_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::write_tool_arg_display_into;
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::tool_json_hotpath::{
    contains_ascii_case_insensitive, extract_json_bool as rt_extract_json_bool,
    extract_json_str_cow, extract_json_u64 as rt_extract_json_u64,
    extract_json_usize as rt_extract_json_usize, write_custom_tool_schema_into,
};
use cranos_runtime::tools_script_mload_hotpath::{
    parse_optional_json_str_field_into, write_script_outcome_body_into,
    write_script_outcome_display_into,
};

use crate::cranscript;

use super::dispatch::BuildReceipt;

pub(super) const BUILTIN_TOOLS_ENTRIES: &[&str] = &[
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

pub(super) fn tool_category(name: &str) -> &'static str {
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

pub(super) fn all_tool_entries() -> Vec<(Cow<'static, str>, &'static str, Cow<'static, str>)> {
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

pub(super) fn extract_optional_str_field(
    json: &str,
    key: &str,
) -> Result<Option<String>, &'static str> {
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

pub(super) fn parse_build_backend(
    json: &str,
) -> Result<cranos_runtime::builder::BuildBackend, String> {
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

pub(super) fn outcome_with_display(
    resolved: String,
    body: String,
    cap: usize,
    fill_display: impl FnOnce(&mut String),
) -> ToolOutcome {
    let mut display = String::with_capacity(cap);
    fill_display(&mut display);
    ToolOutcome::plain(resolved, display, body)
}

pub(super) fn outcome_pair(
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

pub(super) fn outcome_bracket_err(resolved: String, tool: &str, err: &str) -> ToolOutcome {
    outcome_pair(
        resolved,
        tool.len() + err.len() + 16,
        err.len() + 8,
        |display, body| write_tool_bracket_err_into(display, body, tool, err),
    )
}

pub(super) fn outcome_arg_bracket_err(
    resolved: String,
    tool: &str,
    arg: &str,
    err: &str,
) -> ToolOutcome {
    outcome_pair(
        resolved,
        tool.len() + arg.len() + err.len() + 20,
        err.len() + 8,
        |display, body| write_tool_arg_bracket_err_into(display, body, tool, arg, err),
    )
}

pub(super) fn outcome_arg_status_err(
    resolved: String,
    tool: &str,
    arg: &str,
    err: &str,
) -> ToolOutcome {
    outcome_pair(
        resolved,
        tool.len() + arg.len() + 24,
        err.len() + 8,
        |display, body| write_tool_arg_status_err_into(display, body, tool, arg, err),
    )
}

pub(super) fn outcome_arg_ok(resolved: String, tool: &str, arg: &str, body: String) -> ToolOutcome {
    outcome_with_display(resolved, body, tool.len() + arg.len() + 20, |display| {
        write_tool_arg_display_into(display, tool, arg, "ok");
    })
}

pub(super) fn parse_accent_color(s: &str) -> Option<(u8, u8, u8)> {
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

pub(super) fn format_script_result(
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

pub(super) fn exec_find_tools(resolved: String, json_payload: &str) -> ToolOutcome {
    let entries = all_tool_entries();
    let names_raw = extract_json_str_cow(json_payload, "names").unwrap_or(Cow::Borrowed(""));
    let query_raw = extract_json_str_cow(json_payload, "query").unwrap_or(Cow::Borrowed(""));
    let cat_raw = extract_json_str_cow(json_payload, "category").unwrap_or(Cow::Borrowed(""));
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
            msg.push_str(
                "'. Categories: hw, storage, net, web, zim, system, ui, vm, audio, boot, custom.",
            );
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
            "hw", "storage", "net", "web", "zim", "system", "ui", "vm", "audio", "boot", "custom",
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
