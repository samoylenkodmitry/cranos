use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::kernel_pass3_drv_script_tools_cfg_hotpath::append_raw_json_array_into;
use cranos_runtime::tool_json_hotpath::{extract_json_str_cow, write_custom_tool_schema_into};

use crate::cranscript;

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

pub(super) const CORE_TOOL_NAMES: &[&str] = &[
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
