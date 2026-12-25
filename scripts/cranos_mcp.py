#!/usr/bin/env python3
"""Zero-dependency stdio MCP server exposing bare-metal CranOS nodes to coding agents.

Configure via environment variables:
  CRANOS_HOST   Default CranOS node IP (e.g. 192.168.50.28)
  CRANOS_PORT   HTTP API port (default 8080)
  CRANOS_TOKEN  Optional Bearer token matching /EFI/cranos/token
"""

import json
import os
import sys
import urllib.parse

from cranos_ctl import CranosClient, discover_nodes

TOOLS = [
    {
        "name": "cranos_discover",
        "description": "Listen on UDP :9999 to auto-discover live CranOS bare-metal rescue nodes on the LAN.",
        "inputSchema": {
            "type": "object",
            "properties": {"timeout_s": {"type": "number", "default": 4.0}},
        },
    },
    {
        "name": "cranos_health",
        "description": "Read live CPU/GPU thermals, RAM, NIC speed, ESP/NTFS mounts, and active model from a CranOS node.",
        "inputSchema": {
            "type": "object",
            "properties": {"host": {"type": "string"}},
        },
    },
    {
        "name": "cranos_triage",
        "description": "Run a full non-destructive bare-metal hardware triage (NVMe SMART + Error Log, CPU MCA, PCIe ECAM AER, SMBIOS DIMMs, ACPI, GPU, UEFI Boot Entries).",
        "inputSchema": {
            "type": "object",
            "properties": {"host": {"type": "string"}},
        },
    },
    {
        "name": "cranos_tool",
        "description": "Invoke any built-in CranOS bare-metal tool (nvme_smart, hw_diag, net_diag, esp_rescue, list_files, read_file, grep_files, gpu_info, pci_list, os_tune).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string"},
                "name": {"type": "string"},
                "args": {"type": "object"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "cranos_script",
        "description": "Run CranScript code directly inside CranOS's bare-metal Ring-0 VM.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string"},
                "code": {"type": "string"},
            },
            "required": ["code"],
        },
    },
    {
        "name": "cranos_sandbox",
        "description": "Assemble and run x86_64 asm or hex in CranOS's hardware-isolated Ring-3 W^X+NX sandbox (r8=64KiB scratch, r9=65536, 4 guard pages, preemptive timeout; returns structured fault + patch_hint on #PF/#GP/#UD/#DE/#TIMEOUT).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string"},
                "code": {"type": "string"},
                "a0": {"type": "integer", "default": 0},
                "a1": {"type": "integer", "default": 0},
                "a2": {"type": "integer", "default": 0},
                "a3": {"type": "integer", "default": 0},
                "timeout_ms": {"type": "integer", "default": 100},
            },
            "required": ["code"],
        },
    },
    {
        "name": "cranos_ntfs_list",
        "description": "List files and directories on a Windows NTFS partition directly over bare-metal NVMe (e.g. /ntfs or /ntfs0/Windows).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string"},
                "path": {"type": "string", "default": "/ntfs"},
            },
        },
    },
    {
        "name": "cranos_pull_file",
        "description": "Download a file from ext4, Windows NTFS (/ntfs0/...), FAT32 ESP (/esp/...), or /ram/... to a local path over Gigabit HTTP.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string"},
                "remote_path": {"type": "string"},
                "local_out": {"type": "string"},
            },
            "required": ["remote_path", "local_out"],
        },
    },
    {
        "name": "cranos_esp_list",
        "description": "List files on the target machine's FAT32 EFI System Partition.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string"},
                "path": {"type": "string", "default": "/EFI"},
            },
        },
    },
    {
        "name": "cranos_esp_write",
        "description": "Safely repair a config file on the FAT32 EFI System Partition (automatic .BAK backup + NVMe readback verification; requires confirm=true).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string"},
                "path": {"type": "string"},
                "content": {"type": "string"},
                "confirm": {"type": "boolean"},
            },
            "required": ["path", "content", "confirm"],
        },
    },
    {
        "name": "cranos_pcap",
        "description": "Capture raw Ethernet wire frames in promiscuous mode and save a Wireshark-compatible .pcap file locally.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string"},
                "local_out": {"type": "string"},
                "ms": {"type": "integer", "default": 2000},
            },
            "required": ["local_out"],
        },
    },
    {
        "name": "cranos_boot_entries",
        "description": "List UEFI NVRAM BootOrder entries and BootCurrent on the target machine.",
        "inputSchema": {
            "type": "object",
            "properties": {"host": {"type": "string"}},
        },
    },
    {
        "name": "cranos_reboot",
        "description": "Cleanly reboot the target machine (optionally setting UEFI BootNext to a 4-digit hex entry id like '0003'). Open programs save and end first. CranOS gives up after 75 seconds in which nothing closed and no person used the computer. The answer names the open programs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string"},
                "entry": {"type": "string"},
                "force": {"type": "boolean", "description": "Do not wait for open programs. Their unsaved work is lost."},
            },
        },
    },
]


def make_client(args: dict) -> CranosClient:
    host = args.get("host") or os.environ.get("CRANOS_HOST") or "192.168.50.28"
    port = int(os.environ.get("CRANOS_PORT", "8080"))
    return CranosClient(host, port, os.environ.get("CRANOS_TOKEN"))


def handle_tool(name: str, args: dict) -> str:
    if name == "cranos_discover":
        return json.dumps(discover_nodes(float(args.get("timeout_s", 4.0))), indent=2)
    c = make_client(args)
    if name == "cranos_health":
        return c.get("/health")[0].decode("utf-8", errors="replace")
    if name == "cranos_triage":
        return c.get("/triage", timeout=25)[0].decode("utf-8", errors="replace")
    if name == "cranos_tool":
        _, body = c.post_json("/tool", {"name": args["name"], "args": args.get("args", {})}, timeout=45)
        return body
    if name == "cranos_script":
        _, body = c.post_json("/script", {"code": args["code"]}, timeout=30)
        return body
    if name == "cranos_sandbox":
        _, body = c.post_json(
            "/sandbox",
            {
                "code": args["code"],
                "a0": int(args.get("a0", 0)),
                "a1": int(args.get("a1", 0)),
                "a2": int(args.get("a2", 0)),
                "a3": int(args.get("a3", 0)),
                "timeout_ms": int(args.get("timeout_ms", 100)),
            },
            timeout=15,
        )
        return body
    if name == "cranos_ntfs_list":
        enc = urllib.parse.quote(args.get("path", "/ntfs"), safe="/:")
        return c.get(f"/ntfs/list?path={enc}")[0].decode("utf-8", errors="replace")
    if name == "cranos_pull_file":
        n = c.pull_file(args["remote_path"], args["local_out"])
        return json.dumps({"ok": True, "bytes": n, "local_out": args["local_out"]})
    if name == "cranos_esp_list":
        enc = urllib.parse.quote(args.get("path", "/EFI"), safe="/:")
        return c.get(f"/esp/list?path={enc}")[0].decode("utf-8", errors="replace")
    if name == "cranos_esp_write":
        _, body = c.post_json(
            "/esp/write",
            {"path": args["path"], "content": args["content"], "confirm": bool(args.get("confirm"))},
        )
        return body
    if name == "cranos_pcap":
        ms = int(args.get("ms", 2000))
        raw, hdrs = c.get(f"/capture.pcap?ms={ms}", timeout=15)
        with open(args["local_out"], "wb") as f:
            f.write(raw)
        return json.dumps({"ok": True, "bytes": len(raw), "packets": hdrs.get("X-Pcap-Packets"), "local_out": args["local_out"]})
    if name == "cranos_boot_entries":
        return c.get("/boot/entries")[0].decode("utf-8", errors="replace")
    if name == "cranos_reboot":
        payload = {key: args[key] for key in ("entry", "force") if args.get(key)}
        return json.dumps(c.end_session("/reboot", payload))
    raise ValueError(f"unknown tool: {name}")


def send_msg(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}
        if method == "initialize":
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "cranos-mcp", "version": "0.11.0"},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            send_msg({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            tname = params.get("name", "")
            targs = params.get("arguments") or {}
            try:
                text = handle_tool(tname, targs)
                send_msg({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": text}], "isError": False},
                })
            except Exception as e:
                send_msg({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True},
                })
        elif req_id is not None:
            send_msg({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })


if __name__ == "__main__":
    main()
