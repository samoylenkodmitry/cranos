//! Pure-safe `#![no_std]` hot-path helpers for `build_service`, `driver_service`,
//! `vr_spatial_workspace`, `intents`, `dock_ui`, and `audio` (Pass 3).

#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;

use crate::kernel_vr_drv_build_desk_hotpath::append_capped_compiler_log_into;

/// Reuses an existing `compiler_log` buffer in place while normalizing trailing whitespace
/// and appending linker `stdout`/`stderr` chunks with exact byte parity against rebuilding
/// a new combined log via [`append_capped_compiler_log_into`].
pub fn finalize_combined_build_log_in_place(
    mut compiler_log: String,
    linker_stdout: &[u8],
    linker_stderr: &[u8],
) -> String {
    let trimmed_len = compiler_log.trim_end().len();
    compiler_log.truncate(trimmed_len);
    if trimmed_len > 0 {
        compiler_log.push('\n');
    }
    if !linker_stdout.is_empty() || !linker_stderr.is_empty() {
        let extra = linker_stdout
            .len()
            .saturating_add(linker_stderr.len())
            .saturating_add(2);
        compiler_log.reserve(extra);
        append_capped_compiler_log_into(&mut compiler_log, linker_stdout, usize::MAX);
        append_capped_compiler_log_into(&mut compiler_log, linker_stderr, usize::MAX);
    }
    if compiler_log.ends_with('\n') {
        compiler_log.pop();
    }
    compiler_log
}

/// Retires completed replies for `service_name` into a bounded FIFO ring, allocating at most
/// one shared [`Arc<str>`] for the service name across the entire batch (zero allocations
/// when `replies` is empty or `max_retained == 0`).
pub fn retire_replies_shared<T>(
    retired: &mut VecDeque<(Arc<str>, T)>,
    max_retained: usize,
    service_name: &str,
    replies: impl IntoIterator<Item = T>,
) {
    if max_retained == 0 {
        return;
    }
    let mut shared_name: Option<Arc<str>> = None;
    for reply in replies {
        let key = match &shared_name {
            Some(existing) => Arc::clone(existing),
            None => {
                let arc: Arc<str> = Arc::from(service_name);
                shared_name = Some(Arc::clone(&arc));
                arc
            }
        };
        while retired.len() >= max_retained {
            let _ = retired.pop_front();
        }
        retired.push_back((key, reply));
    }
}

/// Searches `retired` from newest to oldest for a reply matching `service_name` and `pred`.
#[inline]
pub fn find_retired_reply_shared<'a, T>(
    retired: &'a VecDeque<(Arc<str>, T)>,
    service_name: &str,
    mut pred: impl FnMut(&T) -> bool,
) -> Option<&'a T> {
    retired
        .iter()
        .rev()
        .find(|(name, rep)| name.as_ref() == service_name && pred(rep))
        .map(|(_, rep)| rep)
}

/// Appends `" (minimized)"` directly onto an owned dock label `String` in place, matching
/// `format_minimized_name` byte-for-byte without allocating a second `String`.
#[inline]
pub fn append_minimized_suffix_in_place(label: &mut String) {
    label.push_str(" (minimized)");
}

/// Overwrites `dst` with `a + b` while reusing `dst`'s existing heap capacity whenever it fits.
#[inline]
pub fn assign_join2_reusing_capacity(dst: &mut String, a: &str, b: &str) {
    dst.clear();
    let total = a.len().saturating_add(b.len());
    if dst.capacity() < total {
        dst.reserve(total - dst.capacity());
    }
    dst.push_str(a);
    dst.push_str(b);
}

/// Overwrites `dst` with `a + b + c` while reusing `dst`'s existing heap capacity whenever it fits.
#[inline]
pub fn assign_join3_reusing_capacity(dst: &mut String, a: &str, b: &str, c: &str) {
    dst.clear();
    let total = a.len().saturating_add(b.len()).saturating_add(c.len());
    if dst.capacity() < total {
        dst.reserve(total - dst.capacity());
    }
    dst.push_str(a);
    dst.push_str(b);
    dst.push_str(c);
}

/// Computes an exact upper-bound byte capacity for a single-pass `ET_REL` probe ELF64 buffer
/// built by `build_probe_elf64_rel_into`.
#[inline]
pub const fn probe_elf64_rel_capacity(
    text_len: usize,
    rodata_len: usize,
    sym_count: usize,
    rela_count: usize,
) -> usize {
    // 64B ELF header + 8 section headers (512B) + shstrtab (64B) + padded sections +
    // symtab (24B per entry + null) + strtab (~32B per sym) + rela (24B per entry).
    640usize
        .saturating_add(text_len)
        .saturating_add(rodata_len)
        .saturating_add(sym_count.saturating_mul(64))
        .saturating_add(rela_count.saturating_mul(24))
}
