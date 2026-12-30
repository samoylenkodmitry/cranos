use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{UiFingerprint, UiFingerprintHasher};

use crate::desktop::{EditorUiState, KiwixUiState, TerminalUiState, WebUiState};
use crate::ext4::DiscoveredModel;
use crate::llm_session::SessionPhase;

use super::super::shared::UiShared;
use super::super::types::ChatMessage;
use super::primitives::hash_sys_summary;

pub(in crate::ui) fn fp_discovered_models(models: &[DiscoveredModel]) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(models.len());
    for m in models {
        h.write_usize(m.vol_idx);
        h.write_u64(u64::from(m.inode));
        h.write_str(&m.path);
        h.write_str(&m.filename);
        h.write_u64(m.size_bytes);
        h.write_str(&m.arch);
        h.write_str(&m.title);
    }
    h.finish()
}

pub(in crate::ui) fn fp_chat_messages(messages: &[ChatMessage]) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(messages.len());
    for m in messages {
        h.write_bool(m.is_user);
        h.write_str(&m.text);
        h.write_str(&m.meta);
    }
    h.finish()
}

pub(in crate::ui) fn fp_chat(s: &UiShared, messages_fp: UiFingerprint) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_u64(messages_fp.0);
    h.write_u64(messages_fp.1);
    h.write_usize(s.ai_scripts.len());
    for p in &s.ai_scripts {
        h.write_str(p);
    }
    h.write_str(&s.draft);
    match s.phase {
        SessionPhase::Idle => h.write_u64(0),
        SessionPhase::Prefilling {
            done,
            total,
            kv_base,
            is_tool,
        } => {
            h.write_u64(1);
            h.write_usize(done);
            h.write_usize(total);
            h.write_usize(kv_base);
            h.write_bool(is_tool);
        }
        SessionPhase::Generating => h.write_u64(2),
    }
    h.write_bool(s.thinking);
    h.write_bool(s.tools_enabled);
    h.write_str(s.loopcd_label);
    hash_sys_summary(&mut h, &s.sys);
    h.finish()
}

pub(in crate::ui) fn fp_kiwix(kw: &KiwixUiState) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(kw.catalog.len());
    for z in &kw.catalog {
        h.write_str(&z.filename);
        h.write_u64(z.size_bytes);
    }
    h.write_str(&kw.selected_archive);
    h.write_str(&kw.mode);
    h.write_str(&kw.query);
    h.write_str(&kw.status);
    h.write_usize(kw.hits.len());
    for hit in &kw.hits {
        h.write_str(&hit.archive);
        h.write_str(&hit.path);
        h.write_str(&hit.title);
        h.write_str(hit.source);
    }
    h.write_str(&kw.article_title);
    h.write_str(&kw.article_archive);
    h.write_str(&kw.article_path);
    h.write_str(&kw.article_text);
    h.write_usize(kw.article_offset);
    h.write_usize(kw.article_total);
    h.write_usize(kw.history.len());
    h.finish()
}

pub(in crate::ui) fn fp_web(wb: &WebUiState) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_str(&wb.engine);
    h.write_str(&wb.query);
    h.write_str(&wb.status);
    h.write_str(&wb.page_url);
    h.write_str(&wb.page_text);
    match &wb.failure {
        Some(f) => {
            h.write_u64(1);
            h.write_str(f.text);
            h.write_bool(f.offline);
            h.write_str(&f.cause);
        }
        None => h.write_u64(0),
    }
    h.write_usize(wb.results.len());
    for r in &wb.results {
        h.write_str(&r.title);
        h.write_str(&r.url);
        h.write_str(&r.snippet);
        h.write_str(r.source);
    }
    h.finish()
}

pub(in crate::ui) fn fp_terminal(tm: &TerminalUiState) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_str(&tm.input);
    h.write_bool(tm.input_overflow);
    h.write_usize(tm.lines.len());
    for line in &tm.lines {
        h.write_u64(u64::from(line.kind));
        h.write_str(&line.text);
    }
    h.finish()
}

pub(in crate::ui) fn fp_editor(ed: &EditorUiState) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_str(&ed.filename);
    h.write_str(&ed.source);
    h.write_bool(ed.is_asm);
    h.write_bool(ed.dirty);
    h.write_str(&ed.output);
    h.write_bool(ed.output_ok);
    h.write_str(&ed.last_error);
    h.write_str(&ed.status);
    h.write_usize(ed.ram_files.len());
    for (p, n) in &ed.ram_files {
        h.write_str(p);
        h.write_usize(*n);
    }
    h.finish()
}

pub(in crate::ui) fn fp_models(s: &UiShared) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(s.ext4_count);
    h.write_usize(crate::exfat::volume_count());
    h.write_usize(crate::iso9660::volume_count());
    h.write_usize(s.discovered_models.len());
    for m in &s.discovered_models {
        h.write_u64(m.source as u64);
        h.write_usize(m.vol_idx);
        h.write_u64(u64::from(m.inode));
        h.write_str(&m.path);
        h.write_str(&m.filename);
        h.write_u64(m.size_bytes);
        h.write_str(&m.arch);
        h.write_str(&m.title);
    }
    h.write_opt_usize(s.active_model_idx);
    h.write_bool(s.gpu_ready);
    h.write_str(&s.gpu_status);
    match &s.loading_progress {
        Some(lp) => {
            h.write_u64(1);
            h.write_str(&lp.title);
            h.write_str(&lp.path);
            h.write_u64(lp.done_bytes);
            h.write_u64(lp.total_bytes);
            h.write_u64(lp.mb_per_sec);
            h.write_str(&lp.stage);
        }
        None => h.write_u64(0),
    }
    h.write_opt_str(s.load_error.as_deref());
    h.write_bool(s.models_scanned);
    h.finish()
}
