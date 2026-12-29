use alloc::rc::Rc;
use alloc::string::String;

use crate::llm_session::LlmSession;
use crate::ui::{ChatMessage, UiShared};
use crate::{kprintln, net, power};

pub(crate) fn start_prompt(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    session: &mut Option<LlmSession>,
    prompt: String,
    force_tools: bool,
    greedy: bool,
    max_tokens: usize,
) {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return;
    }
    let prompt_trimmed = if trimmed.len() == prompt.len() {
        prompt
    } else {
        String::from(trimmed)
    };

    let (thinking, tools_enabled) = {
        let mut s = shared.borrow_mut();
        if force_tools && s.sys.has_tools {
            s.tools_enabled = true;
        }
        if session.is_none() {
            if s.loading_progress.is_some() {
                match s.queued_prompt.enqueue(&prompt_trimmed) {
                    Ok(()) => {
                        net::set_queued_prompt_pending(true);
                        kprintln!(
                            "[llm] Queued prompt during model load ({} bytes)",
                            prompt_trimmed.len()
                        );
                        s.draft.clear();
                        s.messages.push(ChatMessage {
                            is_user: true,
                            text: prompt_trimmed,
                            meta: String::new(),
                        });
                        s.messages.push(ChatMessage {
                            is_user: false,
                            text: String::from(
                                "Prompt queued while model is loading (press Esc to cancel load).",
                            ),
                            meta: String::from("queued"),
                        });
                        s.request_scroll_to_bottom(true);
                        s.notify();
                    }
                    Err(reason) => {
                        // Preserve the user's unsent draft when one prompt is already queued.
                        kprintln!("[llm] Rejected extra queued prompt: {}", reason);
                    }
                }
                return;
            }
            s.draft.clear();
            s.messages.push(ChatMessage {
                is_user: true,
                text: prompt_trimmed,
                meta: String::new(),
            });
            s.messages.push(ChatMessage {
                is_user: false,
                text: String::from(
                    "No model is currently loaded. Click Models (F7) to pick a GGUF file from SSD.",
                ),
                meta: String::from("offline"),
            });
            s.request_scroll_to_bottom(true);
            s.notify();
            return;
        }
        s.draft.clear();
        kprintln!("[chat] User: {}", prompt_trimmed);
        s.messages.push(ChatMessage {
            is_user: true,
            text: prompt_trimmed,
            meta: String::new(),
        });
        s.messages.push(ChatMessage {
            is_user: false,
            text: String::new(),
            meta: String::from("starting..."),
        });
        s.request_scroll_to_bottom(true);
        s.notify();
        (s.thinking, s.tools_enabled)
    };

    if let Some(sess) = session.as_mut() {
        // Pre-spin Clevo CPU fan & wake P-state before starting Turn 1 prefill.
        power::pre_spin_for_workload();
        {
            let mut turn_refs = [(false, ""); 16];
            let s = shared.borrow();
            let end = s.messages.len().saturating_sub(1);
            let start = end.saturating_sub(16);
            let slice = &s.messages[start..end];
            for (dst, msg) in turn_refs[..slice.len()].iter_mut().zip(slice.iter()) {
                *dst = (msg.is_user, msg.text.as_str());
            }
            sess.start_chat(
                &turn_refs[..slice.len()],
                thinking,
                tools_enabled,
                greedy,
                max_tokens,
            );
        }
        let mut s = shared.borrow_mut();
        s.phase = sess.phase();
        s.thermal_pill = power::format_header_pill();
        s.notify();
    }
}
