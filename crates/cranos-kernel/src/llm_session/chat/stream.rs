use alloc::string::String;

use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::push_utf8_stream_with_min_reserve_into;
use cranos_runtime::kernel_session_docs_hotpath::{
    format_tool_call_id_into, parse_xml_function_call_into,
};
use cranos_runtime::vram_layout::{discard_utf8_stream, push_utf8_stream_into};

use super::super::types::*;

impl LlmSession {
    pub(in crate::llm_session) fn consume_generated_token(
        &mut self,
        tok: u32,
        piece: &mut String,
        text_min_reserve: usize,
    ) -> bool {
        let tz = &self.model.tokenizer;
        if tz.inkling2_user_id.is_some() {
            if tz.inkling2_model_id == Some(tok) {
                self.utf8_pending.clear();
                self.header_buf.clear();
                self.stream_mode = InklingStreamMode::Header;
                return false;
            }
            if tz.inkling2_content_text_id == Some(tok) {
                self.utf8_pending.clear();
                self.header_buf.clear();
                self.stream_mode = InklingStreamMode::Text;
                return false;
            }
            if tz.inkling2_content_thinking_id == Some(tok) {
                self.utf8_pending.clear();
                self.header_buf.clear();
                self.stream_mode = InklingStreamMode::Thinking;
                if self.active_thinking {
                    if piece.capacity() < piece.len().saturating_add(text_min_reserve.max(11)) {
                        piece.reserve(text_min_reserve.max(11));
                    }
                    piece.push_str("[thinking] ");
                }
                return false;
            }
            if tz.inkling2_invoke_tool_json_id == Some(tok) {
                self.utf8_pending.clear();
                self.tool_name.clear();
                self.tool_name.push_str(self.header_buf.trim());
                self.header_buf.clear();
                self.tool_json_buf.clear();
                self.stream_mode = InklingStreamMode::ToolJson;
                return false;
            }
            if tz.inkling2_end_message_id == Some(tok) {
                self.utf8_pending.clear();
                match self.stream_mode {
                    InklingStreamMode::ToolJson => {
                        let name = core::mem::take(&mut self.tool_name);
                        let json = core::mem::take(&mut self.tool_json_buf);
                        self.pending_tool_call = Some((name, json));
                        self.stream_mode = InklingStreamMode::Text;
                        return true;
                    }
                    InklingStreamMode::Thinking => {
                        if self.active_thinking {
                            piece.push_str("\n\n");
                        }
                        self.stream_mode = InklingStreamMode::Text;
                        return false;
                    }
                    _ => {
                        self.stream_mode = InklingStreamMode::Text;
                        return false;
                    }
                }
            }
        }

        if (self.active_tools || self.external_tools) && tz.tool_call_open_id.is_some() {
            if tz.tool_call_open_id == Some(tok) {
                self.utf8_pending.clear();
                self.tool_json_buf.clear();
                self.stream_mode = InklingStreamMode::QwenTool;
                return false;
            }
            if tz.tool_call_close_id == Some(tok) && self.stream_mode == InklingStreamMode::QwenTool
            {
                self.utf8_pending.clear();
                let mut raw = core::mem::take(&mut self.tool_json_buf);
                self.stream_mode = InklingStreamMode::Text;
                let parsed = crate::openai::parse_single_tool_call_body(&raw);
                raw.clear();
                self.tool_json_buf = raw;
                if let Some((name, json)) = parsed {
                    if self.external_tools {
                        let idx = self.emitted_tc_count;
                        self.emitted_tc_count += 1;
                        let mut id = String::with_capacity(24);
                        format_tool_call_id_into(self.tool_call_seq, idx, &mut id);
                        self.emitted_tool_calls
                            .push(crate::openai::EmittedToolCall {
                                id,
                                name,
                                arguments_json: json,
                            });
                        return false;
                    }
                    self.pending_tool_call = Some((name, json));
                    return true;
                }
                return false;
            }
            if self.stream_mode == InklingStreamMode::QwenTool {
                self.decode_byte_buf.clear();
                tz.decode_token_bytes_into(tok, &mut self.decode_byte_buf);
                if self.decode_byte_buf.is_empty() {
                    if !tz.is_stop_token(tok) {
                        self.tool_json_buf.push_str(tz.token_str_raw(tok));
                    }
                } else {
                    push_utf8_stream_into(
                        &mut self.utf8_pending,
                        &self.decode_byte_buf,
                        &mut self.tool_json_buf,
                    );
                }
                return false;
            }
        }

        if tz.supports_xml_tools() && !self.external_tools {
            if tz.xml_func_open_id == Some(tok) {
                self.utf8_pending.clear();
                self.tool_json_buf.clear();
                self.stream_mode = InklingStreamMode::XmlTool;
                return false;
            }
            if tz.xml_func_close_id == Some(tok) && self.stream_mode == InklingStreamMode::XmlTool {
                self.utf8_pending.clear();
                let mut raw = core::mem::take(&mut self.tool_json_buf);
                let mut name = core::mem::take(&mut self.tool_name);
                let mut json = core::mem::take(&mut self.xml_json_buf);
                self.stream_mode = InklingStreamMode::Text;
                let ok = parse_xml_function_call_into(&raw, &mut name, &mut json);
                raw.clear();
                self.tool_json_buf = raw;
                if ok {
                    self.pending_tool_call = Some((name, json));
                    return true;
                }
                name.clear();
                json.clear();
                self.tool_name = name;
                self.xml_json_buf = json;
                return false;
            }
            if self.stream_mode == InklingStreamMode::XmlTool {
                if tz.xml_param_open_id == Some(tok) {
                    self.tool_json_buf.push_str("<param");
                    return false;
                }
                if tz.xml_param_close_id == Some(tok) {
                    self.tool_json_buf.push_str("</param>");
                    return false;
                }
            }
        }

        if tz.is_qwen4
            && self.stream_mode == InklingStreamMode::Thinking
            && tz.think_end_id == Some(tok)
        {
            self.utf8_pending.clear();
            if self.active_thinking {
                piece.push_str("\n\n");
            }
            self.stream_mode = InklingStreamMode::Text;
            return false;
        }

        self.decode_byte_buf.clear();
        tz.decode_token_bytes_into(tok, &mut self.decode_byte_buf);
        if !self.decode_byte_buf.is_empty() || !self.utf8_pending.is_empty() {
            match self.stream_mode {
                InklingStreamMode::Header => push_utf8_stream_into(
                    &mut self.utf8_pending,
                    &self.decode_byte_buf,
                    &mut self.header_buf,
                ),
                InklingStreamMode::ToolJson
                | InklingStreamMode::XmlTool
                | InklingStreamMode::QwenTool => push_utf8_stream_into(
                    &mut self.utf8_pending,
                    &self.decode_byte_buf,
                    &mut self.tool_json_buf,
                ),
                InklingStreamMode::Thinking => {
                    if self.active_thinking {
                        push_utf8_stream_with_min_reserve_into(
                            &mut self.utf8_pending,
                            &self.decode_byte_buf,
                            piece,
                            text_min_reserve,
                        );
                    } else {
                        discard_utf8_stream(&mut self.utf8_pending, &self.decode_byte_buf);
                    }
                }
                InklingStreamMode::Text => push_utf8_stream_with_min_reserve_into(
                    &mut self.utf8_pending,
                    &self.decode_byte_buf,
                    piece,
                    text_min_reserve,
                ),
            }
        }
        false
    }
}
