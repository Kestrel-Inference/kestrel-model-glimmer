// SPDX-License-Identifier: Apache-2.0

//! Streaming output parser for Muse-Glimmer assistant output.
//!
//! Generated text follows the tokenizer_config `response_template`:
//! recipient headers `to=<recipient><|message|>` introduce reasoning
//! (`to=self`, closed by `<|eom|>`), content (`to=user`/`to=commentary`), or
//! tool-call (`to=<tool name>`) blocks containing ATEM `<atem:invoke>` /
//! `<atem:parameter>` markup. Blocks are parsed incrementally into ordered
//! `reasoning`, `content`, and `toolCalls` events, with schema-typed JSON
//! parameter arguments and incomplete-tail tolerance on final flush.

use std::sync::Arc;

use kestrel_chat::output_decoder::OutputDecoder;
use kestrel_chat::tokenizer::TokenizerWrapper;
use kestrel_model_protocol::{OutputEvent, OutputParser, ParserMode, ParserOutput, ProtocolError};
use serde_json::Value;

use super::template::{STOP_END_OF_TEXT, STOP_EOM, STOP_EOT};

mod atem;
use atem::{InvokeParse, ParsedToolCall, parse_invoke_at};

const START_MARKER: &str = "<|start|>";
const START_ANCHOR: &str = "<|start|>assistant";
const MESSAGE_MARKER: &str = "<|message|>";
const ATEM_WRAPPER_OPEN: &str = "<atem:function_calls>";
const ATEM_WRAPPER_CLOSE: &str = "</atem:function_calls>";
const ATEM_INVOKE_PREFIX: &str = "<atem:invoke";
const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
const ATEM_PARAMETER_PREFIX: &str = "<atem:parameter";
const ATEM_PARAMETER_CLOSE: &str = "</atem:parameter>";
const ASCII_WHITESPACE_LIMIT: usize = 256;

const CLOSE_MARKERS: [&str; 3] = [STOP_EOM, STOP_EOT, STOP_END_OF_TEXT];
const CONTENT_MARKERS: [&str; 6] = [
    STOP_EOM,
    STOP_EOT,
    STOP_END_OF_TEXT,
    ATEM_WRAPPER_OPEN,
    ATEM_WRAPPER_CLOSE,
    ATEM_INVOKE_PREFIX,
];

enum ParserState {
    Boundary(String),
    Reasoning(String),
    Content {
        buffer: String,
        tool_recipient: bool,
    },
}

enum BoundaryAction {
    Stay,
    ToReasoning,
    ToContent { tool: bool },
}

enum SimpleAction {
    Stay,
    ToBoundary,
}

enum BlockKind {
    Reasoning,
    Content,
    Tool,
}

pub(crate) struct GlimmerOutputParser {
    decoder: OutputDecoder,
    mode: ParserMode,
    tools: Vec<Value>,
    state: ParserState,
    tool_call_count: usize,
    has_tool_calls: bool,
    finished: bool,
}

impl GlimmerOutputParser {
    pub(crate) fn new(
        tokenizer: Arc<TokenizerWrapper>,
        mode: ParserMode,
        _open_thinking: bool,
        tools: Vec<Value>,
        stop_tokens: Vec<u32>,
        stop_strings: Vec<String>,
    ) -> Self {
        Self {
            decoder: OutputDecoder::new(tokenizer, stop_tokens, stop_strings),
            mode,
            tools,
            state: ParserState::Boundary(String::new()),
            tool_call_count: 0,
            has_tool_calls: false,
            finished: false,
        }
    }

    fn feed(
        &mut self,
        delta: &str,
        final_flush: bool,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), ProtocolError> {
        match &mut self.state {
            ParserState::Boundary(buffer) => buffer.push_str(delta),
            ParserState::Reasoning(buffer) => buffer.push_str(delta),
            ParserState::Content { buffer, .. } => buffer.push_str(delta),
        }
        self.process_state(final_flush, events)
    }

    fn process_state(
        &mut self,
        final_flush: bool,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), ProtocolError> {
        loop {
            let state = std::mem::replace(&mut self.state, ParserState::Boundary(String::new()));
            match state {
                ParserState::Boundary(mut buffer) => {
                    match process_boundary(&mut buffer, final_flush) {
                        BoundaryAction::Stay => {
                            self.state = ParserState::Boundary(buffer);
                            return Ok(());
                        }
                        BoundaryAction::ToReasoning => {
                            self.state = ParserState::Reasoning(buffer);
                        }
                        BoundaryAction::ToContent { tool } => {
                            self.state = ParserState::Content {
                                buffer,
                                tool_recipient: tool,
                            };
                        }
                    }
                }
                ParserState::Reasoning(mut buffer) => {
                    match process_reasoning(&mut buffer, final_flush, events) {
                        SimpleAction::Stay => {
                            self.state = ParserState::Reasoning(buffer);
                            return Ok(());
                        }
                        SimpleAction::ToBoundary => {
                            self.state = ParserState::Boundary(buffer);
                        }
                    }
                }
                ParserState::Content {
                    buffer: mut content,
                    tool_recipient,
                } => {
                    match self.process_content(&mut content, tool_recipient, final_flush, events)? {
                        SimpleAction::Stay => {
                            self.state = ParserState::Content {
                                buffer: content,
                                tool_recipient,
                            };
                            return Ok(());
                        }
                        SimpleAction::ToBoundary => {
                            self.state = ParserState::Boundary(content);
                        }
                    }
                }
            }
        }
    }

    fn process_content(
        &mut self,
        buffer: &mut String,
        tool_recipient: bool,
        final_flush: bool,
        events: &mut Vec<OutputEvent>,
    ) -> Result<SimpleAction, ProtocolError> {
        let mut pending_calls: Vec<ParsedToolCall> = Vec::new();
        loop {
            if buffer.is_empty() {
                self.flush_calls(&mut pending_calls, events)?;
                return Ok(SimpleAction::Stay);
            }
            let Some((pos, marker)) = find_earliest_marker(buffer, &CONTENT_MARKERS) else {
                if final_flush {
                    let text = std::mem::take(buffer);
                    self.push_content(text, tool_recipient, &mut pending_calls, events)?;
                } else {
                    let hold = suffix_prefix_len(buffer, &CONTENT_MARKERS);
                    let emit_len = buffer.len() - hold;
                    if emit_len > 0 {
                        let text = buffer[..emit_len].to_string();
                        buffer.drain(..emit_len);
                        self.push_content(text, tool_recipient, &mut pending_calls, events)?;
                    }
                }
                self.flush_calls(&mut pending_calls, events)?;
                return Ok(SimpleAction::Stay);
            };
            if pos > 0 {
                let text = buffer[..pos].to_string();
                buffer.drain(..pos);
                self.push_content(text, tool_recipient, &mut pending_calls, events)?;
                continue;
            }
            if marker == ATEM_INVOKE_PREFIX {
                match parse_invoke_at(buffer, final_flush, &self.tools) {
                    InvokeParse::Complete { consumed, call } => {
                        buffer.drain(..consumed);
                        pending_calls.push(call);
                    }
                    InvokeParse::Incomplete => {
                        self.flush_calls(&mut pending_calls, events)?;
                        return Ok(SimpleAction::Stay);
                    }
                    InvokeParse::NotAnInvoke => {
                        let len = ATEM_INVOKE_PREFIX.len().min(buffer.len());
                        let text = buffer[..len].to_string();
                        buffer.drain(..len);
                        self.push_content(text, tool_recipient, &mut pending_calls, events)?;
                    }
                }
                continue;
            }
            if marker == ATEM_WRAPPER_OPEN || marker == ATEM_WRAPPER_CLOSE {
                buffer.drain(..marker.len());
                continue;
            }
            buffer.drain(..marker.len());
            self.flush_calls(&mut pending_calls, events)?;
            return Ok(SimpleAction::ToBoundary);
        }
    }

    fn push_content(
        &mut self,
        text: String,
        tool_recipient: bool,
        pending_calls: &mut Vec<ParsedToolCall>,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), ProtocolError> {
        if text.is_empty() || (tool_recipient && text.trim().is_empty()) {
            return Ok(());
        }
        self.flush_calls(pending_calls, events)?;
        events.push(OutputEvent::Content { text });
        Ok(())
    }

    fn flush_calls(
        &mut self,
        pending_calls: &mut Vec<ParsedToolCall>,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), ProtocolError> {
        if pending_calls.is_empty() {
            return Ok(());
        }
        self.has_tool_calls = true;
        let mut deltas = Vec::with_capacity(pending_calls.len());
        for call in pending_calls.drain(..) {
            let index = u32::try_from(self.tool_call_count)
                .map_err(|_| ProtocolError::internal("tool call index overflow"))?;
            self.tool_call_count += 1;
            deltas.push(call.into_delta(index));
        }
        events.push(OutputEvent::ToolCalls { calls: deltas });
        Ok(())
    }
}

impl OutputParser for GlimmerOutputParser {
    fn push(&mut self, tokens: &[u32], final_flush: bool) -> Result<ParserOutput, ProtocolError> {
        let mut events = Vec::new();
        if self.finished {
            return Ok(ParserOutput {
                events,
                stopped: self.decoder.stopped(),
                has_tool_calls: self.has_tool_calls,
            });
        }
        if self.mode == ParserMode::Completion {
            self.push_completion(tokens, final_flush, &mut events)?;
        } else {
            self.push_chat(tokens, final_flush, &mut events)?;
        }
        Ok(ParserOutput {
            events,
            stopped: self.decoder.stopped(),
            has_tool_calls: self.has_tool_calls,
        })
    }
}

impl GlimmerOutputParser {
    fn push_chat(
        &mut self,
        tokens: &[u32],
        final_flush: bool,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), ProtocolError> {
        for &token in tokens {
            if self.decoder.stopped() {
                break;
            }
            let delta = self
                .decoder
                .push_token(token)
                .map_err(ProtocolError::from)?;
            let stopped_now = self.decoder.stopped();
            if let Some(text) = delta
                && !text.is_empty()
            {
                self.feed(&text, stopped_now, events)?;
            }
            if stopped_now {
                self.finished = true;
                break;
            }
        }
        if final_flush && !self.finished {
            let delta = self.decoder.finish().map_err(ProtocolError::from)?;
            if let Some(text) = delta
                && !text.is_empty()
            {
                self.feed(&text, true, events)?;
            } else {
                self.feed("", true, events)?;
            }
            self.finished = true;
        }
        Ok(())
    }

    fn push_completion(
        &mut self,
        tokens: &[u32],
        final_flush: bool,
        events: &mut Vec<OutputEvent>,
    ) -> Result<(), ProtocolError> {
        for &token in tokens {
            if self.decoder.stopped() {
                break;
            }
            let delta = self
                .decoder
                .push_token(token)
                .map_err(ProtocolError::from)?;
            let stopped_now = self.decoder.stopped();
            if let Some(text) = delta
                && !text.is_empty()
            {
                events.push(OutputEvent::Content { text });
            }
            if stopped_now {
                self.finished = true;
                break;
            }
        }
        if final_flush && !self.finished {
            if let Some(text) = self.decoder.finish().map_err(ProtocolError::from)?
                && !text.is_empty()
            {
                events.push(OutputEvent::Content { text });
            }
            self.finished = true;
        }
        Ok(())
    }
}

fn process_reasoning(
    buffer: &mut String,
    final_flush: bool,
    events: &mut Vec<OutputEvent>,
) -> SimpleAction {
    if let Some((pos, marker)) = find_earliest_marker(buffer, &CLOSE_MARKERS) {
        if pos > 0 {
            events.push(OutputEvent::Reasoning {
                text: buffer[..pos].to_string(),
            });
            buffer.drain(..pos);
        }
        buffer.drain(..marker.len());
        return SimpleAction::ToBoundary;
    }
    if final_flush {
        if !buffer.is_empty() {
            events.push(OutputEvent::Reasoning {
                text: std::mem::take(buffer),
            });
        }
        return SimpleAction::Stay;
    }
    let hold = suffix_prefix_len(buffer, &CLOSE_MARKERS);
    let emit_len = buffer.len() - hold;
    if emit_len > 0 {
        events.push(OutputEvent::Reasoning {
            text: buffer[..emit_len].to_string(),
        });
        buffer.drain(..emit_len);
    }
    SimpleAction::Stay
}

fn process_boundary(buffer: &mut String, final_flush: bool) -> BoundaryAction {
    loop {
        trim_leading_whitespace(buffer);
        if buffer.is_empty() {
            return BoundaryAction::Stay;
        }
        if buffer.starts_with(START_ANCHOR) {
            buffer.drain(..START_ANCHOR.len());
            continue;
        }
        if !final_flush && START_ANCHOR.starts_with(buffer.as_str()) {
            return BoundaryAction::Stay;
        }
        if buffer.starts_with(START_MARKER) {
            buffer.drain(..START_MARKER.len());
            continue;
        }
        if buffer.starts_with("to=") {
            if let Some((kind, header_len)) = parse_block_header(buffer) {
                let tool = matches!(kind, BlockKind::Tool);
                let remainder = buffer[header_len..].to_string();
                *buffer = remainder;
                return match kind {
                    BlockKind::Reasoning => BoundaryAction::ToReasoning,
                    BlockKind::Content => BoundaryAction::ToContent { tool: false },
                    BlockKind::Tool => BoundaryAction::ToContent { tool },
                };
            }
            if final_flush || buffer.contains('\n') || buffer.len() > ASCII_WHITESPACE_LIMIT {
                return BoundaryAction::ToContent { tool: false };
            }
            return BoundaryAction::Stay;
        }
        if !final_flush && "to=".starts_with(buffer.as_str()) {
            return BoundaryAction::Stay;
        }
        return BoundaryAction::ToContent { tool: false };
    }
}

fn trim_leading_whitespace(buffer: &mut String) {
    let trimmed = buffer.trim_start_matches(|character: char| character.is_ascii_whitespace());
    if trimmed.len() != buffer.len() {
        let rest = trimmed.to_string();
        *buffer = rest;
    }
}

fn parse_block_header(buffer: &str) -> Option<(BlockKind, usize)> {
    let rest = buffer.strip_prefix("to=")?;
    let marker_pos = rest.find(MESSAGE_MARKER)?;
    let recipient = &rest[..marker_pos];
    if recipient.is_empty()
        || recipient
            .chars()
            .any(|character| character.is_whitespace() || character == '<' || character == '>')
    {
        return None;
    }
    let kind = match recipient {
        "self" => BlockKind::Reasoning,
        "user" | "commentary" => BlockKind::Content,
        _ => BlockKind::Tool,
    };
    let header_len = "to=".len() + marker_pos + MESSAGE_MARKER.len();
    Some((kind, header_len))
}

fn find_earliest_marker<'a>(buffer: &str, markers: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut chosen: Option<(usize, &'a str)> = None;
    for &marker in markers {
        let Some(pos) = buffer.find(marker) else {
            continue;
        };
        match chosen {
            Some((best_pos, _)) if pos >= best_pos => {}
            _ => chosen = Some((pos, marker)),
        }
    }
    chosen
}

fn suffix_prefix_len(buffer: &str, markers: &[&str]) -> usize {
    let max_marker = markers.iter().map(|marker| marker.len()).max().unwrap_or(0);
    let max = max_marker.saturating_sub(1).min(buffer.len());
    for length in (1..=max).rev() {
        let start = buffer.len() - length;
        if !buffer.is_char_boundary(start) {
            continue;
        }
        if markers
            .iter()
            .any(|marker| marker.starts_with(&buffer[start..]))
        {
            return length;
        }
    }
    0
}
