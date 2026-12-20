// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

mod common;

use common::{
    SYNTH_BOS, SYNTH_EOS, SYNTH_EOT, SYNTH_MESSAGE, SYNTH_START, TempDir, write_protocol_model_dir,
};
use kestrel_chat::output_decoder::{AggregatedOutput, aggregate_events};
use kestrel_model_glimmer::protocol::GlimmerProtocol;
use kestrel_model_protocol::{
    ChatRenderResult, ModelProtocol, OutputEvent, OutputParserOptions, ParserMode, ProtocolError,
    ProtocolErrorKind,
};
use serde_json::{Value, json};

fn load_protocol() -> (TempDir, GlimmerProtocol) {
    let dir = TempDir::new("kestrel-glimmer-protocol");
    write_protocol_model_dir(&dir);
    let protocol = GlimmerProtocol::new(dir.path()).expect("load Glimmer protocol");
    (dir, protocol)
}

fn render(protocol: &GlimmerProtocol, payload: Value) -> Result<ChatRenderResult, ProtocolError> {
    protocol.chat_render(payload.as_object().expect("request object"))
}

fn prompt_text(protocol: &GlimmerProtocol, rendered: &ChatRenderResult) -> String {
    protocol
        .detokenize(&rendered.tokens, false)
        .expect("detokenize prompt")
}

fn sample_tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "opts": {"type": "object"},
                    "flag": {"type": "boolean"}
                },
                "required": ["city"]
            }
        }
    }])
}

#[test]
fn model_info_tokenizer_roundtrips_and_special_tokens() {
    let (_dir, protocol) = load_protocol();
    let info = protocol.info().expect("model info");
    assert_eq!(info.model_family, "muse_glimmer");
    assert_eq!(info.architecture, "MuseGlimmerForConditionalGeneration");
    assert_eq!(info.vocab_size, common::SYNTH_VOCAB as u64);
    assert_eq!(info.context_length, 64);
    assert_eq!(info.defaults.temperature, Some(1.0));
    assert_eq!(info.defaults.top_p, Some(0.95));
    assert_eq!(info.defaults.top_k, Some(64));
    assert_eq!(info.defaults.min_p, None);
    assert_eq!(info.stop_token_ids, vec![SYNTH_EOS, SYNTH_EOT]);
    assert!(info.stop_strings.is_empty());
    assert_eq!(
        info.capabilities,
        vec!["tokenizer", "chat", "tools", "reasoning", "streaming"]
    );
    assert_eq!(
        protocol.tokenizer().token_id("<|begin_of_text|>"),
        Some(SYNTH_BOS)
    );
    assert_eq!(
        protocol.tokenizer().token_id("<|end_of_text|>"),
        Some(SYNTH_EOS)
    );
    assert_eq!(
        protocol.tokenizer().token_id("<|eom|>"),
        Some(common::SYNTH_EOM)
    );
    assert_eq!(protocol.tokenizer().token_id("<|eot|>"), Some(SYNTH_EOT));
    assert_eq!(
        protocol.tokenizer().token_id("<|start|>"),
        Some(SYNTH_START)
    );
    assert_eq!(
        protocol.tokenizer().token_id("<|message|>"),
        Some(SYNTH_MESSAGE)
    );

    let special = "<|begin_of_text|>hello<|eot|>";
    let tokens = protocol.tokenize(special, false).expect("tokenize special");
    assert_eq!(tokens.first(), Some(&SYNTH_BOS));
    assert!(tokens.contains(&SYNTH_EOT));
    assert_eq!(
        protocol
            .detokenize(&tokens, false)
            .expect("detokenize keeping specials"),
        special
    );
    assert_eq!(
        protocol
            .detokenize(&tokens, true)
            .expect("detokenize skipping specials"),
        "hello"
    );
    assert_eq!(
        protocol
            .tokenize(special, true)
            .expect("tokenize add_special"),
        tokens
    );
    for text in [
        "Hello, world! 123",
        "你好，世界！",
        "fn main() {\n    let x = 1;\n}\n",
    ] {
        let tokens = protocol.tokenize(text, false).expect("tokenize text");
        assert!(!tokens.is_empty());
        assert_eq!(
            protocol
                .detokenize(&tokens, false)
                .expect("detokenize text"),
            text
        );
    }
}

#[test]
fn chat_render_default_efforts_kwargs_conflicts_and_tools() {
    let (_dir, protocol) = load_protocol();
    let rendered = render(
        &protocol,
        json!({"messages": [{"role": "user", "content": "hello"}]}),
    )
    .expect("default render");
    assert!(!rendered.open_thinking);
    assert_eq!(rendered.stop_token_ids, vec![SYNTH_EOS, SYNTH_EOT]);
    assert!(rendered.stop_strings.is_empty());
    assert_eq!(rendered.thinking_budget_max, None);
    assert_eq!(rendered.thinking_close_token_id, None);
    let prompt = prompt_text(&protocol, &rendered);
    assert!(prompt.starts_with("<|begin_of_text|>"));
    assert!(prompt.ends_with("<|start|>assistant"));
    assert!(prompt.contains(
        "You are an open source large language model trained by Meta Superintelligence Labs"
    ));
    assert!(prompt.contains("Knowledge cutoff: 2026-02-28."));
    assert!(prompt.contains("Reasoning strength: 512."));
    assert!(!prompt.contains("Current date:"));

    for (effort, strength) in [
        ("low", "8"),
        ("medium", "32"),
        ("high", "256"),
        ("xhigh", "512"),
    ] {
        let rendered = render(
            &protocol,
            json!({
                "messages": [{"role": "user", "content": "hello"}],
                "reasoning_effort": effort
            }),
        )
        .expect("effort render");
        let prompt = prompt_text(&protocol, &rendered);
        let expected = format!("Reasoning strength: {strength}.");
        assert!(prompt.contains(&expected), "{effort}: {prompt}");
    }

    let rendered = render(
        &protocol,
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {
                "reasoning_effort": "low",
                "cutoff_date": "2025-01-01",
                "current_date": "2025-02-03"
            }
        }),
    )
    .expect("kwargs render");
    let prompt = prompt_text(&protocol, &rendered);
    assert!(prompt.contains("Reasoning strength: 8."));
    assert!(prompt.contains("Knowledge cutoff: 2025-01-01."));
    assert!(prompt.contains("Current date: 2025-02-03."));

    let conflict = render(
        &protocol,
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": "low"}
        }),
    )
    .expect_err("conflicting reasoning_effort must fail");
    assert_eq!(conflict.kind, ProtocolErrorKind::InvalidArgument);

    for effort in ["off", "invalid"] {
        let error = render(
            &protocol,
            json!({
                "messages": [{"role": "user", "content": "hello"}],
                "reasoning_effort": effort
            }),
        )
        .expect_err("unsupported effort must fail");
        assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
        assert!(error.message.contains("Unsupported reasoning_effort"));
    }

    let budgeted = render(
        &protocol,
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "enable_thinking": true,
            "thinking_token_budget": 16
        }),
    )
    .expect("enable_thinking ignored by template");
    assert!(!budgeted.open_thinking);
    assert_eq!(budgeted.thinking_budget_max, None);
    assert_eq!(budgeted.thinking_close_token_id, None);

    let tools = render(
        &protocol,
        json!({
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": sample_tools()
        }),
    )
    .expect("tools render");
    let prompt = prompt_text(&protocol, &tools);
    assert!(prompt.contains("In this environment you have access to a set of tools"));
    assert!(prompt.contains("<atem:function_calls>"));
    assert!(prompt.contains("get_weather"));
    assert!(prompt.contains("Get the current weather for a city."));
    assert!(prompt.contains("additionalProperties"));

    let history = render(
        &protocol,
        json!({
            "messages": [
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "reasoning_content": "plan",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": {"city": "Paris"}}
                    }]
                },
                {"role": "tool", "name": "get_weather", "content": "sunny"},
                {"role": "user", "content": "thanks"}
            ],
            "tools": sample_tools()
        }),
    )
    .expect("history render");
    let prompt = prompt_text(&protocol, &history);
    assert!(prompt.contains("<|start|>assistant to=self<|message|>plan<|eom|>"));
    assert!(prompt.contains("<|start|>assistant to=get_weather<|message|><atem:function_calls>"));
    assert!(prompt.contains("<atem:parameter name=\"city\">Paris</atem:parameter>"));
    assert!(prompt.contains("<|start|>user<|message|>thanks<|eot|>"));
}

#[test]
fn vision_content_is_rejected_with_unsupported() {
    let (_dir, protocol) = load_protocol();
    let error = render(
        &protocol,
        json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "image", "image": "x"}, {"type": "text", "text": "describe"}]
            }]
        }),
    )
    .expect_err("image content must fail closed");
    assert_eq!(error.kind, ProtocolErrorKind::Unsupported);
    assert!(error.message.contains("vision"));
}

fn parser_options(request: Value, stop_tokens: Vec<u32>) -> OutputParserOptions {
    OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: false,
        request: Some(request.as_object().expect("request object").clone()),
        stop_token_ids: stop_tokens,
        stop_strings: Vec::new(),
    }
}

fn parse_unary(
    protocol: &GlimmerProtocol,
    text: &str,
    options: &OutputParserOptions,
) -> (Vec<OutputEvent>, bool, bool) {
    let tokens = protocol.tokenize(text, false).expect("tokenize output");
    let mut parser = protocol.create_output_parser(options).expect("parser");
    let output = parser.push(&tokens, true).expect("parse output");
    (output.events, output.stopped, output.has_tool_calls)
}

fn aggregate(events: &[OutputEvent]) -> AggregatedOutput {
    aggregate_events(events)
}

#[test]
fn output_parser_reasoning_content_tool_calls_and_incomplete_tolerance() {
    let (_dir, protocol) = load_protocol();
    let tools_request = json!({"tools": sample_tools()});
    let options = parser_options(tools_request, vec![SYNTH_EOS, SYNTH_EOT]);

    let (events, stopped, has_calls) = parse_unary(
        &protocol,
        " to=self<|message|>plan<|eom|> to=user<|message|>answer<|eot|>",
        &options,
    );
    assert!(!stopped);
    assert!(!has_calls);
    let aggregated = aggregate(&events);
    assert_eq!(aggregated.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(aggregated.content, "answer");
    assert!(matches!(
        events.first(),
        Some(OutputEvent::Reasoning { .. })
    ));
    assert!(matches!(events.last(), Some(OutputEvent::Content { .. })));

    let tool_text = concat!(
        " to=get_weather<|message|>",
        "<atem:function_calls>\n",
        "<atem:invoke name=\"get_weather\">\n",
        "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
        "<atem:parameter name=\"days\">3</atem:parameter>\n",
        "<atem:parameter name=\"opts\">{\"unit\":\"c\"}</atem:parameter>\n",
        "<atem:parameter name=\"flag\">true</atem:parameter>\n",
        "</atem:invoke>\n",
        "</atem:function_calls><|eot|>"
    );
    let (events, _stopped, has_calls) = parse_unary(&protocol, tool_text, &options);
    assert!(has_calls);
    let aggregated = aggregate(&events);
    assert_eq!(aggregated.tool_calls.len(), 1);
    assert_eq!(aggregated.tool_calls[0].index, 0);
    assert_eq!(aggregated.tool_calls[0].id, "call_0");
    assert_eq!(aggregated.tool_calls[0].name, "get_weather");
    let args: Value =
        serde_json::from_str(&aggregated.tool_calls[0].arguments).expect("argument JSON");
    assert_eq!(
        args,
        json!({"city": "Paris", "days": 3, "opts": {"unit": "c"}, "flag": true})
    );
    assert!(aggregated.content.is_empty());
    assert!(aggregated.reasoning_content.is_none());

    let multi_text = concat!(
        " to=get_weather<|message|><atem:function_calls>\n",
        "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Rome</atem:parameter></atem:invoke>\n",
        "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Oslo</atem:parameter></atem:invoke>\n",
        "</atem:function_calls><|eot|>"
    );
    let (events, _stopped, has_calls) = parse_unary(&protocol, multi_text, &options);
    assert!(has_calls);
    let aggregated = aggregate(&events);
    assert_eq!(aggregated.tool_calls.len(), 2);
    assert_eq!(aggregated.tool_calls[0].index, 0);
    assert_eq!(aggregated.tool_calls[1].index, 1);
    assert!(aggregated.tool_calls[0].arguments.contains("\"Rome\""));
    assert!(aggregated.tool_calls[1].arguments.contains("\"Oslo\""));

    let incomplete = concat!(
        " to=get_weather<|message|><atem:function_calls>\n",
        "<atem:invoke name=\"get_weather\">\n",
        "<atem:parameter name=\"city\">Paris"
    );
    let (events, _stopped, has_calls) = parse_unary(&protocol, incomplete, &options);
    assert!(has_calls);
    let aggregated = aggregate(&events);
    assert_eq!(aggregated.tool_calls.len(), 1);
    assert_eq!(aggregated.tool_calls[0].name, "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(&aggregated.tool_calls[0].arguments).expect("json"),
        json!({"city": "Paris"})
    );

    let (events, _stopped, has_calls) =
        parse_unary(&protocol, "to=user<|message|>plain answer", &options);
    assert!(!has_calls);
    assert_eq!(aggregate(&events).content, "plain answer");
}

#[test]
fn output_parser_streams_tokens_and_matches_unary_aggregate() {
    let (_dir, protocol) = load_protocol();
    let options = parser_options(json!({"tools": sample_tools()}), vec![SYNTH_EOS, SYNTH_EOT]);
    let text = concat!(
        " to=self<|message|>plan<|eom|>",
        " to=user<|message|>answer<|eot|>"
    );
    let tokens = protocol.tokenize(text, false).expect("tokenize");
    let (unary_events, _stopped, _calls) = parse_unary(&protocol, text, &options);
    let unary = aggregate(&unary_events);

    let mut parser = protocol.create_output_parser(&options).expect("parser");
    let mut streamed = Vec::new();
    for &token in &tokens {
        let output = parser.push(&[token], false).expect("push token");
        streamed.extend(output.events);
    }
    let final_output = parser.push(&[], true).expect("final flush");
    streamed.extend(final_output.events);
    let streaming = aggregate(&streamed);
    assert_eq!(streaming.reasoning_content, unary.reasoning_content);
    assert_eq!(streaming.content, unary.content);
    assert_eq!(streaming.tool_calls, unary.tool_calls);
    assert!(
        unary_events
            .iter()
            .any(|event| matches!(event, OutputEvent::Reasoning { .. }))
    );
    assert!(
        unary_events
            .iter()
            .any(|event| matches!(event, OutputEvent::Content { .. }))
    );
    let mut saw_content = false;
    for event in &streamed {
        match event {
            OutputEvent::Reasoning { .. } => assert!(!saw_content, "reasoning after content"),
            OutputEvent::Content { .. } => saw_content = true,
            OutputEvent::ToolCalls { .. } => {}
        }
    }
    let reasoning: String = streamed
        .iter()
        .filter_map(|event| match event {
            OutputEvent::Reasoning { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    let content: String = streamed
        .iter()
        .filter_map(|event| match event {
            OutputEvent::Content { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "plan");
    assert_eq!(content, "answer");
}

#[test]
fn output_parser_stop_strings_and_completion_mode() {
    let (_dir, protocol) = load_protocol();
    let request = json!({"tools": []});
    let mut options = parser_options(request.clone(), vec![SYNTH_EOS]);
    options.stop_strings = vec!["STOP".to_string()];
    let text = " to=user<|message|>hello STOPworld";
    let tokens = protocol.tokenize(text, false).expect("tokenize");
    let mut parser = protocol.create_output_parser(&options).expect("parser");
    let output = parser.push(&tokens, true).expect("push");
    assert!(output.stopped);
    let aggregated = aggregate(&output.events);
    assert_eq!(aggregated.content, "hello ");

    let completion_options = OutputParserOptions {
        mode: ParserMode::Completion,
        open_thinking: false,
        request: Some(request.as_object().expect("map").clone()),
        stop_token_ids: vec![SYNTH_EOS],
        stop_strings: Vec::new(),
    };
    let tokens = protocol.tokenize("hello world", false).expect("tokenize");
    let mut parser = protocol
        .create_output_parser(&completion_options)
        .expect("completion parser");
    let output = parser.push(&tokens, true).expect("completion push");
    assert!(!output.has_tool_calls);
    let aggregated = aggregate(&output.events);
    assert_eq!(aggregated.content, "hello world");
    assert!(aggregated.reasoning_content.is_none());
}
