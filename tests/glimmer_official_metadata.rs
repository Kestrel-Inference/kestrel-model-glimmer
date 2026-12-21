// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

mod common;

// Env-gated validation against the real Muse-Glimmer-1.5-30B metadata.
//
// Set `KESTREL_TEST_META_DIR` and/or `KESTREL_TEST_TOKENIZER_DIR` to a directory
// containing `config.json`, `generation_config.json`, `tokenizer_config.json`
// and `tokenizer.json`.
// Tests skip cleanly when the variables are unset or required files are
// missing.

use std::env;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use common::PackageFixture;
use kestrel_chat::output_decoder::{AggregatedOutput, aggregate_events};
use kestrel_model_glimmer::config::{GlimmerConfig, LayerType, VisionLayerType};
use kestrel_model_glimmer::protocol::GlimmerProtocol;
use kestrel_model_protocol::{
    ChatRenderResult, ModelProtocol, OutputEvent, OutputParserOptions, ParserMode, ProtocolError,
    ProtocolErrorKind,
};
use serde_json::{Value, json};

const META_ENV: &str = "KESTREL_TEST_META_DIR";
const TOKENIZER_ENV: &str = "KESTREL_TEST_TOKENIZER_DIR";
const EXPECTED_FILES: [&str; 4] = [
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
];

const BOS_ID: u32 = 200_000;
const EOS_ID: u32 = 200_001;
const EOM_ID: u32 = 200_007;
const EOT_ID: u32 = 200_008;
const START_ID: u32 = 200_022;
const MESSAGE_ID: u32 = 200_023;
const IMAGE_ID: u32 = 200_092;
const VIDEO_ID: u32 = 200_091;

fn metadata_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for key in [META_ENV, TOKENIZER_ENV] {
        if let Some(value) = env::var_os(key).filter(|value| !value.is_empty()) {
            let path = PathBuf::from(value);
            if !candidates.contains(&path) {
                candidates.push(path);
            }
        }
    }
    if candidates.is_empty() {
        eprintln!(
            "skipping Glimmer official metadata test: neither {META_ENV} nor {TOKENIZER_ENV} is set"
        );
        return None;
    }
    for candidate in candidates {
        let missing: Vec<&str> = EXPECTED_FILES
            .iter()
            .copied()
            .filter(|name| !candidate.join(name).is_file())
            .collect();
        if missing.is_empty() {
            return Some(candidate);
        }
        eprintln!(
            "skipping Glimmer official metadata candidate {}: missing {}",
            candidate.display(),
            missing.join(", ")
        );
    }
    None
}

fn shared_protocol(dir: &Path) -> &'static GlimmerProtocol {
    static PROTOCOL: OnceLock<GlimmerProtocol> = OnceLock::new();
    PROTOCOL.get_or_init(|| {
        GlimmerProtocol::new(dir).expect("load Glimmer protocol from real metadata")
    })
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

fn aggregate(events: &[OutputEvent]) -> AggregatedOutput {
    aggregate_events(events)
}

#[test]
fn glimmer_official_metadata_config_matches_official_values() {
    let Some(dir) = metadata_dir() else {
        return;
    };
    let config = GlimmerConfig::from_dir(&dir).expect("parse real config.json");
    assert_eq!(config.model_type, "muse_glimmer");
    assert_eq!(config.architecture, "MuseGlimmerForConditionalGeneration");
    let text = &config.text;
    assert_eq!(text.vocab_size, 202_048);
    assert_eq!(text.hidden_size, 6_656);
    assert_eq!(text.intermediate_size, 19_968);
    assert_eq!(text.num_hidden_layers, 52);
    assert_eq!(text.num_attention_heads, 32);
    assert_eq!(text.num_key_value_heads, 2);
    assert_eq!(text.head_dim, 128);
    assert_eq!(text.max_position_embeddings, 1_048_576);
    assert_eq!(text.sliding_window, Some(2048));
    assert_eq!(text.rope_theta, 500_000.0);
    assert_eq!(text.rope_type, "default");
    assert_eq!(text.layer_types.len(), 52);
    assert_eq!(
        text.layer_types
            .iter()
            .filter(|kind| **kind == LayerType::FullAttention)
            .count(),
        13
    );
    assert_eq!(
        text.layer_types
            .iter()
            .filter(|kind| **kind == LayerType::SlidingAttention)
            .count(),
        39
    );
    assert_eq!(text.layer_rope_theta.len(), 52);
    assert_eq!(
        text.layer_rope_theta
            .iter()
            .filter(|theta| **theta == 0.0)
            .count(),
        13
    );
    assert_eq!(text.rms_norm_eps, 1e-5);
    assert_eq!(text.post_norm_eps, 1e-8);
    assert_eq!(text.qk_scale_factor, 3.87);
    assert!((text.output_multiplier - (0.196_116_135_138_184_04_f64 as f32)).abs() < 1e-9);
    assert_eq!(text.final_logit_softcapping, 20.0);
    assert_eq!(text.bos_token_id, BOS_ID);
    assert_eq!(text.eos_token_ids, vec![EOS_ID]);
    assert_eq!(text.pad_token_id, Some(200_018));
    assert!(!text.tie_word_embeddings);
    assert!(!text.attention_bias);
    assert_eq!(text.hidden_activation, "silu");
    assert_eq!(config.image_token_id, Some(IMAGE_ID));
    assert_eq!(config.video_token_id, Some(VIDEO_ID));
    assert_eq!(config.out_hidden_size, 6144);
    assert_eq!(config.projector_hidden_size, 4096);
    assert_eq!(config.projector_hidden_act, "gelu");
    let vision = config.vision.expect("vision config");
    assert_eq!(vision.hidden_size, 1536);
    assert_eq!(vision.intermediate_size, 8960);
    assert_eq!(vision.num_attention_heads, 16);
    assert_eq!(vision.num_hidden_layers, 50);
    assert_eq!(vision.patch_size, 14);
    assert_eq!(vision.patch_temporal, 2);
    assert_eq!(vision.merge_size, 2);
    assert_eq!(vision.pos_emb_height, 32);
    assert_eq!(vision.pos_emb_width, 32);
    assert_eq!(vision.layer_norm_eps, 1e-5);
    assert_eq!(vision.hidden_act, "gelu");
    assert_eq!(vision.layer_types.len(), 50);
    assert_eq!(
        vision
            .layer_types
            .iter()
            .filter(|kind| **kind == VisionLayerType::FullAttention)
            .count(),
        13
    );
}

#[test]
fn glimmer_official_metadata_protocol_and_package_parity() {
    let Some(dir) = metadata_dir() else {
        return;
    };
    let protocol = shared_protocol(&dir);
    let info = protocol.info().expect("model info");
    assert_eq!(info.model_family, "muse_glimmer");
    assert_eq!(info.architecture, "MuseGlimmerForConditionalGeneration");
    assert_eq!(info.vocab_size, 202_048);
    assert_eq!(info.context_length, 1_048_576);
    assert_eq!(info.defaults.temperature, Some(1.0));
    assert_eq!(info.defaults.top_p, Some(0.95));
    assert_eq!(info.defaults.top_k, Some(64));
    assert_eq!(info.defaults.min_p, None);
    assert!(info.stop_token_ids.contains(&EOS_ID));
    assert!(info.stop_token_ids.contains(&EOT_ID));
    assert!(info.stop_strings.is_empty());
    let mut expected = vec!["tokenizer", "chat", "tools", "reasoning", "streaming"];
    // The official full checkpoint also ships the vision tower. Metadata-only
    // fixtures can render media plans but cannot execute vision inference.
    let has_weights = std::fs::read_dir(&dir)
        .expect("list official checkpoint")
        .map(|entry| entry.expect("checkpoint entry").path())
        .any(|path| path.extension().is_some_and(|ext| ext == "safetensors") && path.is_file());
    if has_weights {
        expected.push("vision");
    }
    assert_eq!(info.capabilities, expected);
    let tokenizer_eos = protocol.tokenizer().eos_token_ids();
    assert!(tokenizer_eos.contains(&EOS_ID));
    assert!(tokenizer_eos.contains(&EOT_ID));

    for (token, id) in [
        ("<|begin_of_text|>", BOS_ID),
        ("<|end_of_text|>", EOS_ID),
        ("<|eom|>", EOM_ID),
        ("<|eot|>", EOT_ID),
        ("<|start|>", START_ID),
        ("<|message|>", MESSAGE_ID),
    ] {
        assert_eq!(protocol.tokenizer().token_id(token), Some(id), "{token}");
        assert_eq!(
            protocol.tokenize(token, false).expect("tokenize token"),
            vec![id],
            "{token}"
        );
    }

    let special = "<|begin_of_text|>hello<|eot|>";
    let tokens = protocol.tokenize(special, false).expect("tokenize special");
    assert_eq!(tokens.first(), Some(&BOS_ID));
    assert!(tokens.contains(&EOT_ID));
    assert_eq!(
        protocol
            .detokenize(&tokens, false)
            .expect("detokenize keep special"),
        special
    );
    assert_eq!(
        protocol
            .detokenize(&tokens, true)
            .expect("detokenize skip special"),
        "hello"
    );
    for text in [
        "Hello, world! The quick brown fox jumps over 13 lazy dogs.",
        "你好，世界！今天天气很好，我们去公园散步吧。",
        "こんにちは 🌍 café naïve 中文测试 🚀",
        "fn main() {\n    let x = vec![1, 2, 3];\n    println!(\"sum = {}\", x.iter().sum::<i32>());\n}\n",
    ] {
        let tokens = protocol
            .tokenize(text, false)
            .unwrap_or_else(|error| panic!("tokenize {text:?}: {error}"));
        assert!(!tokens.is_empty());
        assert!(tokens.iter().all(|&id| id < 202_048));
        assert_eq!(
            protocol
                .detokenize(&tokens, false)
                .unwrap_or_else(|error| panic!("detokenize {text:?}: {error}")),
            text,
            "roundtrip mismatch for {text:?}"
        );
    }

    let rendered = render(
        protocol,
        json!({"messages": [{"role": "user", "content": "hello"}]}),
    )
    .expect("default render");
    assert!(!rendered.open_thinking);
    assert_eq!(rendered.stop_token_ids, vec![EOS_ID, EOT_ID]);
    assert!(rendered.stop_strings.is_empty());
    assert_eq!(rendered.thinking_budget_max, None);
    assert_eq!(rendered.thinking_close_token_id, None);
    let prompt = prompt_text(protocol, &rendered);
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
            protocol,
            json!({
                "messages": [{"role": "user", "content": "hello"}],
                "reasoning_effort": effort
            }),
        )
        .expect("effort render");
        let prompt = prompt_text(protocol, &rendered);
        assert!(
            prompt.contains(&format!("Reasoning strength: {strength}.")),
            "{effort}"
        );
    }
    let kwargs = render(
        protocol,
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
    let prompt = prompt_text(protocol, &kwargs);
    assert!(prompt.contains("Reasoning strength: 8."));
    assert!(prompt.contains("Knowledge cutoff: 2025-01-01."));
    assert!(prompt.contains("Current date: 2025-02-03."));

    let conflict = render(
        protocol,
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": "low"}
        }),
    )
    .expect_err("conflict must fail");
    assert_eq!(conflict.kind, ProtocolErrorKind::InvalidArgument);
    for effort in ["off", "invalid"] {
        let error = render(
            protocol,
            json!({
                "messages": [{"role": "user", "content": "hello"}],
                "reasoning_effort": effort
            }),
        )
        .expect_err("unsupported effort");
        assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    }

    let tools = render(
        protocol,
        json!({
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": sample_tools()
        }),
    )
    .expect("tools render");
    let prompt = prompt_text(protocol, &tools);
    assert!(prompt.contains("In this environment you have access to a set of tools"));
    assert!(prompt.contains("<atem:function_calls>"));
    assert!(prompt.contains("get_weather"));
    assert!(prompt.contains("Get the current weather for a city."));
    assert!(prompt.contains("additionalProperties"));

    let history = render(
        protocol,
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
    let prompt = prompt_text(protocol, &history);
    assert!(prompt.contains("<|start|>assistant to=self<|message|>plan<|eom|>"));
    assert!(prompt.contains("<|start|>assistant to=get_weather<|message|><atem:function_calls>"));
    assert!(prompt.contains("<atem:parameter name=\"city\">Paris</atem:parameter>"));
    assert!(prompt.contains("<|start|>user<|message|>thanks<|eot|>"));

    let vision_error = render(
        protocol,
        json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "image", "image": "x"}, {"type": "text", "text": "describe"}]
            }]
        }),
    )
    .expect_err("vision must fail closed");
    assert_eq!(vision_error.kind, ProtocolErrorKind::Unsupported);

    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: false,
        request: Some(
            json!({"tools": sample_tools()})
                .as_object()
                .expect("request")
                .clone(),
        ),
        stop_token_ids: vec![EOS_ID, EOT_ID],
        stop_strings: Vec::new(),
    };
    let output_text = concat!(
        " to=self<|message|>plan<|eom|>",
        " to=get_weather<|message|><atem:function_calls>\n",
        "<atem:invoke name=\"get_weather\">\n",
        "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
        "<atem:parameter name=\"days\">3</atem:parameter>\n",
        "<atem:parameter name=\"opts\">{\"unit\":\"c\"}</atem:parameter>\n",
        "<atem:parameter name=\"flag\">true</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eot|>"
    );
    let output_tokens = protocol
        .tokenize(output_text, false)
        .expect("tokenize output");
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create parser");
    let parsed = parser.push(&output_tokens, true).expect("parse output");
    assert!(parsed.has_tool_calls);
    let aggregated = aggregate(&parsed.events);
    assert_eq!(aggregated.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(aggregated.tool_calls.len(), 1);
    assert_eq!(aggregated.tool_calls[0].name, "get_weather");
    let arguments: Value =
        serde_json::from_str(&aggregated.tool_calls[0].arguments).expect("arguments JSON");
    assert_eq!(
        arguments,
        json!({"city": "Paris", "days": 3, "opts": {"unit": "c"}, "flag": true})
    );

    let mut streaming_parser = protocol
        .create_output_parser(&options)
        .expect("create streaming parser");
    let mut streamed_events = Vec::new();
    for &token in &output_tokens {
        let output = streaming_parser.push(&[token], false).expect("stream push");
        streamed_events.extend(output.events);
    }
    let final_output = streaming_parser.push(&[], true).expect("stream flush");
    streamed_events.extend(final_output.events);
    let streaming = aggregate(&streamed_events);
    assert_eq!(streaming.reasoning_content, aggregated.reasoning_content);
    assert_eq!(streaming.content, aggregated.content);
    assert_eq!(streaming.tool_calls, aggregated.tool_calls);

    if let Some(fixture) = PackageFixture::load() {
        let package = kestrel_backend::ModelPackage::load(&fixture.path).expect("load package");
        let package_protocol = package
            .create_protocol(&dir, Some(&json!({})))
            .expect("create package protocol");
        let package_info = package_protocol.info().expect("package info");
        assert_eq!(package_info, info);
        let package_rendered = package_protocol
            .chat_render(
                json!({"messages": [{"role": "user", "content": "hello"}]})
                    .as_object()
                    .expect("request"),
            )
            .expect("package chat render");
        assert_eq!(package_rendered, rendered_default(protocol));
        assert_eq!(
            package_protocol
                .tokenize("hello", false)
                .expect("package tokenize"),
            protocol.tokenize("hello", false).expect("tokenize")
        );
        assert_eq!(
            package_protocol
                .detokenize(&output_tokens, false)
                .expect("package detokenize"),
            protocol
                .detokenize(&output_tokens, false)
                .expect("detokenize")
        );
    } else {
        eprintln!("note: Glimmer package parity check skipped (package library unavailable)");
    }
}

fn rendered_default(protocol: &GlimmerProtocol) -> ChatRenderResult {
    render(
        protocol,
        json!({"messages": [{"role": "user", "content": "hello"}]}),
    )
    .expect("default render")
}

#[test]
fn glimmer_official_metadata_media_plan_matches_processor_contract() {
    let Some(dir) = metadata_dir() else {
        return;
    };
    let protocol = shared_protocol(&dir);
    let placeholder = "<|vision_start|><|image_pad|><|vision_end|>";
    let request = json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe "},
                {"type": "text", "text": placeholder},
                {"type": "text", "text": " end"}
            ]
        }]
    });
    let media = [kestrel_model_protocol::ChatMediaInfo {
        media_index: 0,
        kind: 0,
        width: 1024,
        height: 768,
        frame_count: 1,
        content_hash: 0x1234,
    }];
    let rendered = ModelProtocol::chat_render_with_media(
        protocol,
        request.as_object().expect("request object"),
        &media,
    )
    .expect("official metadata media render");
    kestrel_model_protocol::validate_chat_media_plans(
        &media,
        &rendered.media,
        rendered.tokens.len(),
    )
    .expect("official media plans");
    assert_eq!(rendered.media.len(), 1);
    let plan = &rendered.media[0];
    assert_eq!(plan.kind, 0);
    assert_eq!(plan.grid_t, 1);
    assert_eq!((plan.grid_h, plan.grid_w), (27, 36));
    assert_eq!(
        (plan.grid_t as usize) * (plan.grid_h as usize) * (plan.grid_w as usize),
        972
    );
    assert_eq!(plan.token_count, 972 + 2);
    assert_eq!(plan.visual_token_positions.len(), 972);
    let offset = plan.token_offset as usize;
    assert_eq!(rendered.tokens[offset], 200_080);
    assert_eq!(rendered.tokens[offset + 1], IMAGE_ID);
    assert_eq!(rendered.tokens[offset + 1 + 972], 200_081);
    assert!(
        rendered.tokens[offset + 1..offset + 1 + 972]
            .iter()
            .all(|&token| token == IMAGE_ID)
    );
    // Text outside the image span is tokenized around the expansion.
    let prompt_text = prompt_text(protocol, &rendered);
    assert!(prompt_text.contains("<|image_start|>"));
    assert!(prompt_text.contains("<|image_end|>"));
    assert!(prompt_text.contains("describe "));
}
