// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

mod common;
mod vision_fixture;

use common::{PackageFixture, SYNTH_EOS, SYNTH_EOT, TempDir, write_protocol_model_dir};
use kestrel_backend::ModelPackage;
use kestrel_model_abi::{
    KESTREL_MODEL_CAP_CHAT, KESTREL_MODEL_CAP_DRAFTER_DFLASH2, KESTREL_MODEL_CAP_QSA,
    KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS, KESTREL_MODEL_CAP_REASONING, KESTREL_MODEL_CAP_TOKENIZER,
    KESTREL_MODEL_CAP_TOOLS,
};
use kestrel_model_protocol::{
    ChatMediaInfo, ModelProtocol, OutputEvent, OutputParserOptions, ParserMode,
    validate_chat_media_plans,
};
use serde_json::json;

const PACKAGE_NAME: &str = "kestrel-model-glimmer";
const PACKAGE_VERSION: &str = "1.0.0";
const MODEL_FAMILY: &str = "muse_glimmer";
const ARCHITECTURE: &str = "MuseGlimmerForConditionalGeneration";

#[test]
fn glimmer_model_package_protocol_roundtrips_over_abi() {
    let Some(fixture) = PackageFixture::load() else {
        eprintln!("skipping Glimmer model package protocol e2e: package library unavailable");
        return;
    };
    let package = ModelPackage::load(&fixture.path).expect("load Glimmer package");
    let metadata = package.metadata();
    assert_eq!(metadata.name, PACKAGE_NAME);
    assert_eq!(metadata.package_version, PACKAGE_VERSION);
    assert_eq!(metadata.abi_major, 1);
    assert_eq!(metadata.abi_minor, 0);
    assert_eq!(metadata.model_family, MODEL_FAMILY);
    assert_eq!(metadata.architecture, ARCHITECTURE);
    assert_eq!(
        metadata.capabilities,
        KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS
            | KESTREL_MODEL_CAP_TOKENIZER
            | KESTREL_MODEL_CAP_CHAT
            | KESTREL_MODEL_CAP_TOOLS
            | KESTREL_MODEL_CAP_REASONING
    );
    assert_eq!(metadata.capabilities & KESTREL_MODEL_CAP_QSA, 0);
    assert_eq!(metadata.capabilities & KESTREL_MODEL_CAP_DRAFTER_DFLASH2, 0);

    let dir = TempDir::new("kestrel-glimmer-package-protocol");
    write_protocol_model_dir(&dir);
    let protocol = package
        .create_protocol(dir.path(), Some(&json!({})))
        .expect("create package protocol");
    let info = protocol.info().expect("model info");
    assert_eq!(info.model_family, MODEL_FAMILY);
    assert_eq!(info.architecture, ARCHITECTURE);
    assert_eq!(info.vocab_size, common::SYNTH_VOCAB as u64);
    assert_eq!(info.context_length, 64);
    assert_eq!(info.defaults.temperature, Some(1.0));
    assert_eq!(info.defaults.top_p, Some(0.95));
    assert_eq!(info.defaults.top_k, Some(64));
    assert_eq!(info.defaults.min_p, None);
    assert_eq!(info.stop_token_ids, vec![SYNTH_EOS, SYNTH_EOT]);
    assert_eq!(
        info.capabilities,
        vec!["tokenizer", "chat", "tools", "reasoning", "streaming"]
    );

    let tokens = protocol.tokenize("hello", false).expect("tokenize");
    assert!(!tokens.is_empty());
    assert_eq!(
        protocol.detokenize(&tokens, true).expect("detokenize"),
        "hello"
    );

    let request = json!({
        "messages": [{"role": "user", "content": "hello"}],
        "reasoning_effort": "low",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }]
    });
    let rendered = protocol
        .chat_render(request.as_object().expect("request object"))
        .expect("chat render");
    assert!(!rendered.open_thinking);
    assert_eq!(rendered.stop_token_ids, vec![SYNTH_EOS, SYNTH_EOT]);
    assert!(!rendered.tokens.is_empty());
    let prompt = protocol
        .detokenize(&rendered.tokens, false)
        .expect("detokenize prompt");
    assert!(prompt.contains("Reasoning strength: 8."));
    assert!(prompt.contains("<atem:function_calls>"));
    assert!(prompt.ends_with("<|start|>assistant"));

    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: false,
        request: Some(request.as_object().expect("request object").clone()),
        stop_token_ids: vec![SYNTH_EOS, SYNTH_EOT],
        stop_strings: Vec::new(),
    };
    let mut parser = protocol.create_output_parser(&options).expect("parser");
    let output_text = concat!(
        " to=self<|message|>plan<|eom|>",
        " to=get_weather<|message|><atem:function_calls>\n",
        "<atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Paris</atem:parameter></atem:invoke>\n",
        "</atem:function_calls><|eot|>"
    );
    let output_tokens = protocol
        .tokenize(output_text, false)
        .expect("tokenize output");
    let parsed = parser.push(&output_tokens, true).expect("parse output");
    assert!(parsed.has_tool_calls);
    assert!(!parsed.stopped);
    let reasoning: String = parsed
        .events
        .iter()
        .filter_map(|event| match event {
            OutputEvent::Reasoning { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "plan");
    let arguments: Vec<String> = parsed
        .events
        .iter()
        .flat_map(|event| match event {
            OutputEvent::ToolCalls { calls } => calls
                .iter()
                .map(|call| call.arguments.clone())
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        })
        .collect();
    assert_eq!(arguments.len(), 1);
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&arguments[0]).expect("arguments JSON"),
        json!({"city": "Paris"})
    );
}

#[test]
fn glimmer_model_package_protocol_media_roundtrips_over_abi() {
    let Some(fixture) = PackageFixture::load() else {
        eprintln!("skipping Glimmer package media protocol e2e: package library unavailable");
        return;
    };
    let package = ModelPackage::load(&fixture.path).expect("load Glimmer package");
    let config = vision_fixture::vision_config();
    let weights = vision_fixture::synthetic_vision_weights(&config, 0x51A7);
    let dir = TempDir::new("kestrel-glimmer-package-media-protocol");
    vision_fixture::write_vision_protocol_model_dir(&dir, &weights);
    let protocol = package
        .create_protocol(dir.path(), Some(&json!({})))
        .expect("create vision package protocol");
    let info = protocol.info().expect("model info");
    assert!(info.capabilities.contains(&"vision".to_string()));
    assert_eq!(info.capabilities.len(), 6);

    let placeholder = "<|vision_start|><|image_pad|><|vision_end|>";
    let request = json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "start "},
                {"type": "text", "text": placeholder},
                {"type": "text", "text": " end"}
            ]
        }]
    });
    let media = [ChatMediaInfo {
        media_index: 0,
        kind: 0,
        width: 20,
        height: 12,
        frame_count: 1,
        content_hash: 0x1234,
    }];
    let rendered = protocol
        .chat_render_with_media(request.as_object().expect("request object"), &media)
        .expect("package media render");
    validate_chat_media_plans(&media, &rendered.media, rendered.tokens.len())
        .expect("package media plans");
    assert_eq!(rendered.media.len(), 1);
    let plan = &rendered.media[0];
    assert_eq!(plan.grid_t, 1);
    assert_eq!((plan.grid_h, plan.grid_w), (3, 5));
    assert_eq!(plan.token_count, 15 + 2);
    assert_eq!(plan.visual_token_positions.len(), 15);
    let offset = plan.token_offset as usize;
    assert_eq!(rendered.tokens[offset], common::SYNTH_IMAGE_START);
    assert_eq!(
        rendered.tokens[offset + 1..offset + 16]
            .iter()
            .filter(|&&token| token == common::SYNTH_IMAGE)
            .count(),
        15
    );
    assert_eq!(rendered.tokens[offset + 16], common::SYNTH_IMAGE_END);
}
