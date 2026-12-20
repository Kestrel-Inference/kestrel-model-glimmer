// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Muse-Glimmer protocol media rendering tests: host sanitized placeholder
//! expansion, official image prompt layout, plans, multi-image ordering,
//! video/audio/malformed errors, text-only byte identity and capability
//! detection.

mod common;
mod vision_fixture;

use common::{SYNTH_BOS, SYNTH_IMAGE, SYNTH_IMAGE_END, SYNTH_IMAGE_START, TempDir};
use kestrel_model_glimmer::protocol::GlimmerProtocol;
use kestrel_model_glimmer::vision::MEDIA_PLACEHOLDER;
use kestrel_model_protocol::{
    ChatMediaInfo, ModelProtocol, ProtocolErrorKind, validate_chat_media_plans,
};
use serde_json::{Map, Value, json};
use vision_fixture::{
    synthetic_vision_weights, vision_config, vision_config_value, write_vision_protocol_model_dir,
};

fn vision_protocol() -> (TempDir, GlimmerProtocol) {
    let config = vision_config();
    let weights = synthetic_vision_weights(&config, 0x51A7);
    let dir = TempDir::new("kestrel-glimmer-vision-protocol");
    write_vision_protocol_model_dir(&dir, &weights);
    let protocol = GlimmerProtocol::new(dir.path()).expect("load vision protocol");
    (dir, protocol)
}

fn info(media_index: u32, width: u32, height: u32) -> ChatMediaInfo {
    ChatMediaInfo {
        media_index,
        kind: 0,
        width,
        height,
        frame_count: 1,
        content_hash: 0x1000 + u64::from(media_index),
    }
}

fn sanitized_request(placeholders: usize) -> Map<String, Value> {
    let mut parts = vec![json!({"type": "text", "text": "start "})];
    for index in 0..placeholders {
        parts.push(json!({"type": "text", "text": MEDIA_PLACEHOLDER}));
        if index + 1 < placeholders {
            parts.push(json!({"type": "text", "text": " middle "}));
        }
    }
    parts.push(json!({"type": "text", "text": " end"}));
    let mut request = Map::new();
    request.insert(
        "messages".to_string(),
        json!([{"role": "user", "content": parts}]),
    );
    request
}

fn assert_single_plan(
    protocol: &GlimmerProtocol,
    rendered: &kestrel_model_protocol::ChatRenderResult,
    plan_index: usize,
    width: u32,
    height: u32,
) {
    let vision = protocol.config().vision.as_ref().expect("vision config");
    let grid =
        kestrel_model_glimmer::vision::plan_vision_grid(vision, width as usize, height as usize)
            .expect("grid");
    let plan = &rendered.media[plan_index];
    let visual = grid.num_merged_tokens();
    assert_eq!(plan.kind, 0);
    assert_eq!(plan.grid_t, 1);
    assert_eq!(plan.grid_h as usize, grid.merged_h);
    assert_eq!(plan.grid_w as usize, grid.merged_w);
    assert_eq!(
        (plan.grid_t as usize) * (plan.grid_h as usize) * (plan.grid_w as usize),
        visual
    );
    assert_eq!(plan.visual_token_positions.len(), visual);
    let offset = plan.token_offset as usize;
    assert_eq!(plan.token_count as usize, visual + 2);
    assert_eq!(
        plan.visual_token_positions,
        ((offset + 1) as u32..(offset + 1 + visual) as u32).collect::<Vec<u32>>()
    );
    assert_eq!(rendered.tokens[offset], SYNTH_IMAGE_START);
    assert!(
        rendered.tokens[offset + 1..offset + 1 + visual]
            .iter()
            .all(|&token| token == SYNTH_IMAGE)
    );
    assert_eq!(rendered.tokens[offset + 1 + visual], SYNTH_IMAGE_END);
}

#[test]
fn glimmer_protocol_media_renders_official_image_token_layout_and_plans() {
    let (_dir, protocol) = vision_protocol();
    let info_model = protocol.info().expect("model info");
    assert_eq!(
        info_model.capabilities,
        vec![
            "tokenizer",
            "chat",
            "tools",
            "reasoning",
            "streaming",
            "vision"
        ]
    );
    assert_eq!(
        protocol.tokenizer().token_id("<|image_start|>"),
        Some(SYNTH_IMAGE_START)
    );
    assert_eq!(
        protocol.tokenizer().token_id("<|image_end|>"),
        Some(SYNTH_IMAGE_END)
    );

    // Host sanitized request (text placeholder parts) with two images of
    // different aspect ratios produces ordered plans and exact token expansion.
    let request = sanitized_request(2);
    let plain = protocol.chat_render(&request).expect("plain render");
    let empty = protocol
        .chat_render_with_media(&request, &[])
        .expect("empty media render");
    assert_eq!(empty, plain, "empty media must delegate byte-identically");
    assert!(plain.media.is_empty());
    assert!(!plain.tokens.contains(&SYNTH_IMAGE));
    assert!(!plain.tokens.contains(&SYNTH_IMAGE_START));
    assert!(!plain.tokens.contains(&SYNTH_IMAGE_END));
    assert!(
        !protocol
            .detokenize(&plain.tokens, false)
            .expect("detokenize")
            .contains("<|vision_start|>")
    );

    let infos = [info(0, 20, 12), info(1, 32, 8)];
    let rendered = protocol
        .chat_render_with_media(&request, &infos)
        .expect("media render");
    validate_chat_media_plans(&infos, &rendered.media, rendered.tokens.len()).expect("valid plans");
    assert_eq!(rendered.media.len(), 2);
    assert_eq!(rendered.media[0].media_index, 0);
    assert_eq!(rendered.media[1].media_index, 1);
    assert_single_plan(&protocol, &rendered, 0, 20, 12);
    assert_single_plan(&protocol, &rendered, 1, 32, 8);
    let plan0 = &rendered.media[0];
    let plan1 = &rendered.media[1];
    assert!(
        plan0.token_offset + plan0.token_count <= plan1.token_offset,
        "plans must be ordered and non-overlapping"
    );
    // Visual tokens total = sum(grid_t*grid_h*grid_w) and prompt starts with BOS.
    let expected_visual = (plan0.grid_t * plan0.grid_h * plan0.grid_w
        + plan1.grid_t * plan1.grid_h * plan1.grid_w) as usize;
    let count = rendered
        .tokens
        .iter()
        .filter(|&&token| token == SYNTH_IMAGE)
        .count();
    assert_eq!(count, expected_visual);
    assert_eq!(rendered.tokens.first(), Some(&SYNTH_BOS));
    assert_eq!(rendered.stop_token_ids, plain.stop_token_ids);
    assert_eq!(rendered.open_thinking, plain.open_thinking);
    assert_eq!(rendered.thinking_budget_max, plain.thinking_budget_max);
    let rendered_prompt = protocol
        .detokenize(&rendered.tokens, false)
        .expect("detokenize media prompt");
    assert!(rendered_prompt.contains("<|image_start|>"));
    assert!(rendered_prompt.contains("<|image_end|>"));
    assert!(rendered_prompt.contains("start "));
    assert!(rendered_prompt.contains(" end"));

    // Direct image content parts are accepted with media descriptors and map
    // to the same expansion; without media they remain unsupported.
    let direct_request = json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "image_url": "x"},
                {"type": "text", "text": "describe"},
                {"type": "input_image", "image_url": "y"}
            ]
        }]
    });
    let direct_map = direct_request.as_object().expect("map");
    let direct_error = protocol
        .chat_render(direct_map)
        .expect_err("text-only chat_render rejects image content");
    assert_eq!(direct_error.kind, ProtocolErrorKind::Unsupported);
    let direct = protocol
        .chat_render_with_media(direct_map, &[info(0, 20, 12), info(1, 32, 8)])
        .expect("direct image content media render");
    validate_chat_media_plans(
        &[info(0, 20, 12), info(1, 32, 8)],
        &direct.media,
        direct.tokens.len(),
    )
    .expect("direct plans");
    assert_single_plan(&protocol, &direct, 0, 20, 12);
    assert_single_plan(&protocol, &direct, 1, 32, 8);

    // Placeholders embedded inside a single text string are expanded in order.
    let mut embedded = Map::new();
    embedded.insert(
        "messages".to_string(),
        json!([{
            "role": "user",
            "content": format!("A{MEDIA_PLACEHOLDER}B{MEDIA_PLACEHOLDER}C")
        }]),
    );
    let embedded_plain = protocol.chat_render(&embedded).expect("plain embedded");
    assert!(!embedded_plain.tokens.contains(&SYNTH_IMAGE));
    let embedded_rendered = protocol
        .chat_render_with_media(&embedded, &[info(0, 20, 12), info(1, 32, 8)])
        .expect("embedded media render");
    validate_chat_media_plans(
        &[info(0, 20, 12), info(1, 32, 8)],
        &embedded_rendered.media,
        embedded_rendered.tokens.len(),
    )
    .expect("embedded plans");
    assert_single_plan(&protocol, &embedded_rendered, 0, 20, 12);
    assert_single_plan(&protocol, &embedded_rendered, 1, 32, 8);
}

#[test]
fn glimmer_protocol_media_rejects_bad_counts_kinds_and_missing_config() {
    let (_dir, protocol) = vision_protocol();

    // Placeholder count must match media count exactly.
    let no_placeholder = json!({
        "messages": [{"role": "user", "content": "no image"}]
    });
    let error = protocol
        .chat_render_with_media(no_placeholder.as_object().expect("map"), &[info(0, 20, 12)])
        .expect_err("missing placeholder");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    let two_placeholders = sanitized_request(2);
    let error = protocol
        .chat_render_with_media(&two_placeholders, &[info(0, 20, 12)])
        .expect_err("too many placeholders");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);

    // Image-only: video/audio kinds and multi-frame inputs fail closed.
    let one = sanitized_request(1);
    let mut video = info(0, 20, 12);
    video.kind = 1;
    let error = protocol
        .chat_render_with_media(&one, &[video])
        .expect_err("video kind");
    assert_eq!(error.kind, ProtocolErrorKind::Unsupported);
    let mut audio = info(0, 20, 12);
    audio.kind = 2;
    audio.width = 0;
    audio.height = 0;
    let error = protocol
        .chat_render_with_media(&one, &[audio])
        .expect_err("audio kind");
    assert_eq!(error.kind, ProtocolErrorKind::Unsupported);
    let mut two_frames = info(0, 20, 12);
    two_frames.frame_count = 2;
    let error = protocol
        .chat_render_with_media(&one, &[two_frames])
        .expect_err("multi-frame");
    assert_eq!(error.kind, ProtocolErrorKind::Unsupported);
    let duplicate = [info(0, 20, 12), info(0, 32, 8)];
    let two = sanitized_request(2);
    let error = protocol
        .chat_render_with_media(&two, &duplicate)
        .expect_err("duplicate media index");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);
    let zero_width = info(0, 0, 12);
    let error = protocol
        .chat_render_with_media(&one, &[zero_width])
        .expect_err("zero width");
    assert_eq!(error.kind, ProtocolErrorKind::InvalidArgument);

    // Video/audio content parts are rejected even in media requests.
    for kind in ["video", "input_video", "video_url", "audio", "input_audio"] {
        let mut media_request = sanitized_request(1);
        media_request.insert(
            "messages".to_string(),
            json!([{
                "role": "user",
                "content": [
                    {"type": "text", "text": MEDIA_PLACEHOLDER},
                    {"type": kind}
                ]
            }]),
        );
        let error = protocol
            .chat_render_with_media(&media_request, &[info(0, 20, 12)])
            .expect_err("unsupported content part");
        assert_eq!(error.kind, ProtocolErrorKind::Unsupported, "{kind}");
    }

    // A checkpoint without vision_config rejects image media.
    let text_dir = TempDir::new("kestrel-glimmer-text-protocol");
    common::write_protocol_model_dir(&text_dir);
    let text_protocol = GlimmerProtocol::new(text_dir.path()).expect("text protocol");
    let text_info = text_protocol.info().expect("text info");
    assert!(!text_info.capabilities.contains(&"vision".to_string()));
    let error = text_protocol
        .chat_render_with_media(&one, &[info(0, 20, 12)])
        .expect_err("missing vision config");
    assert_eq!(error.kind, ProtocolErrorKind::Unsupported);
    assert!(error.message.contains("vision"));
}

#[test]
fn glimmer_protocol_media_requires_image_start_and_end_tokens() {
    // Remove <|image_start|>/<|image_end|> from the tokenizer to prove media
    // rendering fails closed rather than tokenizing literal marker text.
    let config = vision_config();
    let weights = synthetic_vision_weights(&config, 0x51A7);
    let dir = TempDir::new("kestrel-glimmer-vision-no-start-token");
    dir.write("config.json", &vision_config_value().to_string());
    dir.write(
        "generation_config.json",
        &common::synthetic_generation_config().to_string(),
    );
    let mut tokenizer: Value =
        serde_json::from_str(&common::byte_level_tokenizer_json()).expect("tokenizer JSON");
    if let Some(added) = tokenizer
        .get_mut("added_tokens")
        .and_then(Value::as_array_mut)
    {
        added.retain(|token| {
            let content = token.get("content").and_then(Value::as_str).unwrap_or("");
            content != "<|image_start|>" && content != "<|image_end|>"
        });
    }
    dir.write("tokenizer.json", &tokenizer.to_string());
    dir.write(
        "tokenizer_config.json",
        &json!({
            "backend": "tokenizers",
            "bos_token": "<|begin_of_text|>",
            "eos_token": "<|end_of_text|>",
            "pad_token": "<|finetune_right_pad|>"
        })
        .to_string(),
    );
    common::write_safetensors(&dir.path().join("model.safetensors"), &weights);
    let protocol = GlimmerProtocol::new(dir.path()).expect("protocol without start token");
    let request = sanitized_request(1);
    let error = protocol
        .chat_render_with_media(&request, &[info(0, 20, 12)])
        .expect_err("missing start/end tokens must fail closed");
    assert_eq!(error.kind, ProtocolErrorKind::Unsupported);
    assert!(error.message.contains("image_start") || error.message.contains("<|image_start|>"));
}
