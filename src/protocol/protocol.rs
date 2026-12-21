// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer model protocol implementation for Model Package ABI v1.0.

use std::path::Path;
use std::sync::Arc;

use kestrel_chat::chat_options::{
    ChatProtocolRequest, parse_chat_request_fields, resolve_thinking_budget,
};
use kestrel_chat::defaults::GenerationDefaults;
use kestrel_chat::tokenizer::TokenizerWrapper;
use kestrel_model_protocol::{
    ChatMediaInfo, ChatMediaPlan, ChatRenderResult, GenerationDefaultsDto, ModelInfo,
    ModelProtocol, OutputParser, OutputParserOptions, ProtocolError, validate_chat_media_info,
};
use serde_json::{Map, Value};

use crate::config::GlimmerConfig;
use crate::vision::{MEDIA_PLACEHOLDER, checkpoint_has_vision_weights_dir, plan_vision_grid};

use super::parser::GlimmerOutputParser;
use super::template::{GlimmerTemplate, STOP_END_OF_TEXT, STOP_EOT};

const KEY_TOOLS: &str = "tools";
const KEY_MESSAGES: &str = "messages";
const KEY_CONTENT: &str = "content";
const KEY_TYPE: &str = "type";
const KEY_TEXT: &str = "text";
const THINK_CLOSE_TOKEN: &str = "</think>";
const CAPABILITY_TOKENIZER: &str = "tokenizer";
const CAPABILITY_CHAT: &str = "chat";
const CAPABILITY_TOOLS: &str = "tools";
const CAPABILITY_REASONING: &str = "reasoning";
const CAPABILITY_STREAMING: &str = "streaming";
const CAPABILITY_VISION: &str = "vision";
const IMAGE_START_TOKEN: &str = "<|image_start|>";
const IMAGE_END_TOKEN: &str = "<|image_end|>";
/// Internal sentinel text substituted for each media placeholder/image part
/// before template rendering (the generic chat bridge flattens message content
/// to text; the sentinel is split out before tokenization and expanded into
/// official special tokens). Private-use characters avoid colliding with text.
const TEMPLATE_IMAGE_MARKER: &str = "\u{E000}KESTREL_GLIMMER_IMAGE\u{E001}";

pub struct GlimmerProtocol {
    tokenizer: Arc<TokenizerWrapper>,
    template: GlimmerTemplate,
    defaults: GenerationDefaults,
    config: GlimmerConfig,
    info: ModelInfo,
    stop_token_ids: Vec<u32>,
}

impl GlimmerProtocol {
    pub fn new(model_dir: &Path) -> Result<Self, ProtocolError> {
        let tokenizer = Arc::new(TokenizerWrapper::load(model_dir)?);
        let template = GlimmerTemplate::load(model_dir)?;
        let defaults = load_defaults(model_dir);
        let config = GlimmerConfig::from_dir(model_dir).map_err(|error| {
            ProtocolError::invalid_argument(format!("failed to load model config: {error}"))
        })?;
        let stop_token_ids = collect_stop_token_ids(&tokenizer, &config, &template);
        let mut capabilities = vec![
            CAPABILITY_TOKENIZER.to_string(),
            CAPABILITY_CHAT.to_string(),
            CAPABILITY_TOOLS.to_string(),
            CAPABILITY_REASONING.to_string(),
            CAPABILITY_STREAMING.to_string(),
        ];
        if config.vision.is_some() && checkpoint_has_vision_weights_dir(model_dir) {
            capabilities.push(CAPABILITY_VISION.to_string());
        }
        let info = ModelInfo {
            model_family: config.model_type.clone(),
            architecture: config.architecture.clone(),
            vocab_size: config.text.vocab_size as u64,
            context_length: config.text.max_position_embeddings as u64,
            defaults: defaults_to_dto(&defaults),
            stop_token_ids: stop_token_ids.clone(),
            stop_strings: Vec::new(),
            capabilities,
        };
        Ok(Self {
            tokenizer,
            template,
            defaults,
            config,
            info,
            stop_token_ids,
        })
    }

    pub fn tokenizer(&self) -> &Arc<TokenizerWrapper> {
        &self.tokenizer
    }

    pub fn generation_defaults(&self) -> &GenerationDefaults {
        &self.defaults
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.config
    }

    fn resolve_thinking_close(
        &self,
        open_thinking: bool,
        budget: Option<usize>,
    ) -> Result<(Option<u32>, Option<u32>), ProtocolError> {
        if !open_thinking {
            return Ok((None, None));
        }
        match budget {
            Some(max_tokens) => {
                let max = u32::try_from(max_tokens).map_err(|_| {
                    ProtocolError::invalid_argument(format!(
                        "thinking_token_budget {max_tokens} exceeds u32 range"
                    ))
                })?;
                let close_token = self
                    .tokenizer
                    .token_id(THINK_CLOSE_TOKEN)
                    .or_else(|| self.tokenizer.token_id(super::template::STOP_EOM))
                    .ok_or_else(|| {
                        ProtocolError::invalid_argument(
                            "tokenizer lacks a closing token required for thinking_token_budget",
                        )
                    })?;
                Ok((Some(max), Some(close_token)))
            }
            None => Ok((None, None)),
        }
    }

    /// Renders a chat request with image media: transforms sanitized text
    /// placeholders or image content parts into the official template marker,
    /// expands each marker into the official
    /// `<|image_start|> + N×image_token + <|image_end|>` prompt layout and
    /// returns ordered media plans using the post-merge grid.
    fn chat_render_media(
        &self,
        request: &Map<String, Value>,
        media: &[ChatMediaInfo],
    ) -> Result<ChatRenderResult, ProtocolError> {
        validate_chat_media_info(media)?;
        for (index, info) in media.iter().enumerate() {
            if info.kind != 0 {
                return Err(ProtocolError::unsupported(format!(
                    "media[{index}] has kind {}; Muse-Glimmer vision supports image media only (kind 0); video/audio are unsupported",
                    info.kind
                )));
            }
            if info.frame_count != 1 {
                return Err(ProtocolError::unsupported(format!(
                    "media[{index}] has frame_count {}; Muse-Glimmer vision supports single-frame images only",
                    info.frame_count
                )));
            }
        }
        let vision = self.config.vision.as_ref().ok_or_else(|| {
            ProtocolError::unsupported(
                "Muse-Glimmer checkpoint has no vision_config; image media is unsupported",
            )
        })?;
        let [image_token, image_start, image_end] = self.image_special_tokens()?;
        let transformed = transform_media_request(request)?;
        let parsed = parse_chat_request_fields(&transformed)?;
        let rendered =
            self.template
                .render(&parsed.messages, &parsed.tools, parsed.kwargs.as_ref())?;
        let segments: Vec<&str> = rendered.prompt.split(TEMPLATE_IMAGE_MARKER).collect();
        let placeholders = segments.len() - 1;
        if placeholders != media.len() {
            return Err(ProtocolError::invalid_argument(format!(
                "chat template rendered {placeholders} image placeholder(s) for {} media descriptor(s)",
                media.len()
            )));
        }
        let mut tokens = Vec::new();
        let mut plans = Vec::with_capacity(media.len());
        let mut total_visual = 0usize;
        for (index, segment) in segments.iter().enumerate() {
            if !segment.is_empty() {
                let encoded = self.tokenizer.encode(segment).map_err(|error| {
                    ProtocolError::invalid_argument(format!(
                        "failed to tokenize prompt segment: {error}"
                    ))
                })?;
                tokens.extend(encoded);
            }
            let Some(info) = media.get(index) else {
                continue;
            };
            let grid = plan_vision_grid(vision, info.width as usize, info.height as usize)
                .map_err(|error| {
                    ProtocolError::invalid_argument(format!(
                        "media[{index}] grid plan failed: {error}"
                    ))
                })?;
            let visual_count = grid.num_merged_tokens();
            let token_offset = u32::try_from(tokens.len()).map_err(|_| {
                ProtocolError::invalid_argument(
                    "chat prompt token count exceeds u32 for media plan",
                )
            })?;
            let token_count = u32::try_from(grid.prompt_token_count()).map_err(|_| {
                ProtocolError::invalid_argument("media prompt token count exceeds u32")
            })?;
            let grid_h = u32::try_from(grid.merged_h).map_err(|_| {
                ProtocolError::invalid_argument("media merged grid height exceeds u32")
            })?;
            let grid_w = u32::try_from(grid.merged_w).map_err(|_| {
                ProtocolError::invalid_argument("media merged grid width exceeds u32")
            })?;
            tokens.push(image_start);
            tokens.extend(std::iter::repeat_n(image_token, visual_count));
            tokens.push(image_end);
            let first_visual = token_offset.checked_add(1).ok_or_else(|| {
                ProtocolError::invalid_argument("media visual position overflows u32")
            })?;
            let last_visual = first_visual
                .checked_add(u32::try_from(visual_count).map_err(|_| {
                    ProtocolError::invalid_argument("media visual token count exceeds u32")
                })?)
                .ok_or_else(|| {
                    ProtocolError::invalid_argument("media visual position overflows u32")
                })?;
            let visual_token_positions: Vec<u32> = (first_visual..last_visual).collect();
            total_visual = total_visual.checked_add(visual_count).ok_or_else(|| {
                ProtocolError::invalid_argument("media visual token total overflows")
            })?;
            plans.push(ChatMediaPlan {
                media_index: info.media_index,
                kind: info.kind,
                token_offset,
                token_count,
                grid_t: 1,
                grid_h,
                grid_w,
                visual_token_positions,
            });
        }
        self.validate_rendered_images(
            &tokens,
            media,
            total_visual,
            [image_token, image_start, image_end],
        )?;
        let budget =
            resolve_thinking_budget(rendered.open_thinking, parsed.positive_thinking_budget);
        let (thinking_budget_max, thinking_close_token_id) =
            self.resolve_thinking_close(rendered.open_thinking, budget)?;
        Ok(ChatRenderResult {
            tokens,
            open_thinking: rendered.open_thinking,
            thinking_budget_max,
            thinking_close_token_id,
            stop_token_ids: self.stop_token_ids.clone(),
            stop_strings: Vec::new(),
            media: plans,
        })
    }

    fn image_special_tokens(&self) -> Result<[u32; 3], ProtocolError> {
        let image_token = self.config.image_token_id.ok_or_else(|| {
            ProtocolError::unsupported(
                "Muse-Glimmer config lacks image_token_id; image media is unsupported",
            )
        })?;
        let image_start = self.tokenizer.token_id(IMAGE_START_TOKEN).ok_or_else(|| {
            ProtocolError::unsupported(
                "Muse-Glimmer tokenizer lacks <|image_start|> required for image media",
            )
        })?;
        let image_end = self.tokenizer.token_id(IMAGE_END_TOKEN).ok_or_else(|| {
            ProtocolError::unsupported(
                "Muse-Glimmer tokenizer lacks <|image_end|> required for image media",
            )
        })?;
        if image_token == image_start || image_token == image_end || image_start == image_end {
            return Err(ProtocolError::invalid_argument(
                "Muse-Glimmer image start/end/patch token ids must be distinct",
            ));
        }
        Ok([image_token, image_start, image_end])
    }

    fn validate_rendered_images(
        &self,
        tokens: &[u32],
        media: &[ChatMediaInfo],
        total_visual: usize,
        [image_token, image_start, image_end]: [u32; 3],
    ) -> Result<(), ProtocolError> {
        if let Some(video) = self.config.video_token_id
            && tokens.contains(&video)
        {
            return Err(ProtocolError::unsupported(
                "Muse-Glimmer video media is not supported".to_string(),
            ));
        }
        let image_count = tokens.iter().filter(|&&token| token == image_token).count();
        if image_count != total_visual {
            return Err(ProtocolError::invalid_argument(format!(
                "rendered prompt contains {image_count} image tokens, expected {total_visual} media visual tokens"
            )));
        }
        let start_count = tokens.iter().filter(|&&token| token == image_start).count();
        let end_count = tokens.iter().filter(|&&token| token == image_end).count();
        if start_count != media.len() || end_count != media.len() {
            return Err(ProtocolError::invalid_argument(format!(
                "rendered prompt contains {start_count} image start and {end_count} image end tokens for {} media item(s)",
                media.len()
            )));
        }
        Ok(())
    }
}

const IMAGE_PART_TYPES: [&str; 3] = ["image", "input_image", "image_url"];
const VIDEO_PART_TYPES: [&str; 3] = ["video", "input_video", "video_url"];
const AUDIO_PART_TYPES: [&str; 3] = ["audio", "input_audio", "audio_url"];
const TEXT_PART_TYPES: [&str; 3] = ["text", "input_text", "output_text"];

fn media_marker_part() -> Value {
    text_part(TEMPLATE_IMAGE_MARKER)
}

fn text_part(text: &str) -> Value {
    let mut object = Map::new();
    object.insert(KEY_TYPE.to_string(), Value::String("text".to_string()));
    object.insert(KEY_TEXT.to_string(), Value::String(text.to_string()));
    Value::Object(object)
}

fn split_placeholder_parts(text: &str, out: &mut Vec<Value>) {
    let segments: Vec<&str> = text.split(MEDIA_PLACEHOLDER).collect();
    for (index, segment) in segments.iter().enumerate() {
        if !segment.is_empty() {
            out.push(text_part(segment));
        }
        if index + 1 < segments.len() {
            out.push(media_marker_part());
        }
    }
}

fn transform_content(content: &Value) -> Result<(Value, bool), ProtocolError> {
    match content {
        Value::String(text) => {
            if text.contains(MEDIA_PLACEHOLDER) {
                let mut parts = Vec::new();
                split_placeholder_parts(text, &mut parts);
                Ok((Value::Array(parts), true))
            } else {
                Ok((content.clone(), false))
            }
        }
        Value::Array(parts) => {
            let mut out = Vec::with_capacity(parts.len());
            let mut changed = false;
            for part in parts {
                let part_type = part
                    .as_object()
                    .and_then(|object| object.get(KEY_TYPE))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if VIDEO_PART_TYPES.contains(&part_type) || AUDIO_PART_TYPES.contains(&part_type) {
                    return Err(ProtocolError::unsupported(format!(
                        "Muse-Glimmer vision supports image content only; content part '{part_type}' is unsupported"
                    )));
                }
                if IMAGE_PART_TYPES.contains(&part_type) {
                    out.push(media_marker_part());
                    continue;
                }
                if TEXT_PART_TYPES.contains(&part_type)
                    && let Some(text) = part
                        .as_object()
                        .and_then(|object| object.get(KEY_TEXT))
                        .and_then(Value::as_str)
                    && text.contains(MEDIA_PLACEHOLDER)
                {
                    split_placeholder_parts(text, &mut out);
                    changed = true;
                    continue;
                }
                out.push(part.clone());
            }
            Ok((Value::Array(out), changed))
        }
        _ => Ok((content.clone(), false)),
    }
}

fn transform_media_request(
    request: &Map<String, Value>,
) -> Result<Map<String, Value>, ProtocolError> {
    let mut transformed = request.clone();
    let Some(messages) = transformed.get_mut(KEY_MESSAGES) else {
        return Ok(transformed);
    };
    let Some(array) = messages.as_array_mut() else {
        return Ok(transformed);
    };
    for message in array {
        let Some(object) = message.as_object_mut() else {
            continue;
        };
        if let Some(content) = object.get(KEY_CONTENT).cloned() {
            let (new_content, _) = transform_content(&content)?;
            object.insert(KEY_CONTENT.to_string(), new_content);
        }
    }
    Ok(transformed)
}

impl ModelProtocol for GlimmerProtocol {
    fn info(&self) -> Result<ModelInfo, ProtocolError> {
        Ok(self.info.clone())
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>, ProtocolError> {
        if add_special {
            self.tokenizer
                .encode_with_special(text, true)
                .map_err(ProtocolError::from)
        } else {
            self.tokenizer.encode(text).map_err(ProtocolError::from)
        }
    }

    fn detokenize(&self, tokens: &[u32], skip_special: bool) -> Result<String, ProtocolError> {
        self.tokenizer
            .decode(tokens, skip_special)
            .map_err(ProtocolError::from)
    }

    fn chat_render(&self, request: &Map<String, Value>) -> Result<ChatRenderResult, ProtocolError> {
        let parsed = parse_chat_request_fields(request)?;
        reject_multimodal_content(&parsed)?;
        let rendered =
            self.template
                .render(&parsed.messages, &parsed.tools, parsed.kwargs.as_ref())?;
        let tokens = self.tokenizer.encode(&rendered.prompt).map_err(|error| {
            ProtocolError::invalid_argument(format!("failed to tokenize prompt: {error}"))
        })?;
        if let Some(vision_id) = self
            .config
            .image_token_id
            .into_iter()
            .chain(self.config.video_token_id)
            .find(|id| tokens.contains(id))
        {
            return Err(ProtocolError::unsupported(format!(
                "Muse-Glimmer vision token {vision_id} is not supported by the text-only package"
            )));
        }
        let budget =
            resolve_thinking_budget(rendered.open_thinking, parsed.positive_thinking_budget);
        let (thinking_budget_max, thinking_close_token_id) =
            self.resolve_thinking_close(rendered.open_thinking, budget)?;
        Ok(ChatRenderResult {
            tokens,
            open_thinking: rendered.open_thinking,
            thinking_budget_max,
            thinking_close_token_id,
            stop_token_ids: self.stop_token_ids.clone(),
            stop_strings: Vec::new(),
            media: Vec::new(),
        })
    }

    fn chat_render_with_media(
        &self,
        request: &Map<String, Value>,
        media: &[ChatMediaInfo],
    ) -> Result<ChatRenderResult, ProtocolError> {
        if media.is_empty() {
            return self.chat_render(request);
        }
        self.chat_render_media(request, media)
    }

    fn create_output_parser(
        &self,
        options: &OutputParserOptions,
    ) -> Result<Box<dyn OutputParser>, ProtocolError> {
        let tools = parser_tools(options.request.as_ref())?;
        let parser = GlimmerOutputParser::new(
            Arc::clone(&self.tokenizer),
            options.mode,
            options.open_thinking,
            tools,
            options.stop_token_ids.clone(),
            options.stop_strings.clone(),
        );
        Ok(Box::new(parser))
    }
}

fn reject_multimodal_content(parsed: &ChatProtocolRequest) -> Result<(), ProtocolError> {
    for message in &parsed.messages {
        let Some(Value::Array(parts)) = message.content.as_ref() else {
            continue;
        };
        for part in parts {
            let Some(kind) = part
                .as_object()
                .and_then(|object| object.get("type"))
                .and_then(Value::as_str)
            else {
                continue;
            };
            if matches!(
                kind,
                "image" | "input_image" | "image_url" | "video" | "input_video" | "video_url"
            ) {
                return Err(ProtocolError::unsupported(format!(
                    "Muse-Glimmer vision content part '{kind}' is not implemented"
                )));
            }
        }
    }
    Ok(())
}

fn parser_tools(request: Option<&Map<String, Value>>) -> Result<Vec<Value>, ProtocolError> {
    match request.and_then(|map| map.get(KEY_TOOLS)) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => Ok(items.clone()),
        Some(_) => Err(ProtocolError::invalid_argument("tools must be an array")),
    }
}

fn collect_stop_token_ids(
    tokenizer: &TokenizerWrapper,
    config: &GlimmerConfig,
    template: &GlimmerTemplate,
) -> Vec<u32> {
    let mut ids = Vec::new();
    let mut push = |id: u32| {
        if !ids.contains(&id) {
            ids.push(id);
        }
    };
    for &id in &config.text.eos_token_ids {
        push(id);
    }
    for id in tokenizer.eos_token_ids() {
        push(id);
    }
    for token in [STOP_END_OF_TEXT, STOP_EOT] {
        if let Some(id) = tokenizer.token_id(token) {
            push(id);
        }
    }
    for token in template.derived_stop_tokens() {
        if let Some(id) = tokenizer.token_id(token) {
            push(id);
        }
    }
    ids
}

fn defaults_to_dto(defaults: &GenerationDefaults) -> GenerationDefaultsDto {
    GenerationDefaultsDto {
        temperature: defaults.temperature,
        top_p: defaults.top_p,
        top_k: defaults.top_k,
        min_p: defaults.min_p,
    }
}

const GENERATION_CONFIG_FILE: &str = "generation_config.json";

fn load_defaults(model_dir: &Path) -> GenerationDefaults {
    let loaded = std::fs::read(model_dir.join(GENERATION_CONFIG_FILE))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .filter(Value::is_object)
        .map(|config| GenerationDefaults::from_json(&config));
    loaded.unwrap_or(GenerationDefaults {
        temperature: Some(1.0),
        top_p: Some(0.95),
        top_k: Some(64),
        min_p: None,
    })
}

#[cfg(test)]
mod tests {
    use super::load_defaults;

    #[test]
    fn defaults_fall_back_when_generation_config_is_missing_or_unusable() {
        let dir =
            std::env::temp_dir().join(format!("kestrel-glimmer-defaults-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let defaults = load_defaults(&dir);
        assert_eq!(defaults.temperature, Some(1.0));
        assert_eq!(defaults.top_p, Some(0.95));
        assert_eq!(defaults.top_k, Some(64));
        assert_eq!(defaults.min_p, None);

        std::fs::write(dir.join(super::GENERATION_CONFIG_FILE), b"{not-json")
            .expect("write unusable config");
        let defaults = load_defaults(&dir);
        assert_eq!(defaults.temperature, Some(1.0));
        assert_eq!(defaults.top_p, Some(0.95));
        assert_eq!(defaults.top_k, Some(64));
        assert_eq!(defaults.min_p, None);

        std::fs::write(
            dir.join(super::GENERATION_CONFIG_FILE),
            br#"{"temperature":0.7,"min_p":0.25}"#,
        )
        .expect("write config");
        let defaults = load_defaults(&dir);
        assert_eq!(defaults.temperature, Some(0.7));
        assert_eq!(defaults.min_p, Some(0.25));
        assert_eq!(defaults.top_p, None);
        assert_eq!(defaults.top_k, None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
