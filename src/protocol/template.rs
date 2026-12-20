// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer chat template loading layered over `kestrel-chat`.
//!
//! Prefers `tokenizer_config.json`'s `chat_template`, then a real Jinja
//! `chat_template.jinja` sidecar (one containing Jinja expressions). A missing
//! or non-Jinja sidecar falls back to the embedded official template (the
//! downloaded metadata mirror replaces sidecar files with a plain-text region
//! notice).

use std::path::Path;

use kestrel_chat::chat_template::{
    ChatRequestMessage, ChatTemplate, RenderedChatPrompt, extract_template, read_json,
};
use kestrel_chat::error::ChatError;
use serde_json::{Map, Value};

const TOKENIZER_CONFIG_FILE: &str = "tokenizer_config.json";
const TEMPLATE_SIDECAR_FILE: &str = "chat_template.jinja";
const KEY_CHAT_TEMPLATE: &str = "chat_template";
const KEY_BOS_TOKEN: &str = "bos_token";
const KEY_CONTENT: &str = "content";
const DEFAULT_BOS_TOKEN: &str = "<|begin_of_text|>";
pub(crate) const OFFICIAL_TEMPLATE: &str = include_str!("templates/glimmer_chat_template.jinja");
pub(crate) const STOP_EOM: &str = "<|eom|>";
pub(crate) const STOP_EOT: &str = "<|eot|>";
pub(crate) const STOP_END_OF_TEXT: &str = "<|end_of_text|>";

#[derive(Clone)]
pub struct GlimmerTemplate {
    inner: ChatTemplate,
    bos_token: String,
}

impl GlimmerTemplate {
    pub fn load(model_dir: &Path) -> Result<Self, ChatError> {
        let config = read_json(&model_dir.join(TOKENIZER_CONFIG_FILE));
        let bos_token = config
            .as_ref()
            .and_then(|value| value.get(KEY_BOS_TOKEN))
            .and_then(special_token_text)
            .unwrap_or_else(|| DEFAULT_BOS_TOKEN.to_string());
        let source = load_template_source(model_dir, config.as_ref())?;
        Ok(Self {
            inner: ChatTemplate::from_jinja_source(source)?,
            bos_token,
        })
    }

    pub fn render(
        &self,
        messages: &[ChatRequestMessage],
        tools: &[Value],
        chat_template_kwargs: Option<&Map<String, Value>>,
    ) -> Result<RenderedChatPrompt, ChatError> {
        let mut merged = chat_template_kwargs.cloned();
        if !self.bos_token.is_empty() {
            merged
                .get_or_insert_with(Map::new)
                .entry(KEY_BOS_TOKEN.to_string())
                .or_insert_with(|| Value::String(self.bos_token.clone()));
        }
        self.inner.render(messages, tools, merged.as_ref())
    }

    pub fn derived_stop_tokens(&self) -> Vec<&'static str> {
        vec![STOP_END_OF_TEXT, STOP_EOT]
    }
}

fn special_token_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) if !text.is_empty() => Some(text.clone()),
        Value::Object(map) => map
            .get(KEY_CONTENT)
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(str::to_string),
        _ => None,
    }
}

fn load_template_source(model_dir: &Path, config: Option<&Value>) -> Result<String, ChatError> {
    if let Some(value) = config.and_then(|config| config.get(KEY_CHAT_TEMPLATE))
        && !value.is_null()
    {
        return extract_template(value);
    }
    let sidecar = model_dir.join(TEMPLATE_SIDECAR_FILE);
    match std::fs::read_to_string(&sidecar) {
        Ok(text) if looks_like_jinja(&text) => Ok(text),
        Ok(_) => Ok(OFFICIAL_TEMPLATE.to_string()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok(OFFICIAL_TEMPLATE.to_string())
        }
        Err(error) => Err(ChatError::Config(format!(
            "failed to read chat template {}: {error}",
            sidecar.display()
        ))),
    }
}

fn looks_like_jinja(text: &str) -> bool {
    text.contains("{%") || text.contains("{{")
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use serde_json::{Map, Value};

    use super::{GlimmerTemplate, OFFICIAL_TEMPLATE, STOP_EOM};
    use kestrel_chat::chat_template::ChatRequestMessage;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0);
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "kestrel-glimmer-template-{}-{nanos}-{id}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn user_message(text: &str) -> ChatRequestMessage {
        ChatRequestMessage {
            role: "user".to_string(),
            content: Some(Value::String(text.to_string())),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            name: None,
            tool_call_id: None,
            id: None,
        }
    }

    #[test]
    fn non_jinja_placeholder_sidecar_falls_back_to_embedded_official_template() {
        let dir = TempDir::new();
        fs::write(
            dir.path.join("chat_template.jinja"),
            "This model is not available in your region.",
        )
        .expect("write placeholder");
        let template = GlimmerTemplate::load(&dir.path).expect("load template");
        let rendered = template
            .render(&[user_message("hello")], &[], None)
            .expect("render");
        assert!(rendered.prompt.starts_with("<|begin_of_text|>"));
        assert!(rendered.prompt.ends_with("<|start|>assistant"));
        assert!(rendered.prompt.contains("Reasoning strength: 512."));
        assert!(rendered.prompt.contains("Knowledge cutoff: 2026-02-28."));
        assert!(!rendered.open_thinking);
        assert!(OFFICIAL_TEMPLATE.contains(STOP_EOM));
    }

    #[test]
    fn real_sidecar_jinja_template_is_preferred() {
        let dir = TempDir::new();
        fs::write(
            dir.path.join("chat_template.jinja"),
            "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}",
        )
        .expect("write template");
        let template = GlimmerTemplate::load(&dir.path).expect("load template");
        let rendered = template
            .render(&[user_message("hello")], &[], None)
            .expect("render");
        assert_eq!(rendered.prompt, "user:hello\n");
    }

    #[test]
    fn reasoning_effort_and_template_kwargs_render_defaults_and_overrides() {
        let template = GlimmerTemplate::load(Path::new(".")).expect("load embedded template");
        let mut kwargs = Map::new();
        kwargs.insert(
            "reasoning_effort".to_string(),
            Value::String("low".to_string()),
        );
        kwargs.insert(
            "cutoff_date".to_string(),
            Value::String("2025-01-01".to_string()),
        );
        let rendered = template
            .render(&[user_message("hello")], &[], Some(&kwargs))
            .expect("render low");
        assert!(rendered.prompt.contains("Reasoning strength: 8."));
        assert!(rendered.prompt.contains("Knowledge cutoff: 2025-01-01."));
        assert!(!rendered.prompt.contains("Reasoning strength: 512."));
    }
}
