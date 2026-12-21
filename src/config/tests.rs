use serde_json::{Value, json};

use super::{
    DEFAULT_ARCHITECTURE, GlimmerConfig, LayerType, SUPPORTED_ARCHITECTURES, VisionLayerType,
};

const OFFICIAL_CONFIG: &str = include_str!("../../tests/fixtures/glimmer_official_config.json");

#[test]
fn parses_official_muse_glimmer_config_exactly() {
    let config = GlimmerConfig::from_json_str(OFFICIAL_CONFIG).expect("official config");
    assert_eq!(config.model_type, "muse_glimmer");
    assert_eq!(config.architecture, DEFAULT_ARCHITECTURE);
    assert!(SUPPORTED_ARCHITECTURES.contains(&config.architecture.as_str()));
    let text = &config.text;
    assert_eq!(text.vocab_size, 202_048);
    assert_eq!(text.hidden_size, 6_656);
    assert_eq!(text.intermediate_size, 19_968);
    assert_eq!(text.num_hidden_layers, 52);
    assert_eq!(text.num_attention_heads, 32);
    assert_eq!(text.num_key_value_heads, 2);
    assert_eq!(text.head_dim, 128);
    assert_eq!(text.max_position_embeddings, 1_048_576);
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
    for index in 0..52 {
        let nope = (51 - index) % 4 == 0;
        assert_eq!(text.layer_types[index] == LayerType::FullAttention, nope);
        assert_eq!(text.layer_rope_theta[index] == 0.0, nope);
    }
    assert_eq!(text.sliding_window, Some(2048));
    assert_eq!(text.rms_norm_eps, 1e-5);
    assert_eq!(text.post_norm_eps, 1e-8);
    assert_eq!(text.qk_scale_factor, 3.87);
    let multiplier = 0.196_116_135_138_184_04_f64 as f32;
    assert!((text.output_multiplier - multiplier).abs() < 1e-9);
    assert_eq!(text.final_logit_softcapping, 20.0);
    assert_eq!(text.bos_token_id, 200_000);
    assert_eq!(text.eos_token_ids, vec![200_001]);
    assert_eq!(text.pad_token_id, Some(200_018));
    assert!(!text.tie_word_embeddings);
    assert!(!text.attention_bias);
    assert_eq!(text.hidden_activation, "silu");
    assert_eq!(config.image_token_id, Some(200_092));
    assert_eq!(config.video_token_id, Some(200_091));
    assert_eq!(config.out_hidden_size, 6144);
    assert_eq!(config.projector_hidden_size, 4096);
    assert_eq!(config.projector_hidden_act, "gelu");
    let vision = config.vision.expect("vision config");
    assert_eq!(vision.hidden_size, 1536);
    assert_eq!(vision.num_attention_heads, 16);
    assert_eq!(vision.num_hidden_layers, 50);
    assert_eq!(vision.intermediate_size, 8960);
    assert_eq!(vision.patch_size, 14);
    assert_eq!(vision.patch_temporal, 2);
    assert_eq!(vision.merge_size, 2);
    assert_eq!(vision.pos_emb_height, 32);
    assert_eq!(vision.pos_emb_width, 32);
    assert_eq!(vision.layer_norm_eps, 1e-5);
    assert_eq!(vision.hidden_act, "gelu");
    assert_eq!(vision.rope_theta, 10_000.0);
    assert_eq!(vision.rope_type, "default");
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
fn text_only_synthetic_config_uses_transformers_defaults() {
    let config = GlimmerConfig::from_value(&json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 3,
            "sliding_window": 4,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8
        }
    }))
    .expect("synthetic config");
    assert!(config.vision.is_none());
    assert_eq!(config.text.intermediate_size, 19_968);
    assert_eq!(config.text.layer_types.len(), 3);
    assert_eq!(config.text.layer_types[2], LayerType::FullAttention);
    assert_eq!(
        config.text.layer_rope_theta,
        vec![500_000.0, 500_000.0, 0.0]
    );
    assert_eq!(config.text.eos_token_ids, vec![2]);
    assert!(config.text.sliding_window == Some(4));
    assert_eq!(config.image_token_id, None);
    assert_eq!(config.video_token_id, None);
}

#[test]
fn rejects_invalid_geometry_rope_sliding_and_token_ids() {
    let base = json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 3,
            "sliding_window": 4,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [100.0, 100.0, 0.0]
        }
    });
    assert!(GlimmerConfig::from_value(&base).is_ok());

    let cases = [
        (
            json!({"hidden_size": 30}),
            "multiple of num_attention_heads",
        ),
        (
            json!({"num_attention_heads": 6, "hidden_size": 40}),
            "multiple of num_attention_heads",
        ),
        (
            json!({"layer_types": ["sliding_attention", "full_attention"]}),
            "layer_types has",
        ),
        (
            json!({"layer_rope_theta": [100.0, 0.0]}),
            "layer_rope_theta has",
        ),
        (
            json!({"layer_rope_theta": [100.0, 100.0, 100.0]}),
            "full_attention must be NoPE",
        ),
        (
            json!({"layer_rope_theta": [0.0, 100.0, 0.0]}),
            "sliding_attention requires positive",
        ),
        (
            json!({"sliding_window": 0}),
            "sliding_window must be positive",
        ),
        (
            json!({"sliding_window": null}),
            "require a positive sliding_window",
        ),
        (
            json!({"final_logit_softcapping": 0.0}),
            "final_logit_softcapping",
        ),
        (json!({"qk_scale_factor": -1.0}), "qk_scale_factor"),
        (json!({"output_multiplier": 0.0}), "output_multiplier"),
        (json!({"rms_norm_eps": 1e-80}), "rms_norm_eps"),
        (json!({"output_multiplier": 1e80}), "output_multiplier"),
        (json!({"rms_norm_eps": 0.0}), "rms_norm_eps"),
        (json!({"post_norm_eps": -1e-8}), "post_norm_eps"),
        (json!({"hidden_activation": "gelu"}), "hidden_activation"),
        (
            json!({"rope_parameters": {"rope_type": "linear", "rope_theta": 100.0}}),
            "rope_type",
        ),
        (json!({"tie_word_embeddings": true}), "tie_word_embeddings"),
        (json!({"attention_bias": true}), "attention_bias"),
        (json!({"bos_token_id": 64}), "bos_token_id"),
        (json!({"eos_token_id": [2, 99]}), "eos_token_id"),
        (json!({"eos_token_id": []}), "eos_token_id array"),
        (json!({"head_dim": 7}), "even"),
    ];
    for (patch, needle) in cases {
        let mut candidate = base.clone();
        let text = candidate
            .get_mut("text_config")
            .and_then(|value| value.as_object_mut())
            .expect("text_config object");
        for (key, value) in patch.as_object().expect("patch object") {
            text.insert(key.clone(), value.clone());
        }
        let error =
            GlimmerConfig::from_value(&candidate).expect_err(&format!("patch must fail: {patch}"));
        assert!(
            error.to_string().contains(needle),
            "{patch}: expected '{needle}' in '{error}'"
        );
    }
}

#[test]
fn rejects_unknown_model_types_architectures_activations_and_token_ids() {
    let base = json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "vocab_size": 64,
            "hidden_size": 32,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "sliding_window": 4,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [100.0, 100.0, 0.0]
        }
    });
    for (patch, needle) in [
        (json!({"model_type": "llama"}), "unsupported model_type"),
        (
            json!({"architectures": ["OtherModel"]}),
            "unsupported architecture",
        ),
        (json!({"image_token_id": 64}), "image_token_id"),
        (
            json!({"image_token_id": 5, "video_token_id": 5}),
            "must differ",
        ),
        (
            json!({"projector_hidden_act": "relu"}),
            "projector_hidden_act",
        ),
        (
            json!({"vision_config": {"hidden_act": "silu"}}),
            "vision hidden_act",
        ),
        (
            json!({"vision_config": {"hidden_size": 10, "num_attention_heads": 4}}),
            "vision hidden_size",
        ),
        (
            json!({"vision_config": {"rope_parameters": {"rope_type": "linear"}}}),
            "vision rope_type",
        ),
        (
            json!({"vision_config": {"layer_types": ["window_attention"]}}),
            "vision layer_types",
        ),
    ] {
        let candidate = with_root_patch(&base, &patch);
        let error =
            GlimmerConfig::from_value(&candidate).expect_err(&format!("patch must fail: {patch}"));
        assert!(
            error.to_string().contains(needle),
            "{patch}: expected '{needle}' in '{error}'"
        );
    }
    let candidate = with_text_patch(&base, &json!({"model_type": "other"}));
    let error = GlimmerConfig::from_value(&candidate).expect_err("text model_type must fail");
    assert!(
        error.to_string().contains("text model_type"),
        "unexpected error: {error}"
    );
}

fn with_root_patch(base: &Value, patch: &Value) -> Value {
    let mut candidate = base.clone();
    let root = candidate.as_object_mut().expect("root object");
    for (key, value) in patch.as_object().expect("patch object") {
        root.insert(key.clone(), value.clone());
    }
    candidate
}

fn with_text_patch(base: &Value, patch: &Value) -> Value {
    let mut candidate = base.clone();
    let text = candidate
        .get_mut("text_config")
        .and_then(Value::as_object_mut)
        .expect("text_config object");
    for (key, value) in patch.as_object().expect("patch object") {
        text.insert(key.clone(), value.clone());
    }
    candidate
}
