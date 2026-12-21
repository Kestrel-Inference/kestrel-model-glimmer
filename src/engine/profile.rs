// SPDX-License-Identifier: Apache-2.0

//! Request-scoped diagnostics. Stage profiling drains the stream at every
//! boundary and disables graph replay. Summary mode never fences the device.
use super::GlimmerEngine;
use kestrel_backend::Stream;
use kestrel_engine::types::{EngineError, GenerateOutput, GenerateRequest, SpecDecodeStats};
use kestrel_models::{ModelError, error::backend_error};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::Write,
    sync::Mutex,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    #[default]
    Off,
    Summary,
    Stages,
}

impl Mode {
    pub(crate) fn parse(value: &str) -> Result<Self, String> {
        match value {
            "off" => Ok(Self::Off),
            "summary" => Ok(Self::Summary),
            "stages" => Ok(Self::Stages),
            _ => Err("profile must be off, summary or stages".into()),
        }
    }
}

pub(crate) fn phase(decode: bool, all: bool, tokens: usize) -> &'static str {
    if all && tokens > 1 {
        "verify"
    } else if decode {
        "decode"
    } else {
        "prefill"
    }
}

pub(crate) fn load_error(mode: Mode, error: &EngineError) {
    if mode == Mode::Off {
        return;
    }
    let (stage, details) = match error {
        EngineError::Plan(e) => ("planning", Some(e.to_string())),
        EngineError::Backend(_) => ("backend", None),
        EngineError::Model(ModelError::Backend(_)) => ("model_backend", None),
        EngineError::Model(_) => ("model", None),
        EngineError::Weight(_) => ("weights", None),
        _ => ("configuration", None),
    };
    emit(&json!({"event":"glimmer.load_error","schema":1,"stage":stage,"detail":details}));
}

pub(super) fn prefill_chunk(
    request: u64,
    start: Option<Instant>,
    from: usize,
    to: usize,
    total: usize,
) {
    if let Some(start) = start {
        emit(
            &json!({"event":"glimmer.prefill","schema":1,"request":request,
            "start":from,"end":to,"prompt_tokens":total,"elapsed_us":start.elapsed().as_micros()}),
        );
    }
}

fn emit(record: &Value) {
    // Diagnostics must not unwind through the C ABI on a closed stderr.
    let _ = writeln!(std::io::stderr().lock(), "{record}");
}

#[derive(Default)]
struct Totals {
    calls: u64,
    rows: u64,
    elapsed: Duration,
    peak: Duration,
    max_layer: Option<usize>,
    layers: BTreeMap<usize, (u64, Duration)>,
}

#[derive(Default)]
pub(crate) struct Stages(Mutex<BTreeMap<(&'static str, &'static str), Totals>>);

impl Stages {
    pub(crate) fn add(
        &self,
        phase: &'static str,
        stage: &'static str,
        rows: u64,
        elapsed: Duration,
    ) {
        self.add_layer(phase, stage, rows, elapsed, None);
    }

    fn add_layer(
        &self,
        phase: &'static str,
        stage: &'static str,
        rows: u64,
        elapsed: Duration,
        layer: Option<usize>,
    ) {
        let mut stages = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = stages.entry((phase, stage)).or_default();
        entry.calls += 1;
        entry.rows += rows;
        entry.elapsed += elapsed;
        if elapsed > entry.peak {
            entry.peak = elapsed;
            entry.max_layer = layer;
        }
        if let Some(index) = layer {
            let item = entry.layers.entry(index).or_default();
            item.0 += 1;
            item.1 += elapsed;
        }
    }

    fn report(&self) -> Vec<Value> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|((phase, name), v)| {
                let layers:Vec<_> = v.layers.iter().map(|(index,(calls,elapsed))|
                    json!({"layer":index,"calls":calls,"total_us":elapsed.as_micros()})).collect();
                json!({
                    "max_layer":v.max_layer,"layers":layers,
                    "phase":phase,"stage":name,"calls":v.calls,"rows":v.rows,
                    "total_us":v.elapsed.as_micros(),"max_us":v.peak.as_micros()
                })
            })
            .collect()
    }
}

pub(crate) struct StageTimer<'a> {
    sink: &'a Stages,
    stream: &'a Stream,
    phase: &'static str,
    rows: u64,
    start: Instant,
}

impl<'a> StageTimer<'a> {
    pub(crate) fn start(
        sink: &'a Stages,
        stream: &'a Stream,
        phase: &'static str,
        rows: u64,
    ) -> Result<Self, ModelError> {
        stream.sync().map_err(backend_error)?;
        Ok(Self {
            sink,
            stream,
            phase,
            rows,
            start: Instant::now(),
        })
    }

    pub(crate) fn mark(
        &mut self,
        layer: Option<usize>,
        name: &'static str,
    ) -> Result<(), ModelError> {
        self.stream.sync().map_err(backend_error)?;
        self.sink
            .add_layer(self.phase, name, self.rows, self.start.elapsed(), layer);
        self.start = Instant::now();
        Ok(())
    }
}

#[derive(Default)]
struct Delivery {
    first: Option<Duration>,
    last: Duration,
    intervals: Vec<Duration>,
    callback: Duration,
}

impl Delivery {
    fn push(&mut self, elapsed: Duration) {
        if self.first.is_some() {
            self.intervals.push(elapsed.saturating_sub(self.last));
        } else {
            self.first = Some(elapsed);
        }
        self.last = elapsed;
    }

    fn report(&mut self) -> Value {
        self.intervals.sort_unstable();
        let n = self.intervals.len();
        let percentile = |p: usize| {
            self.intervals
                .get((n * p).div_ceil(100).saturating_sub(1))
                .map(Duration::as_micros)
        };
        let span = self.last.saturating_sub(self.first.unwrap_or_default());
        let rate = (!span.is_zero())
            .then(|| {
                u32::try_from(n)
                    .ok()
                    .map(|count| f64::from(count) / span.as_secs_f64())
            })
            .flatten();
        json!({"ttft_us":self.first.map(|v|v.as_micros()),"decode_us":span.as_micros(),"decode_tps":rate,
            "intervals":n,"p50_us":percentile(50),"p95_us":percentile(95),"max_us":percentile(100),"callback_us":self.callback.as_micros()})
    }
}

fn spec_delta(before: SpecDecodeStats, after: SpecDecodeStats) -> Value {
    json!({"rounds":after.draft_rounds.saturating_sub(before.draft_rounds),
        "proposed":after.draft_proposed.saturating_sub(before.draft_proposed),
        "accepted":after.draft_accepted.saturating_sub(before.draft_accepted),
        "verified":after.verified_tokens.saturating_sub(before.verified_tokens),
        "trimmed":after.trimmed_tokens.saturating_sub(before.trimmed_tokens)})
}

impl GlimmerEngine {
    pub(super) fn media_timer(&self) -> Result<Option<Instant>, EngineError> {
        if self.model.stages.is_none() {
            return Ok(None);
        }
        self.stream
            .sync()
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        Ok(Some(Instant::now()))
    }

    pub(super) fn record_media(
        &self,
        start: Option<Instant>,
        stage: &'static str,
    ) -> Result<(), EngineError> {
        if let (Some(sink), Some(begin)) = (&self.model.stages, start) {
            self.stream
                .sync()
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            sink.add("media", stage, 1, begin.elapsed());
        }
        Ok(())
    }

    pub(crate) fn configure_profile(&mut self, mode: Mode, start: Option<Instant>) {
        self.profile = mode;
        if let Some(start) = start {
            let layers = &self.model.weights.layers;
            emit(
                &json!({"event":"glimmer.load","schema":1,"load_us":start.elapsed().as_micros(),
                "vision_enabled":!self.storage.text_only,
                "vram_free_bytes":self.storage.free,"vram_total_bytes":self.storage.total,
                "vram_after_promotion":self.placement.as_ref().map(|p|p.free_after_promotion),
                "promotion_demotions":self.placement.as_ref().map(|p|p.demotions),
                "reserve_bytes":self.storage.reserve,"host_budget_bytes":self.storage.cache,
                "embedding_policy":format!("{:?}",self.storage.embedding).to_lowercase(),
                "embedding":if self.model.weights.embed.cached_bytes()>0{"host"}else{"device"},
                "draft_quant":self.draft.as_ref().map(|d|format!("{:?}",d.dense_quant()).to_lowercase()),
                "auto_draft_quant":self.storage.auto_draft,"planned_text_bytes":self.storage.text_bytes,
                "layers":layers.len(),"resident_mlp":layers.iter().filter(|l|l.mlp.is_resident()).count(),
                "host_weight_bytes":self.model.cached_weight_bytes(),"host_embedding_bytes":self.model.weights.embed.cached_bytes(),"kv_bytes":self.model.kv_cache_bytes(),"max_context":self.plan.max_context,
                "compute_dtype":self.model.compute_dtype(),"chunk":self.prefill_chunk_tokens,
                "lookup_tokens":self.lookup_tokens,"dflash2":self.draft.is_some(),"stage_sync":mode==Mode::Stages}),
            );
        }
    }

    pub(super) fn profiled_request<F: FnMut(usize, u32)>(
        &mut self,
        index: usize,
        req: &GenerateRequest,
        on_token: &mut F,
    ) -> Result<GenerateOutput, EngineError> {
        if self.profile == Mode::Off {
            return self.generate_one(index, req, on_token);
        }
        self.request_number = self.request_number.wrapping_add(1);
        self.model.stages = (self.profile == Mode::Stages).then(Stages::default);
        let mut delivery = Delivery::default();
        let prefix = self.prefix_cache_stats().unwrap_or_default();
        let before = self.spec_stats;
        let captures = self.decode_graph_captures();
        let replays = self.decode_graph_replays();
        let start = Instant::now();
        let result = self.generate_one(index, req, &mut |i, id| {
            let now = Instant::now();
            delivery.push(now.duration_since(start));
            on_token(i, id);
            delivery.callback += now.elapsed();
        });
        let elapsed = start.elapsed();
        let stages = self.model.stages.take();
        let stats = spec_delta(before, self.spec_stats);
        let finish = result.as_ref().ok().map(|out| match out.finish_reason {
            kestrel_engine::types::FinishReason::Length => "length",
            kestrel_engine::types::FinishReason::StopToken => "stop",
        });
        let after = self.prefix_cache_stats().unwrap_or_default();
        emit(
            &json!({"event":"glimmer.request","schema":1,"request":self.request_number,"index":index,
            "max_new_tokens":req.max_new_tokens,"finish_reason":finish,"active_context":self.model.max_context,
            "prompt_tokens":req.prompt.len(),"media_count":req.media.len(),"output_tokens":delivery.intervals.len()+usize::from(delivery.first.is_some()),
            "vram_free_on_error":result.as_ref().err().and_then(|_|self.plan.stages.first()).and_then(|stage|self.plugin.device_caps(stage.device.device_index).ok()).map(|caps|caps.vram_free_bytes),
            "status":if result.is_ok(){"ok"}else{"error"},"total_us":elapsed.as_micros(),
            "prefix":{"saved_tokens":after.saved_tokens.saturating_sub(prefix.saved_tokens),"hits":after.hits.saturating_sub(prefix.hits),"misses":after.misses.saturating_sub(prefix.misses),"cached_bytes":after.cached_bytes},
            "graph":{"captures":self.decode_graph_captures().saturating_sub(captures),
                "replays":self.decode_graph_replays().saturating_sub(replays)},
            "active_kv_blocks":self.model.num_kv_blocks,"kv_bytes":self.model.kv_cache_bytes(),
            "resident_mlp":self.model.weights.layers.iter().filter(|l|l.mlp.is_resident()).count(),
            "delivery":delivery.report(),"spec":stats,"stage_sync":stages.is_some(),"stages":stages.map(|s|s.report())}),
        );
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn first_token_and_intervals_use_independent_clocks() {
        let mut d = Delivery::default();
        assert!(d.report()["ttft_us"].is_null());
        d.push(Duration::from_millis(150));
        assert!(d.report()["decode_tps"].is_null());
        for ms in [160, 180, 210] {
            d.push(Duration::from_millis(ms));
        }
        let r = d.report();
        assert_eq!(r["ttft_us"], 150000);
        assert_eq!(r["p50_us"], 20000);
        assert_eq!(r["p95_us"], 30000);
        assert_eq!(r["decode_tps"], 50.0);
    }
    #[test]
    fn stages_keep_phase_counts_and_peaks_separate() {
        let p = Stages::default();
        for (phase, ms) in [("decode", 3), ("decode", 4), ("prefill", 6)] {
            p.add(phase, "mlp", 1, Duration::from_millis(ms));
        }
        let report = p.report();
        assert_eq!(report.len(), 2);
        assert_eq!(report[0]["total_us"], 7000);
        assert_eq!(report[0]["max_us"], 4000);
        assert_eq!(report[1]["calls"], 1);
    }

    #[test]
    fn stage_totals_identify_the_slowest_layer_and_single_call() {
        let p = Stages::default();
        for (layer, ms) in [(1, 4), (2, 6), (1, 5)] {
            p.add_layer(
                "decode",
                "mlp_down",
                1,
                Duration::from_millis(ms),
                Some(layer),
            );
        }
        let r = &p.report()[0];
        assert_eq!(r["total_us"], 15000);
        assert_eq!(r["max_layer"], 2);
        assert_eq!(r["layers"][0]["layer"], 1);
        assert_eq!(r["layers"][0]["total_us"], 9000);
        assert_eq!(r["layers"][0]["calls"], 2);
        assert_eq!(r["layers"][1]["total_us"], 6000);
    }
}
