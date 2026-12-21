# kestrel-model-glimmer

Glimmer 1.5 model package for **Kestrel Inference Runtime** (Model Package ABI v1.0).

Glimmer 1.5 text+vision model, sliding/full attention, quantized KV, DFlash2 speculative decoding, prefix cache snapshots.

## Memory placement

The loader keeps attention, KV and as many leading MLPs as possible on the
device. It reserves space for text workspace and the largest streamed MLP.
Use `--model-option streamMlp=true` to stream all MLPs. Any streaming disables
decode graph capture. Keep the checkpoint unchanged until unload.

The package resolves startup options once. An explicit model option wins
over its environment variable. With neither set it uses the policy below.

| Model option | Environment | Default policy |
| --- | --- | --- |
| `vision` | `KESTREL_GLIMMER_VISION` | Enabled. Set `false` for text-only agents. Image requests then fail explicitly. |
| `embeddingPlacement` | `KESTREL_GLIMMER_EMBEDDING_PLACEMENT` | `auto` stages NVFP4 rows from RAM when the text path would spill. Pin `host` or `device` to require a location. |
| `dflash2ModelDir` | `KESTREL_DFLASH2_MODEL_DIR` | Detect `<model>/dflash2`. Use `disableDflash2=true` to suppress discovery and the environment path. |
| `dflash2DenseQuant` | `KESTREL_DFLASH2_DENSE_QUANT` | `auto` compares `none`, `w8` and `w4` for a packed assistant. Each pin controls the dense draft projections and selector codebooks together. Legacy assistants default to W8 projections with dense codebooks. |
| `vramReserveBytes` | `KESTREL_GLIMMER_VRAM_RESERVE_BYTES` | 1/256 of measured free memory, clamped to 64–512 MiB. The CLI also accepts `--vram-reserve-mb`. Specify only one flag. |
| `prefillChunkTokens` | `KESTREL_GLIMMER_PREFILL_CHUNK_TOKENS` | Start at 512 and replan at 64 if text would spill. |
| `tierRamMb` | `KESTREL_TIER_RAM_MB` | The host enforces the process limit. Without either setting, use up to one third of available Linux RAM subject to cgroup v2 headroom. Unknown headroom or an explicit zero disables automatic caching. |

RAM covers the prefix cache, any staged embedding and whole cached MLPs,
in that order. Additional process and loading memory is outside this budget.
Uncached layers read from the checkpoint. Forced host placement requires a
supported table and sufficient RAM. With a known device budget and RAM copies
of all nonresident MLPs, the loader can swap the vision tower for text layers
between media requests, including during drafting. After promotion it checks
device headroom again and demotes layers as needed for the next forward pass.
Forced streaming skips promotion.

## Glimmer NVFP4 assistant

The [official assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
requires the sibling core working tree. The standalone dependency pinned to
`v1.0.0` lacks packed block attention. Build from `kestrel-core` with one
shared target directory. Use the resulting CLI and model package together.

```bash
export CARGO_TARGET_DIR="$PWD/target"
cargo build --manifest-path crates/Cargo.toml -p kestrel-cli --release
bash scripts/linked.sh ../kestrel-model-glimmer build --release
export KESTREL_DFLASH2_MODEL_DIR="$MODEL-assistant"
"$CARGO_TARGET_DIR/release/kestrel" generate --plugin "$KESTREL_NVIDIA_PLUGIN" \
  --model-package "$CARGO_TARGET_DIR/release/libkestrel_model_glimmer.so" \
  --model "$MODEL" --compute-dtype bf16 --max-context 2048 --block-size 16 \
  --max-sequences 1 --temperature 0 --model-option profile=summary \
  --prompt 'The capital of France is' --max-new-tokens 64
```

The assistant stays on the device. When the target embedding is staged,
each proposal uploads just the anchor and mask rows. The selector still
receives the original token ID. The target verifies proposed tokens.
Automatic placement estimates capacity, with no throughput guarantee.
Inspect `glimmer.load` for free bytes before loading and after promotion,
the reserve, host budget, draft mode, placement, demotions and resident layers.

Rust callers use `GlimmerModel::load(ctx, stream, config, source, load)`.
Pass `WeightSource::Resident(&reader)` for a borrowed checkpoint or
`WeightSource::StreamMlp { reader, resident_layers, host_bytes }` to set
the resident prefix and host budget. The last
argument is a `GlimmerLoadConfig` containing the compute dtype, context,
KV capacity, prefill chunk size and quantization choices. This replaces
the old positional loading API and `load_planned`. The C ABI remains v1.0.

## Muse Glimmer 1.5 on Linux with NVIDIA

The [30B NVFP4 checkpoint](https://www.modelscope.cn/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
mixes NVFP4 and MXFP8 projections in the vision tower. MXFP8 uses E4M3
codes and one E8M0 scale byte per 32 columns in `weight_scale_inv`.
The loader converts supported vision matrices to the compute dtype for
upload. The current backends store prepared dense matrices as FP32.
Keep all original shards, the index, tokenizer and processor files
together. No intermediate checkpoint is required.

Set `MODEL` to that directory, `KESTREL_NVIDIA_PLUGIN` to the built NVIDIA
plugin manifest and `KESTREL_CLI` to the Kestrel executable. Run from this
repository with the same target directory used to build the model package.

```bash
cargo build --release
"$KESTREL_CLI" generate --plugin "$KESTREL_NVIDIA_PLUGIN" \
  --model-package "${CARGO_TARGET_DIR:-target}/release/libkestrel_model_glimmer.so" \
  --model "$MODEL" --compute-dtype bf16 --max-context 2048 \
  --block-size 16 --max-sequences 1 --model-option prefillChunkTokens=128 \
  --model-option tierRamMb=12288 --temperature 0 \
  --prompt 'The capital of France is' --max-new-tokens 6
```

On an RTX 5060 Ti with 16 GiB, the completion began with ` Paris.`.
The configured context limit is not a measurement of sustained capacity.

## Long agent sessions

For a 524,288-token text ceiling use the linked CLI and package above with
`--max-context 524288 --model-option vision=false --model-option kvQuant=w4`.
W4 changes target KV precision. It must be explicitly requested. Enable
`--model-option prefixCacheMb=4096` and send a stable, nonzero `session_id`
for a conversation. Each follow-up includes the full transcript, including
assistant tool calls and tool results. A prefix hit requires identical token IDs.
The live draft slot is reused only for the matching session and cached length.
An interleaved session can still restore its target snapshot.

The planner checks the full ceiling before launch. When a text-only service
can promote host-cached layers, it resizes full-attention KV pages between
requests, before prefix restoration. Capacity rounds up to a power of two in
blocks, starting at 16,384 tokens and bounded by the configured maximum.
An explicit KV block count pins the allocation. Use `active_kv_blocks`,
`kv_bytes`, `resident_mlp` and `prefix.saved_tokens` on individual request
records to see actual use. A tokenization result alone does not measure inference.

## Greedy lookup and profiling

Use `--model-option promptLookupTokens=15` for target-verified continuations
of repeated sequences and decimal counters. The limit must be positive and
below the prefill chunk and context limits. Omit this option for the baseline.
It requires the checkpoint tokenizer and excludes a DFlash2 sidecar. Sampling,
media and sessions bypass lookup. If there is no proposal, eligible steps
use the normal decode graph. Batched reductions can change rounding.

`--model-option profile=summary` writes one glimmer.load record and one
glimmer.request JSON line per model request to stderr. Multi-chunk prompts
also emit glimmer.prefill after each submitted chunk. Summary timing uses
host clocks without an additional device synchronization. Off is the default.
Records contain counts and timings without prompts or generated text.
TTFT starts inside generation. Decode throughput excludes the first token.
A missing interval produces a null rate. P50 and P95 describe delivery
intervals, including bursts from accepted blocks. Graph counters are deltas.

`--model-option profile=stages` disables graph replay and synchronizes
operator boundaries. Use a separate run for attribution. Layer numbers
start at zero. max_layer locates the single longest call. Sort layer totals
to find sustained costs. Stage times include CPU submission and waiting.
The request_pct denominator includes all phases and uninstrumented work.

Open `examples/profile_dashboard.html` and import the JSONL log to inspect
individual requests, cache hits and stage timings. When served over HTTP,
the page also polls a same-origin `/profile.json` every three seconds.
The collector supplies `events` (JSON records), `online`, `updated` (ISO timestamp),
`device` and optional GPU telemetry (`used` and `total` in MiB, `util` in percent,
`power` in watts). The inference API does not expose logs by default.
The generation budget and engine finish reason are logged separately.

Run against a dedicated warm Linux service named glimmer on port 38558
(override PORT) with an unrotated log. The script checks three equal runs
and saves fixed-prompt SSE data, GPU samples and checksums outside the repo.

```bash
bash scripts/bench-linux.sh "$LOG" 3
cargo run --quiet --example profile_report -- requests <"$LOG"
cargo run --quiet --example profile_report -- stages <"$STAGE_LOG"
cargo run --quiet --example profile_report -- layers <"$STAGE_LOG"
```

## Build & test

```bash
cargo build --release
KESTREL_REF_PLUGIN_PATH=/path/to/kestrel_backend_cpu_or_nvidia_plugin cargo test
```

Set `KESTREL_TEST_META_DIR` to the full official checkpoint or its metadata-only
fixture to exercise the three official metadata tests. Only the full checkpoint
should advertise the vision capability.

The cdylib is `libkestrel_model_glimmer.so` on Linux,
`libkestrel_model_glimmer.dylib` on macOS or `kestrel_model_glimmer.dll` on Windows, with
`model.json` (`name=kestrel-model-glimmer`, `packageVersion=1.0.0`, `abiMajor=1`, `abiMinor=0`).
Dependencies are pinned to `kestrel-core` tag `v1.0.0`.
