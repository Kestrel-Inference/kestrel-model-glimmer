# kestrel-model-glimmer

Glimmer 1.5 model package for **Kestrel Inference Runtime** (Model Package ABI v1.0).

Glimmer 1.5 text+vision model, sliding/full attention, quantized KV, DFlash2 speculative decoding, prefix cache snapshots.

## Build & test

```bash
cargo build --release
KESTREL_REF_PLUGIN_PATH=/path/to/kestrel_backend_cpu_or_nvidia_plugin cargo test
```

The cdylib is `target/release/kestrel_model_glimmer.{dll,so,dylib}` with
`model.json` (`name=kestrel-model-glimmer`, `packageVersion=1.0.0`, `abiMajor=1`, `abiMinor=0`).
Dependencies are pinned to `kestrel-core` tag `v1.0.0`.
