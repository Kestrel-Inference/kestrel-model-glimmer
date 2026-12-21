// SPDX-License-Identifier: Apache-2.0

use super::quant::PackedMatrix;
use super::{
    Context, GlimmerWeightQuant, LayerTensorSpecs, MatrixPreparer, ModelError, PreparedWeight,
    Stream, TensorSpec, WeightReader, backend_error,
};
use crate::model::WeightSource;
use std::sync::Arc;

pub(super) struct MlpLoader<'a> {
    reader: Option<&'a Arc<WeightReader>>,
    resident_layers: usize,
    remaining: u64,
}

impl<'a> MlpLoader<'a> {
    pub(super) fn new(source: &'a WeightSource<'_>) -> Self {
        match source {
            WeightSource::Resident(_) => Self {
                reader: None,
                resident_layers: 0,
                remaining: 0,
            },
            WeightSource::StreamMlp {
                reader,
                resident_layers,
                host_bytes,
            } => Self {
                reader: Some(reader),
                resident_layers: *resident_layers,
                remaining: *host_bytes,
            },
        }
    }

    pub(super) fn remaining(&self) -> u64 {
        self.remaining
    }

    pub(super) fn load(
        &mut self,
        preparer: &MatrixPreparer<'_>,
        layer: &LayerTensorSpecs,
        index: usize,
    ) -> Result<Mlp, ModelError> {
        let specs = [
            layer.mlp_gate_proj.clone(),
            layer.mlp_up_proj.clone(),
            layer.mlp_down_proj.clone(),
        ];
        let Some(reader) = self.reader.filter(|_| index >= self.resident_layers) else {
            return Ok(Mlp::Resident(load_mlp(preparer, &specs)?));
        };
        if self.remaining > 0
            && let Some([gate_up, down]) = PackedMatrix::read_mlp(preparer, &specs, self.remaining)?
        {
            let bytes = gate_up.bytes() + down.bytes();
            self.remaining = self
                .remaining
                .checked_sub(bytes)
                .ok_or_else(|| ModelError::Weights("MLP cache exceeds host budget".into()))?;
            return Ok(Mlp::Cached {
                gate_up,
                down,
                device: None,
            });
        }
        Ok(Mlp::Streamed {
            reader: Arc::clone(reader),
            specs: Box::new(specs),
            quant: preparer.quant,
        })
    }
}

pub(crate) struct MlpWeights {
    pub(crate) gate_up: PreparedWeight,
    pub(crate) down: PreparedWeight,
}

fn load_mlp(
    preparer: &MatrixPreparer<'_>,
    specs: &[TensorSpec; 3],
) -> Result<MlpWeights, ModelError> {
    Ok(MlpWeights {
        gate_up: preparer.prepare_gate_up(&specs[0], &specs[1])?,
        down: preparer.prepare_matrix(&specs[2])?,
    })
}

pub(crate) enum Mlp {
    Resident(MlpWeights),
    Cached {
        gate_up: PackedMatrix,
        down: PackedMatrix,
        device: Option<Box<MlpWeights>>,
    },
    Streamed {
        reader: Arc<WeightReader>,
        specs: Box<[TensorSpec; 3]>,
        quant: GlimmerWeightQuant,
    },
}

impl Mlp {
    pub(crate) fn cached_bytes(&self) -> u64 {
        match self {
            Self::Cached { gate_up, down, .. } => gate_up.bytes() + down.bytes(),
            _ => 0,
        }
    }

    pub(crate) fn is_resident(&self) -> bool {
        matches!(
            self,
            Self::Resident(_)
                | Self::Cached {
                    device: Some(_),
                    ..
                }
        )
    }

    pub(crate) fn promote(&mut self, ctx: &Context) -> Result<(), ModelError> {
        if let Self::Cached {
            gate_up,
            down,
            device,
        } = self
        {
            *device = Some(Box::new(MlpWeights {
                gate_up: gate_up.upload(ctx)?,
                down: down.upload(ctx)?,
            }));
        }
        Ok(())
    }

    pub(crate) fn demote(&mut self) {
        if let Self::Cached { device, .. } = self {
            *device = None;
        }
    }

    pub(crate) fn run(
        &self,
        ctx: &Context,
        stream: &Stream,
        compute_dtype: u32,
        apply: impl FnOnce(&MlpWeights) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        let weights = match self {
            Self::Resident(weights) => return apply(weights),
            Self::Cached {
                device: Some(weights),
                ..
            } => return apply(weights),
            Self::Cached { gate_up, down, .. } => MlpWeights {
                gate_up: gate_up.upload(ctx)?,
                down: down.upload(ctx)?,
            },
            Self::Streamed {
                reader,
                specs,
                quant,
            } => {
                let preparer = MatrixPreparer {
                    ctx,
                    reader,
                    compute_dtype,
                    quant: *quant,
                };
                load_mlp(&preparer, specs)?
            }
        };
        // Both file and RAM backing create temporary device weights. Drain the
        // stream before dropping them, including on an operator failure.
        let result = apply(&weights);
        let finished = stream.sync().map_err(backend_error);
        result.and(finished)
    }
}
