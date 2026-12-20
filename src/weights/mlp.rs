// SPDX-License-Identifier: Apache-2.0

use super::{
    Context, GlimmerWeightQuant, LayerTensorSpecs, MatrixPreparer, ModelError, PreparedWeight,
    Stream, TensorSpec, WeightReader, backend_error,
};
use std::sync::Arc;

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
    Streamed {
        reader: Arc<WeightReader>,
        specs: Box<[TensorSpec; 3]>,
        quant: GlimmerWeightQuant,
    },
}

impl Mlp {
    pub(super) fn load(
        preparer: &MatrixPreparer<'_>,
        layer: &LayerTensorSpecs,
        source: Option<&Arc<WeightReader>>,
    ) -> Result<Self, ModelError> {
        let specs = [
            layer.mlp_gate_proj.clone(),
            layer.mlp_up_proj.clone(),
            layer.mlp_down_proj.clone(),
        ];
        match source {
            None => Ok(Self::Resident(load_mlp(preparer, &specs)?)),
            Some(reader) => Ok(Self::Streamed {
                reader: Arc::clone(reader),
                specs: Box::new(specs),
                quant: preparer.quant,
            }),
        }
    }
    pub(crate) fn is_resident(&self) -> bool {
        matches!(self, Self::Resident(_))
    }

    pub(crate) fn run(
        &self,
        ctx: &Context,
        stream: &Stream,
        compute_dtype: u32,
        apply: impl FnOnce(&MlpWeights) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        match self {
            Self::Resident(weights) => apply(weights),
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
                let weights = load_mlp(&preparer, specs)?;
                let result = apply(&weights);
                let finished = stream.sync().map_err(backend_error);
                result.and(finished)
            }
        }
    }
}
