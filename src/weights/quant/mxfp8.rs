// SPDX-License-Identifier: Apache-2.0

//! ModelOpt stores MXFP8 codes and E8M0 scale bytes in separate tensors.
//! Reassemble one block at a time for the shared MX decoder.
use super::quant_error;
use kestrel_backend_abi::KESTREL_DTYPE_FP8_E4M3;
use kestrel_models::{ModelError, error::weight_error};
use kestrel_weights::{LinearQuantKeys, MX_BLOCK_ELEMENTS, MxFormat, WeightReader};

pub(super) fn read(
    reader: &WeightReader,
    keys: &LinearQuantKeys,
    shape: &[u64],
) -> Result<Vec<f32>, ModelError> {
    let name = &keys.codes_key;
    let [rows, cols] = shape else {
        return Err(quant_error(format!(
            "MXFP8 matrix '{name}' must have rank 2"
        )));
    };
    let block = MX_BLOCK_ELEMENTS as u64;
    if *rows == 0
        || *cols == 0
        || !cols.is_multiple_of(block)
        || !keys.scales_key.ends_with(".weight_scale_inv")
        || reader.dtype(name).map_err(weight_error)? != KESTREL_DTYPE_FP8_E4M3
        || reader.shape(name).map_err(weight_error)? != shape
        || reader.shape(&keys.scales_key).map_err(weight_error)? != [*rows, cols / block]
    {
        return Err(quant_error(format!(
            "invalid MXFP8 codes or scale geometry for '{name}', expected E4M3 {shape:?} with one E8M0 scale per {block} columns"
        )));
    }
    let codes = reader.read_raw(name).map_err(weight_error)?;
    let scales = reader.read_raw(&keys.scales_key).map_err(weight_error)?;
    decode(&codes, &scales).map_err(|reason| quant_error(format!("MXFP8 '{name}': {reason}")))
}

fn decode(codes: &[u8], scales: &[u8]) -> Result<Vec<f32>, String> {
    if scales.len().checked_mul(MX_BLOCK_ELEMENTS) != Some(codes.len()) {
        return Err("code count does not match scale count".into());
    }
    let mut output = vec![0.0; codes.len()];
    let mut block = [0u8; MX_BLOCK_ELEMENTS + 1];
    for ((values, bytes), &scale) in output
        .as_chunks_mut::<MX_BLOCK_ELEMENTS>()
        .0
        .iter_mut()
        .zip(codes.as_chunks::<MX_BLOCK_ELEMENTS>().0)
        .zip(scales)
    {
        block[0] = scale;
        block[1..].copy_from_slice(bytes);
        MxFormat::MxFp8E4M3
            .decode_block(&block, values)
            .map_err(|error| error.to_string())?;
        if !values.iter().all(|v| v.is_finite()) {
            return Err("non-finite scale or weight".into());
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::decode;
    #[test]
    fn rejects_short_or_nonfinite_blocks() {
        assert!(decode(&[0; 31], &[127]).is_err());
        assert!(decode(&[0; 32], &[255]).is_err());
        assert!(decode(&[0x7f; 32], &[127]).is_err());
    }
}
