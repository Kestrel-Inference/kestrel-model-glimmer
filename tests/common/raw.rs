// SPDX-License-Identifier: Apache-2.0

use serde_json::{Map, Value, json};
use std::{fs::File, io::Write, path::Path};

pub struct RawTensor {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<u64>,
    pub bytes: Vec<u8>,
}

pub fn write_raw_safetensors(path: &Path, tensors: &[RawTensor]) {
    let mut header = Map::new();
    let mut data = Vec::new();
    for tensor in tensors {
        let start = data.len() as u64;
        data.extend_from_slice(&tensor.bytes);
        let end = data.len() as u64;
        header.insert(
            tensor.name.clone(),
            json!({
                "dtype": tensor.dtype,
                "shape": tensor.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).expect("serialize header");
    let mut file = File::create(path).expect("create safetensors");
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .expect("write header length");
    file.write_all(&header_bytes).expect("write header");
    file.write_all(&data).expect("write tensor data");
}
