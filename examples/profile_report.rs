// SPDX-License-Identifier: Apache-2.0

//! Read the model's stderr stream and emit one CSV table at a time.
use serde_json::Value;
use std::error::Error;
use std::io::{self, BufRead, Write};

enum Table {
    Requests,
    Stages,
    Layers,
}

impl Table {
    fn header(&self) -> &'static str {
        match self {
            Self::Requests => {
                "request,status,stage_sync,prompt_tokens,media_count,output_tokens,resident_mlp,total_us,ttft_us,decode_us,decode_tps,p50_us,p95_us,max_us,callback_us,proposed,accepted,trimmed,captures,replays"
            }
            Self::Stages => {
                "request,phase,stage,calls,rows,total_us,request_pct,mean_us,max_us,max_layer"
            }
            Self::Layers => "request,phase,stage,layer,calls,total_us,mean_us",
        }
    }
}

fn numeric(v: &Value) -> String {
    if v.is_number() {
        v.to_string()
    } else {
        String::new()
    }
}

fn label(v: &Value) -> io::Result<&str> {
    v.as_str()
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_lowercase() || b == b'_'))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid profile label"))
}

fn number(value: &Value) -> io::Result<u64> {
    value
        .as_u64()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing or invalid counter"))
}

fn request(out: &mut impl Write, r: &Value) -> io::Result<()> {
    write!(
        out,
        "{},{},{}",
        number(&r["request"])?,
        label(&r["status"])?,
        r["stage_sync"]
            .as_bool()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing mode"))?
    )?;
    let d = &r["delivery"];
    let s = &r["spec"];
    for v in [
        &r["prompt_tokens"],
        &r["media_count"],
        &r["output_tokens"],
        &r["resident_mlp"],
        &r["total_us"],
        &d["ttft_us"],
        &d["decode_us"],
        &d["decode_tps"],
        &d["p50_us"],
        &d["p95_us"],
        &d["max_us"],
        &d["callback_us"],
        &s["proposed"],
        &s["accepted"],
        &s["trimmed"],
        &r["graph"]["captures"],
        &r["graph"]["replays"],
    ] {
        write!(out, ",{}", numeric(v))?;
    }
    writeln!(out)
}

fn ratio(v: &Value, denominator: &Value, scale: f64) -> String {
    match (v.as_f64(), denominator.as_f64()) {
        (Some(n), Some(d)) if d > 0.0 => format!("{:.3}", n * scale / d),
        _ => String::new(),
    }
}

fn breakdown(out: &mut impl Write, table: &Table, r: &Value) -> io::Result<usize> {
    let Some(stages) = r["stages"].as_array() else {
        return Ok(0);
    };
    let mut sorted: Vec<_> = stages.iter().collect();
    sorted.sort_by_key(|v| std::cmp::Reverse(v["total_us"].as_u64()));
    let mut rows = 0;
    for stage in sorted {
        let prefix = format!(
            "{},{},{}",
            number(&r["request"])?,
            label(&stage["phase"])?,
            label(&stage["stage"])?
        );
        if matches!(table, Table::Layers) {
            for layer in stage["layers"].as_array().into_iter().flatten() {
                writeln!(
                    out,
                    "{prefix},{},{},{},{}",
                    number(&layer["layer"])?,
                    number(&layer["calls"])?,
                    number(&layer["total_us"])?,
                    ratio(&layer["total_us"], &layer["calls"], 1.0)
                )?;
                rows += 1;
            }
        } else {
            writeln!(
                out,
                "{prefix},{},{},{},{},{},{},{}",
                number(&stage["calls"])?,
                number(&stage["rows"])?,
                number(&stage["total_us"])?,
                ratio(&stage["total_us"], &r["total_us"], 100.0),
                ratio(&stage["total_us"], &stage["calls"], 1.0),
                number(&stage["max_us"])?,
                numeric(&stage["max_layer"])
            )?;
            rows += 1;
        }
    }
    Ok(rows)
}

fn report(input: impl BufRead, mut out: impl Write, table: Table) -> Result<(), Box<dyn Error>> {
    writeln!(out, "{}", table.header())?;
    let mut rows = 0;
    for line in input.lines() {
        let line = line?;
        if !line.starts_with('{') || !line.contains("\"glimmer.request\"") {
            continue;
        }
        let r: Value = serde_json::from_str(&line)?;
        if r["event"] != "glimmer.request" {
            continue;
        }
        if r["schema"] != 1 {
            return Err("unsupported glimmer.request schema".into());
        }
        if matches!(table, Table::Requests) {
            request(&mut out, &r)?;
            rows += 1;
        } else {
            rows += breakdown(&mut out, &table, &r)?;
        }
    }
    if rows == 0 {
        return Err("no matching data, check profile mode and log path".into());
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let table = match std::env::args().nth(1).as_deref() {
        Some("requests") => Table::Requests,
        Some("stages") => Table::Stages,
        Some("layers") => Table::Layers,
        _ => return Err("usage: profile_report requests|stages|layers < serve.log".into()),
    };
    report(io::stdin().lock(), io::stdout().lock(), table)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_data_is_not_zero() {
        assert!(report(&b"ordinary stderr\n"[..], Vec::new(), Table::Requests).is_err());
        let log=br#"{"event":"glimmer.request","schema":1,"request":4,"status":"ok","stage_sync":false}"#;
        assert!(report(&log[..], Vec::new(), Table::Stages).is_err());
        let mut csv = Vec::new();
        report(&log[..], &mut csv, Table::Requests).unwrap();
        let csv = String::from_utf8(csv).unwrap();
        assert!(csv.contains("4,ok,false,,,,"));
        assert!(csv.lines().all(|s| s.split(',').count() == 20));
    }
}
