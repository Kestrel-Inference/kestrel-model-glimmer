use kestrel_chat::py_json;
use kestrel_model_protocol::ToolCallDelta;
use serde_json::{Map, Value};

use super::{ATEM_INVOKE_CLOSE, ATEM_INVOKE_PREFIX, ATEM_PARAMETER_CLOSE, ATEM_PARAMETER_PREFIX};

pub(super) struct ParsedToolCall {
    pub(super) name: String,
    pub(super) arguments: Vec<(String, Value)>,
}

impl ParsedToolCall {
    pub(super) fn into_delta(self, index: u32) -> ToolCallDelta {
        ToolCallDelta {
            index,
            id: format!("call_{index}"),
            name: self.name,
            arguments: py_json::dumps_pairs(&self.arguments),
        }
    }
}

pub(super) enum InvokeParse {
    Complete {
        consumed: usize,
        call: ParsedToolCall,
    },
    Incomplete,
    NotAnInvoke,
}

pub(super) fn parse_invoke_at(buffer: &str, final_flush: bool, tools: &[Value]) -> InvokeParse {
    if !buffer.starts_with(ATEM_INVOKE_PREFIX) {
        return InvokeParse::NotAnInvoke;
    }
    let after_prefix = &buffer[ATEM_INVOKE_PREFIX.len()..];
    if let Some(first) = after_prefix.chars().next()
        && !(first.is_whitespace() || first == '>')
    {
        return InvokeParse::NotAnInvoke;
    }
    let Some(tag_end) = buffer.find('>') else {
        return if final_flush {
            InvokeParse::NotAnInvoke
        } else {
            InvokeParse::Incomplete
        };
    };
    let opening = &buffer[..=tag_end];
    let name = match parse_xml_attr(opening, "name") {
        Some(name) if !name.is_empty() => name,
        _ => return InvokeParse::NotAnInvoke,
    };
    let body_start = tag_end + 1;
    let (body, consumed, closed) = match buffer[body_start..].find(ATEM_INVOKE_CLOSE) {
        Some(relative) => {
            let close_pos = body_start + relative;
            (
                &buffer[body_start..close_pos],
                close_pos + ATEM_INVOKE_CLOSE.len(),
                true,
            )
        }
        None if final_flush => (&buffer[body_start..], buffer.len(), false),
        None => return InvokeParse::Incomplete,
    };
    let arguments = parse_parameters(body, &name, tools, !closed);
    InvokeParse::Complete {
        consumed,
        call: ParsedToolCall { name, arguments },
    }
}

fn parse_parameters(
    body: &str,
    tool_name: &str,
    tools: &[Value],
    lenient: bool,
) -> Vec<(String, Value)> {
    let properties = function_properties(tool_name, tools);
    let mut arguments: Vec<(String, Value)> = Vec::new();
    let mut cursor = 0usize;
    while let Some(relative) = body[cursor..].find(ATEM_PARAMETER_PREFIX) {
        let start = cursor + relative;
        let after_prefix = &body[start + ATEM_PARAMETER_PREFIX.len()..];
        let prefix_ok = after_prefix
            .chars()
            .next()
            .is_some_and(|first| first.is_whitespace() || first == '>');
        if !prefix_ok {
            cursor = start + ATEM_PARAMETER_PREFIX.len();
            continue;
        }
        let Some(tag_relative) = after_prefix.find('>') else {
            break;
        };
        let tag_end = start + ATEM_PARAMETER_PREFIX.len() + tag_relative;
        let opening = &body[start..=tag_end];
        let Some(key) = parse_xml_attr(opening, "name").filter(|key| !key.is_empty()) else {
            cursor = tag_end + 1;
            continue;
        };
        let value_start = tag_end + 1;
        let (raw_value, next) = match body[value_start..].find(ATEM_PARAMETER_CLOSE) {
            Some(relative) => {
                let end = value_start + relative;
                (&body[value_start..end], end + ATEM_PARAMETER_CLOSE.len())
            }
            None if lenient => {
                let end = body[value_start..]
                    .find(ATEM_PARAMETER_PREFIX)
                    .map(|relative| value_start + relative)
                    .unwrap_or(body.len());
                let raw = body[value_start..end].trim_end_matches(['\n', '\r']);
                (raw, end)
            }
            None => break,
        };
        let schema = properties.and_then(|map| map.get(&key));
        let value = decode_parameter_value(raw_value, schema);
        if let Some(existing) = arguments.iter_mut().find(|(existing, _)| *existing == key) {
            existing.1 = value;
        } else {
            arguments.push((key, value));
        }
        cursor = next.max(start + 1);
    }
    arguments
}

fn parse_xml_attr(opening_tag: &str, attr: &str) -> Option<String> {
    let needle = format!("{attr}=");
    let index = opening_tag.find(&needle)?;
    let after = opening_tag[index + needle.len()..].trim_start();
    let quote = after.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let rest = &after[1..];
    let end = rest.find(quote)?;
    Some(unescape_attr(&rest[..end]))
}

fn unescape_attr(text: &str) -> String {
    text.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn function_properties<'a>(
    function_name: &str,
    tools: &'a [Value],
) -> Option<&'a Map<String, Value>> {
    for tool in tools {
        let Some(object) = tool.as_object() else {
            continue;
        };
        if object.get("type").and_then(Value::as_str) == Some("namespace") {
            let Some(namespace) = object.get("name").and_then(Value::as_str) else {
                continue;
            };
            let Some(members) = object.get("tools").and_then(Value::as_array) else {
                continue;
            };
            for member in members {
                let Some(member_object) = member.as_object() else {
                    continue;
                };
                let function = member_object
                    .get("function")
                    .and_then(Value::as_object)
                    .unwrap_or(member_object);
                let Some(fn_name) = function.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let full_name = format!("{namespace}.{fn_name}");
                if function_name == full_name || function_name == fn_name {
                    return properties_of(function);
                }
            }
            continue;
        }
        let function = object
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(object);
        if function.get("name").and_then(Value::as_str) == Some(function_name) {
            return properties_of(function);
        }
    }
    None
}

fn properties_of(function: &Map<String, Value>) -> Option<&Map<String, Value>> {
    function
        .get("parameters")
        .and_then(Value::as_object)
        .and_then(|parameters| parameters.get("properties"))
        .and_then(Value::as_object)
}

fn decode_parameter_value(raw: &str, schema: Option<&Value>) -> Value {
    let kind = schema_type(schema);
    match kind.as_deref() {
        Some("string") => Value::String(raw.to_string()),
        Some(expected) => {
            let Ok(parsed) = serde_json::from_str::<Value>(raw) else {
                return Value::String(raw.to_string());
            };
            convert_parsed(parsed, expected).unwrap_or_else(|| Value::String(raw.to_string()))
        }
        None => match serde_json::from_str::<Value>(raw) {
            Ok(
                parsed @ (Value::Bool(_)
                | Value::Number(_)
                | Value::Array(_)
                | Value::Object(_)
                | Value::Null),
            ) => parsed,
            _ => Value::String(raw.to_string()),
        },
    }
}

fn convert_parsed(parsed: Value, expected: &str) -> Option<Value> {
    match expected {
        "integer" => convert_integer(&parsed),
        "number" => parsed.is_number().then_some(parsed),
        "boolean" => parsed.is_boolean().then_some(parsed),
        "object" => parsed.is_object().then_some(parsed),
        "array" => parsed.is_array().then_some(parsed),
        "null" => parsed.is_null().then_some(parsed),
        _ => None,
    }
}

fn convert_integer(value: &Value) -> Option<Value> {
    let Value::Number(number) = value else {
        return None;
    };
    if number.is_i64() || number.is_u64() {
        return Some(Value::Number(number.clone()));
    }
    let float = number.as_f64()?;
    if float.is_finite()
        && float.fract() == 0.0
        && float >= i64::MIN as f64
        // i64::MAX rounds up to 2^63 in f64. The upper bound is exclusive.
        && float < -(i64::MIN as f64)
    {
        return Some(Value::Number(serde_json::Number::from(float as i64)));
    }
    None
}

fn schema_type(schema: Option<&Value>) -> Option<String> {
    let schema = schema?.as_object()?;
    if let Some(direct) = schema.get("type") {
        if let Some(text) = direct.as_str() {
            return Some(text.to_lowercase());
        }
        if let Some(items) = direct.as_array() {
            for item in items {
                if item.as_str() == Some("null") {
                    continue;
                }
                if let Some(text) = item.as_str() {
                    return Some(text.to_lowercase());
                }
                if let Some(kind) = schema_type(Some(item)) {
                    return Some(kind);
                }
            }
            return Some("null".to_string());
        }
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(choices)) = schema.get(union_key) {
            for choice in choices {
                if let Some(kind) = schema_type(Some(choice))
                    && kind != "null"
                {
                    return Some(kind);
                }
            }
            return None;
        }
    }
    None
}

#[cfg(test)]
mod integer_tests {
    use super::convert_integer;
    use serde_json::json;

    #[test]
    fn reject_float_at_exclusive_integer_limit() {
        assert!(convert_integer(&json!(9223372036854775808.0)).is_none());
        assert_eq!(
            convert_integer(&json!(-9223372036854775808.0)),
            Some(json!(i64::MIN))
        );
        assert_eq!(convert_integer(&json!(i64::MAX)), Some(json!(i64::MAX)));
        assert!(convert_integer(&json!(3.5)).is_none());
    }
}
