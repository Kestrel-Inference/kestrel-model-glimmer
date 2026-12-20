// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer model protocol: tokenizer, official template rendering,
//! ATEM tool-call parsing and streaming output events.

mod parser;
#[allow(clippy::module_inception)]
mod protocol;
mod template;

pub use protocol::GlimmerProtocol;
pub use template::GlimmerTemplate;
