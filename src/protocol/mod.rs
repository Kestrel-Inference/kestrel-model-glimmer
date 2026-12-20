// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer model protocol: tokenizer, official template rendering,
//! ATEM tool-call parsing and streaming output events.

mod parser;
#[allow(
    clippy::module_inception,
    reason = "The public module groups a private implementation and its adapters"
)]
mod protocol;
mod template;

pub use protocol::GlimmerProtocol;
pub use template::GlimmerTemplate;
