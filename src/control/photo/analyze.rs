//! TODO
use anyhow::Result;
use serde_json::Value;

use crate::control::Ctx;

pub fn tools() -> Vec<Value> {
    vec![]
}

pub fn dispatch(_ctx: &mut Ctx, _name: &str, _args: &Value) -> Option<Result<Vec<Value>>> {
    None
}
