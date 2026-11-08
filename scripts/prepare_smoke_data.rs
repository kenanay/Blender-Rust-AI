#!/usr/bin/env rust-script
//! Compatibility wrapper for the canonical CLI data preparation command.
//!
//! Run from the project root:
//! `rust-script scripts/prepare_smoke_data.rs [jsonl_path]`

use std::process::{Command, ExitCode};

fn main() -> ExitCode {
    let mut command = Command::new("cargo");
    command.args(["run", "--bin", "physics-ai-cli", "--", "prepare"]);
    command.args(std::env::args_os().skip(1));

    match command.status() {
        Ok(status) if status.success() => ExitCode::SUCCESS,
        Ok(status) => ExitCode::from(status.code().unwrap_or(1) as u8),
        Err(error) => {
            eprintln!("Failed to start physics-ai-cli: {error}");
            ExitCode::FAILURE
        }
    }
}
