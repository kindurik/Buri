// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from Kelvaroq-Resurrectum via VIctory Suspect v2.2.1.

//! The title's check "is this model loaded", asked about the handle that means no model.
//!
//! The check (`title+0x4E68560`, five callers) takes a handle whose low 28 bits index a table of
//! four-byte entries (`title+0xABCC598`). For the handle that means no model (`0x0FFFFFFF`), it
//! makes the index `0xFFFFFFFF` and reads 16 GB past the table (`SEH 0xC0000005` at
//! `title+0x4E68581`). The branch for no model now answers "not loaded" (0) and returns cleanly.
//!
//! `LARP_MODEL_NONE_GUARD=0` leaves the title's check as it is.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The image these bytes were read in.
const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SWITCH: &str = "LARP_MODEL_NONE_GUARD";

/// The check, from its entry to its read of the table.
const CHECK: usize = 0x4E6_8560;
const CHECK_BYTES: [u8; 38] = [
    0x56, // push rsi
    0x53, // push rbx
    0x48, 0x83, 0xEC, 0x28, // sub rsp, 28h
    0x89, 0xC8, // mov eax, ecx
    0x89, 0xCE, // mov esi, ecx
    0x25, 0xFF, 0xFF, 0xFF, 0x0F, // and eax, 0FFFFFFFh
    0x3D, 0xFF, 0xFF, 0xFF, 0x0F, // cmp eax, 0FFFFFFFh
    0x74, 0x4B, // je title+0x4E685C1: the branch for no model
    0x48, 0x8B, 0x0D, 0x1B, 0x40, 0xD6, 0x05, // mov rcx, [title+0xABCC598]: the table
    0x89, 0xC0, // mov eax, eax
    0xB3, 0x01, // mov bl, 1
    0x66, 0x83, 0x3C, 0x81, 0xFF, // cmp word ptr [rcx+rax*4], 0FFFFh: the read
];
/// What `sub rsp, 28h` takes for the check's frame.
const FRAME: u8 = CHECK_BYTES[5];
/// The check's way out: `mov eax, ebx; add rsp, 28h; pop rbx; pop rsi; ret`.
const LEAVE: usize = 0x4E6_8593;
const LEAVE_BYTES: [u8; 9] = [0x89, 0xD8, 0x48, 0x83, 0xC4, FRAME, 0x5B, 0x5E, 0xC3];
/// The branch for no model: `mov eax, 0FFFFFFFFh; jmp title+0x4E68576`, back to the read.
const NONE: usize = 0x4E6_85C1;
const NONE_BYTES: [u8; 7] = [0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0xEB, 0xAE];

/// How many times the branch answered "not loaded": each would have ended the game.
static ANSWERS: AtomicU64 = AtomicU64::new(0);
/// The count at which the log says it next.
static SAY_AT: AtomicU64 = AtomicU64::new(1);

/// What the branch calls: counts in `answers`, answers "not loaded" and leaves by the check's own
/// way out, with the return address of that call dropped with the check's frame.
fn stub(answers: usize) -> Vec<u8> {
    let mut code = vec![0x48, 0xB8]; // mov rax, answers
    code.extend((answers as u64).to_le_bytes());
    code.extend([0xF0, 0x48, 0xFF, 0x00]); // lock inc qword ptr [rax]
    code.extend([0x31, 0xC0]); // xor eax, eax: not loaded
    code.extend([0x48, 0x83, 0xC4, FRAME + 8]); // add rsp, 30h
    code.extend([0x5B, 0x5E, 0xC3]); // pop rbx; pop rsi; ret
    code
}

/// # Safety
/// `base` is a mapped image that reaches past the branch, and nothing runs the check yet.
unsafe fn place(base: usize, answers: &'static AtomicU64) -> Result<(), String> {
    for (rva, bytes) in [(CHECK, &CHECK_BYTES[..]), (LEAVE, &LEAVE_BYTES), (NONE, &NONE_BYTES)] {
        // SAFETY: inside the image, by the contract.
        if unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) } != bytes {
            return Err(format!("title+{rva:#x} is not the code this guard was written for"));
        }
    }
    // SAFETY: two whole instructions, whose bytes `call_stub` compares again; the only branch to
    // them is the check's `je`. The stub returns directly to the check's caller.
    unsafe { larp_loader::call_stub(base + NONE, &NONE_BYTES, &stub(answers.as_ptr() as usize)) }
        .map_err(|e| e.to_string())
}

/// Puts the guard in the image at `base`, if it is the build it was written for. Call before the title runs.
pub fn install(blake3_hex: &str, base: usize) {
    if larp_core::switch::off(SWITCH) {
        tracing::info!("model check: the title's own ({SWITCH}=0)");
        return;
    }
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        tracing::debug!("hook: none for this build (model check)");
        return;
    }
    // SAFETY: the mapped image of the build, before any title thread runs.
    match unsafe { place(base, &ANSWERS) } {
        Ok(()) => tracing::info!(
            "model check: title+{CHECK:#x} answers \"not loaded\" for no-model handle ({SWITCH}=0: off)"
        ),
        Err(why) => tracing::warn!("model check: left as the title has it: {why}"),
    }
}

fn due(answers: u64, say_at: &AtomicU64) -> Option<u64> {
    if answers < say_at.load(Relaxed) {
        return None;
    }
    say_at.store(answers.saturating_mul(2), Relaxed);
    Some(answers)
}

/// Once a frame: logs how often the guard answered.
#[allow(dead_code)]
pub fn frame() {
    if let Some(answers) = due(ANSWERS.load(Relaxed), &SAY_AT) {
        tracing::warn!(
            "model check: guarded {answers} no-model handle checks at title+0x4e68581"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stub_counts_answers_not_loaded_and_leaves_by_the_checks_way_out() {
        let code = stub(0x1122_3344_5566_7788);
        assert_eq!(code.len(), 23);
        assert_eq!(code[..2], [0x48, 0xB8]);
        assert_eq!(code[2..10], 0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(code[10..14], [0xF0, 0x48, 0xFF, 0x00]);
        assert_eq!(code[14..16], [0x31, 0xC0]);
        assert_eq!(code[16..], [0x48, 0x83, 0xC4, FRAME + 8, 0x5B, 0x5E, 0xC3]);
    }
}
