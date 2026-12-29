// Adapted from PengVIn 0.3.3 (`crates/pengvin-game/src/fence_polls.rs`, GPL-3.0-or-later).

//! Replaces the title's `Sleep(0)` GPU fence busy-poll (`+0x4fb0ad0`, retail build
//! `1.0.2.1`) with a `WaitOnAddress` wait woken directly by `larp_gpu::fence::set`.

use larp_loader::{absolute_jump, jump_stub};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const POLL_AT: usize = 0x4fb_0ad0;
const POLL_LEN: usize = 0x161;
const POLL_BLAKE3: &str = "c485c725dad27f105203124e85fa25ec9a3ab85031718859db1fa8090179ad72";
const CONSOLE_STAND_INS: [(usize, [u8; 3], [u8; 3]); 2] = [
    (0x4fb_0bd7, [0x0f, 0x01, 0xfa], [0x0f, 0x1f, 0x00]),
    (0x4fb_0c00, [0x0f, 0x01, 0xfb], [0xf3, 0x90, 0x90]),
];

const REACHED_AT: usize = 0x10_a330;
const REACHED: [u8; 12] = [
    0x48, 0x29, 0xd1, 0x48, 0x0f, 0xba, 0xe1, 0x37, 0x0f, 0x93, 0xc0, 0xc3,
];
const SLEEP_0_AT: usize = 0x4fb_0e90;
const SLEEP_0: [u8; 9] = [0x31, 0xc9, 0x48, 0xff, 0x25, 0xff, 0x2c, 0x7e, 0x01];
const YIELD_AT: usize = 0x4fb_0c22;
const YIELD: [u8; 5] = [0xe8, 0x69, 0x02, 0x00, 0x00];

fn mov_rax(value: usize) -> [u8; 10] {
    let mut out = [0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0];
    out[2..].copy_from_slice(&(value as u64).to_le_bytes());
    out
}

/// Position-independent stub entered via `jmp rel32` from `YIELD_AT` (where `rsp` is
/// 16-byte aligned). Allocates 0x20 shadow space for Win64 ABI calls, calls `wait(rdi, rsi)`
/// when `r14 == 0 && r12 == base + REACHED_AT`, falls back to `SLEEP_0` if not handled,
/// and jumps to `base + YIELD_AT + 5`.
fn fence_wait_stub(base: usize, wait: extern "win64" fn(u64, u64) -> bool) -> Vec<u8> {
    let mut code = Vec::with_capacity(96);
    // test r14, r14; jne fallback
    code.extend_from_slice(&[0x4d, 0x85, 0xf6, 0x75, 0x00]);
    let jne_r14 = code.len() - 1;
    // movabs rax, base + REACHED_AT; cmp r12, rax; jne fallback
    code.extend_from_slice(&mov_rax(base.wrapping_add(REACHED_AT)));
    code.extend_from_slice(&[0x49, 0x39, 0xc4, 0x75, 0x00]);
    let jne_cmp = code.len() - 1;
    // sub rsp, 0x20; mov rcx, rdi; mov rdx, rsi; movabs rax, wait; call rax; add rsp, 0x20
    code.extend_from_slice(&[0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xf9, 0x48, 0x89, 0xf2]);
    code.extend_from_slice(&mov_rax(wait as usize));
    code.extend_from_slice(&[0xff, 0xd0, 0x48, 0x83, 0xc4, 0x20, 0x84, 0xc0, 0x74, 0x00]);
    let je_fallback = code.len() - 1;
    // Handled -> resume after YIELD
    code.extend_from_slice(&absolute_jump(base.wrapping_add(YIELD_AT + YIELD.len())));

    let fallback = code.len();
    code[jne_r14] = (fallback - (jne_r14 + 1)) as u8;
    code[jne_cmp] = (fallback - (jne_cmp + 1)) as u8;
    code[je_fallback] = (fallback - (je_fallback + 1)) as u8;
    // Fallback: sub rsp, 0x20; movabs rax, base + SLEEP_0_AT; call rax; add rsp, 0x20; jmp YIELD+5
    code.extend_from_slice(&[0x48, 0x83, 0xec, 0x20]);
    code.extend_from_slice(&mov_rax(base.wrapping_add(SLEEP_0_AT)));
    code.extend_from_slice(&[0xff, 0xd0, 0x48, 0x83, 0xc4, 0x20]);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(YIELD_AT + YIELD.len())));
    code
}

/// # Safety
/// `base..base + size` is mapped.
unsafe fn recognized(base: usize, size: usize) -> bool {
    if POLL_AT.checked_add(POLL_LEN).is_none_or(|end| end > size) {
        return false;
    }
    // SAFETY: bounds checked above.
    let mut found = unsafe { std::slice::from_raw_parts((base + POLL_AT) as *const u8, POLL_LEN) }.to_vec();
    for (at, console, stand_in) in CONSOLE_STAND_INS {
        let spot = &mut found[at - POLL_AT..at - POLL_AT + stand_in.len()];
        if *spot == stand_in {
            spot.copy_from_slice(&console);
        }
    }
    blake3::hash(&found).to_hex().as_str() == POLL_BLAKE3
}

/// # Safety
/// `base..base + size` must map the retail title image identified by `hash`, and
/// no title thread may be executing yet.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    if hash != BUILD {
        return;
    }
    let anchors_ok = [
        (REACHED_AT, REACHED.as_slice()),
        (SLEEP_0_AT, SLEEP_0.as_slice()),
        (YIELD_AT, YIELD.as_slice()),
    ]
    .into_iter()
    .all(|(rva, bytes)| {
        rva.checked_add(bytes.len()).is_some_and(|end| end <= size)
            && unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) } == bytes
    });
    if !anchors_ok || !unsafe { recognized(base, size) } {
        tracing::warn!("fence polls: retail bytes differ, left spinning");
        return;
    }
    let stub = fence_wait_stub(base, larp_gpu::fence::title_fence_polled);
    // SAFETY: exact retail bytes verified above; stub preserves Win64 ABI and resumes at YIELD+5.
    match unsafe { jump_stub(base + YIELD_AT, &YIELD, &stub) } {
        Ok(()) => tracing::info!("fence polls: replaced Sleep(0) spin with WaitOnAddress fence wait"),
        Err(error) => tracing::warn!(%error, "fence polls: jump_stub failed"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "win64" fn dummy_wait(_: u64, _: u64) -> bool {
        true
    }

    #[test]
    fn stub_branches_to_fallback_and_resumes_at_yield_plus_five() {
        let base = 0x1_4000_0000usize;
        let stub = fence_wait_stub(base, dummy_wait);
        let resume = absolute_jump(base + YIELD_AT + YIELD.len());
        assert_eq!(&stub[stub.len() - 14..], &resume);
        let fallback = 5 + stub[4] as usize;
        assert_eq!(&stub[fallback..fallback + 4], &[0x48, 0x83, 0xEC, 0x20]);
        assert_eq!(20 + stub[19] as usize, fallback);
        assert_eq!(50 + stub[49] as usize, fallback);
        assert_eq!(&stub[50..64], &resume);
    }
}
