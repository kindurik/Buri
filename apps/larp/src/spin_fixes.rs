// Adapted from PengVIn 0.3.3 (`crates/pengvin-game/src/spin_fixes.rs`, GPL-3.0-or-later),
// originally ported from `larp-more-better`. Pure inline x86-64 patches only (no hot-path Rust
// detours).

//! Pure inline x86-64 spin and contention fixes for retail build `1.0.2.1`.
//!
//! 1. **`sysCriticalSectionToken::Lock`** (`+0x4B8A..+0x4BAB`): replaces the blind
//!    `lock cmpxchg` + `call pause` spin loop with a near x86 stub that performs
//!    test-and-test-and-set (reads the owner word before attempting `lock cmpxchg`),
//!    pauses inline, and caps spins at [`CRITICAL_SPIN_CAP`] before entering the
//!    title's own slow wait (`+0x4BAB`).
//! 2. **2048-slot MPMC job queue pop** (`+0x4D9_DA60`): rewritten in place inside
//!    its own 80-byte leaf + `int3` padding to execute `pause` before retrying on a
//!    lost CAS or an unpublished slot.

use larp_loader::{absolute_jump, jump_stub, patch};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Maximum iterations `sysCriticalSectionToken::Lock` spins before falling back to
/// the title's slow wait.
pub const CRITICAL_SPIN_CAP: u32 = 1024;

/// Owner word of a free critical section lock.
const CS_FREE: u64 = 0xFFFF_FFFF_0000_0000;

const CRITICAL_SPIN_AT: usize = 0x4B8A;
/// `test ebp, ebp; je slow; movabs r14, FREE; spin: mov rax, r14; lock cmpxchg [rsi], r15;
/// je acquired; call pause; dec ebp; jne spin`.
const CRITICAL_SPIN: [u8; 33] = [
    0x85, 0xED, 0x74, 0x1D, 0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x4C,
    0x89, 0xF0, 0xF0, 0x4C, 0x0F, 0xB1, 0x3E, 0x74, 0x3D, 0xE8, 0x79, 0x6A, 0xF4, 0x04, 0xFF,
    0xCD, 0x75, 0xED,
];
const CRITICAL_SLOW: usize = 0x4BAB;
const CRITICAL_ACQUIRED: usize = 0x4BDF;
/// `movabs r14, FREE; cmp rbx, r14` and `mov dword [rsi+0x10], 1`.
const CRITICAL_SLOW_HEAD: [u8; 13] = [
    0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x4C, 0x39, 0xF3,
];
const CRITICAL_ACQUIRED_CODE: [u8; 7] = [0xC7, 0x46, 0x10, 0x01, 0x00, 0x00, 0x00];

const MPMC_POP_AT: usize = 0x4D9_DA60;
/// Original MPMC job queue pop and `int3` padding up to `Lock_Leave` (`+0x4D9_DAB0`).
const MPMC_POP: [u8; 80] = [
    0x8B, 0x41, 0x04, 0x41, 0x89, 0xC0, 0x89, 0xC2, 0x41, 0x81, 0xE0, 0xFF, 0x07, 0x00, 0x00, 0x8D,
    0x42, 0x01, 0x46, 0x8B, 0x4C, 0x81, 0x08, 0x41, 0x39, 0xC1, 0x75, 0x20, 0x89, 0xD0, 0xF0, 0x44,
    0x0F, 0xB1, 0x49, 0x04, 0x39, 0xC2, 0x75, 0xDB, 0x4A, 0x8B, 0x84, 0xC1, 0x08, 0x20, 0x00, 0x00,
    0x81, 0xC2, 0x00, 0x08, 0x00, 0x00, 0x42, 0x89, 0x54, 0x81, 0x08, 0xC3, 0x79, 0xC2, 0x31, 0xC0,
    0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
];
/// Same MPMC job queue pop with `pause` before both retry branches (`unready` and `lost`).
const MPMC_POP_PAUSED: [u8; 80] = [
    0x8B, 0x41, 0x04, 0x41, 0x89, 0xC0, 0x89, 0xC2, 0x41, 0x81, 0xE0, 0xFF, 0x07, 0x00, 0x00, 0x8D,
    0x42, 0x01, 0x46, 0x8B, 0x4C, 0x81, 0x08, 0x41, 0x39, 0xC1, 0x75, 0x20, 0x89, 0xD0, 0xF0, 0x44,
    0x0F, 0xB1, 0x49, 0x04, 0x39, 0xC2, 0x75, 0x1A, 0x4A, 0x8B, 0x84, 0xC1, 0x08, 0x20, 0x00, 0x00,
    0x81, 0xC2, 0x00, 0x08, 0x00, 0x00, 0x42, 0x89, 0x54, 0x81, 0x08, 0xC3, 0x78, 0x08, 0xF3, 0x90,
    0xEB, 0xBE, 0xF3, 0x90, 0xEB, 0xBD, 0x31, 0xC0, 0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
];

fn critical_spin_stub(base: usize) -> Vec<u8> {
    let mut code = vec![0x85, 0xED, 0x74, 0x00]; // test ebp, ebp; jz exhausted
    let to_exhausted = code.len() - 1;
    code.push(0xB8); // mov eax, CAP
    code.extend(CRITICAL_SPIN_CAP.to_le_bytes());
    code.extend([0x39, 0xC5, 0x0F, 0x47, 0xE8]); // cmp ebp, eax; cmova ebp, eax
    code.extend([0x49, 0xBE]); // movabs r14, FREE
    code.extend(CS_FREE.to_le_bytes());
    let spin = code.len();
    code.extend([0x48, 0x8B, 0x06]); // mov rax, [rsi]
    code.extend([0x4C, 0x39, 0xF0, 0x75, 0x07]); // cmp rax, r14; jne pause
    code.extend([0xF0, 0x4C, 0x0F, 0xB1, 0x3E]); // lock cmpxchg [rsi], r15
    code.extend([0x74, 0x00]); // je acquired
    let to_acquired = code.len() - 1;
    code.extend([0xF3, 0x90, 0xFF, 0xCD, 0x75]); // pause; dec ebp; jnz spin
    code.push((spin as isize - (code.len() + 1) as isize) as i8 as u8);
    let exhausted = code.len();
    code.extend(absolute_jump(base.wrapping_add(CRITICAL_SLOW)));
    let acquired = code.len();
    code.extend(absolute_jump(base.wrapping_add(CRITICAL_ACQUIRED)));
    code[to_exhausted] = (exhausted - (to_exhausted + 1)) as u8;
    code[to_acquired] = (acquired - (to_acquired + 1)) as u8;
    code
}

/// # Safety
/// `base..base + size` is mapped.
unsafe fn holds(base: usize, size: usize, rva: usize, expected: &[u8]) -> bool {
    rva.checked_add(expected.len()).is_some_and(|end| end <= size)
        // SAFETY: checked within `base..base + size`.
        && unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) } == expected
}

/// # Safety
/// `base..base + size` must map the retail title image identified by `hash`, stay mapped
/// for the lifetime of the process, and no title thread may be executing yet.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    if hash != BUILD {
        return;
    }
    // 1. Critical section TTAS + inline pause + spin cap stub.
    // SAFETY: caller's contract.
    if unsafe {
        holds(base, size, CRITICAL_SPIN_AT, &CRITICAL_SPIN)
            && holds(base, size, CRITICAL_SLOW, &CRITICAL_SLOW_HEAD)
            && holds(base, size, CRITICAL_ACQUIRED, &CRITICAL_ACQUIRED_CODE)
    } {
        let stub = critical_spin_stub(base);
        // SAFETY: exact retail instructions verified above; stub preserves all live registers.
        match unsafe { jump_stub(base + CRITICAL_SPIN_AT, &CRITICAL_SPIN, &stub) } {
            Ok(()) => tracing::info!("spin fixes: critical section TTAS spin stub placed"),
            Err(error) => tracing::warn!(%error, "spin fixes: critical section stub failed"),
        }
    } else {
        tracing::warn!("spin fixes: critical section bytes differ, left untouched");
    }

    // 2. MPMC job queue pop in-place pause patch.
    // SAFETY: caller's contract.
    if unsafe { holds(base, size, MPMC_POP_AT, &MPMC_POP) } {
        // SAFETY: exact 80-byte leaf + padding verified above.
        match unsafe { patch(base + MPMC_POP_AT, &MPMC_POP, &MPMC_POP_PAUSED) } {
            Ok(()) => tracing::info!("spin fixes: MPMC job pop pause patch placed"),
            Err(error) => tracing::warn!(%error, "spin fixes: MPMC job pop patch failed"),
        }
    } else {
        tracing::warn!("spin fixes: MPMC job pop bytes differ, left untouched");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn critical_spin_stub_branches_and_targets_align() {
        let base = 0x1_4000_0000usize;
        let stub = critical_spin_stub(base);
        assert!(stub.len() < 128);
        // `jz exhausted` target starts with `FF 25 00 00 00 00` followed by `base + CRITICAL_SLOW`.
        let exhausted = 4 + stub[3] as usize;
        assert_eq!(&stub[exhausted..exhausted + 14], &absolute_jump(base + CRITICAL_SLOW));
        // `acquired` jump sits immediately after `exhausted`.
        let acquired = exhausted + 14;
        assert_eq!(&stub[acquired..acquired + 14], &absolute_jump(base + CRITICAL_ACQUIRED));
        assert_eq!(stub.len(), acquired + 14);
        // Backwards `jnz spin` offset points to `mov rax, [rsi]` (`48 8B 06`).
        let jnz_disp = stub[exhausted - 1] as i8 as isize;
        let spin_target = (exhausted as isize + jnz_disp) as usize;
        assert_eq!(&stub[spin_target..spin_target + 3], &[0x48, 0x8B, 0x06]);
    }

    #[test]
    fn mpmc_pop_patch_preserves_length_and_retry_targets() {
        assert_eq!(MPMC_POP.len(), MPMC_POP_PAUSED.len());
        // `jne lost` at offset 0x26..0x28 jumps to `0x42` (`pause; jmp retry`).
        assert_eq!(MPMC_POP_PAUSED[0x26], 0x75);
        assert_eq!(0x28 + MPMC_POP_PAUSED[0x27] as usize, 0x42);
        assert_eq!(&MPMC_POP_PAUSED[0x42..0x44], &[0xF3, 0x90]);
        // `jmp retry` at `0x44..0x46` lands at `0x03`.
        assert_eq!((0x46isize + MPMC_POP_PAUSED[0x45] as i8 as isize) as usize, 0x03);
        // `unready` at `0x3C`: `js empty` (`0x46`), `pause`, `jmp reload` (`0x00`).
        assert_eq!(0x3E + MPMC_POP_PAUSED[0x3D] as usize, 0x46);
        assert_eq!(&MPMC_POP_PAUSED[0x3E..0x40], &[0xF3, 0x90]);
        assert_eq!((0x42isize + MPMC_POP_PAUSED[0x41] as i8 as isize) as usize, 0x00);
    }
}
