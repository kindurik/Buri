// Adapted from PengVIn 0.3.3 (`crates/pengvin-game/src/job_workers.rs`, GPL-3.0-or-later).

//! Pure inline x86-64 job-worker lost-wakeup fix for retail build `1.0.2.1`.
//!
//! Retail's worker sleep path (`+0x221_c381`) polls its linked queue, then marks
//! itself idle (`xchg [rsi+0x10], eax`), then polls only its own queue before
//! sleeping — missing jobs that arrive on the linked queue between the first
//! poll and the idle store. Reorders the 28-byte sequence in place so the worker
//! marks itself idle before polling both queues (zero runtime overhead).

use larp_loader::patch;

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const BEFORE_SLEEP_AT: usize = 0x221_c381;
const BEFORE_SLEEP_FULL: [u8; 51] = [
    0x48, 0x8b, 0x4f, 0x30, 0x48, 0x85, 0xc9, 0x74, 0x0e, 0xe8, 0x61, 0x16, 0xb8, 0x02,
    0x48, 0x85, 0xc0, 0x0f, 0x85, 0xd2, 0xfe, 0xff, 0xff, 0x31, 0xc0, 0x87, 0x46, 0x10,
    0x48, 0x89, 0xf9, 0xe8, 0x4b, 0x16, 0xb8, 0x02, 0x48, 0x85, 0xc0, 0x74, 0x0f,
    0x48, 0x89, 0xc3, 0xc7, 0x46, 0x10, 0x01, 0x00, 0x00, 0x00,
];
const IDLE_BEFORE_BOTH_POLLS: [u8; 28] = [
    0x31, 0xc0, 0x87, 0x46, 0x10,
    0x48, 0x8b, 0x4f, 0x30, 0x48, 0x85, 0xc9, 0x74, 0x0e, 0xe8, 0x5c, 0x16, 0xb8, 0x02,
    0x48, 0x85, 0xc0, 0x0f, 0x85, 0x0d, 0x00, 0x00, 0x00,
];

/// # Safety
/// `base..base + size` must map the retail title image identified by `hash`, and
/// no title thread may be executing yet.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    if hash != BUILD {
        return;
    }
    if BEFORE_SLEEP_AT
        .checked_add(BEFORE_SLEEP_FULL.len())
        .is_none_or(|end| end > size)
    {
        return;
    }
    // SAFETY: bounds checked above; idle image.
    let found = unsafe {
        std::slice::from_raw_parts((base + BEFORE_SLEEP_AT) as *const u8, BEFORE_SLEEP_FULL.len())
    };
    if found != BEFORE_SLEEP_FULL {
        tracing::warn!("job workers: retail bytes differ at +0x221c381, left untouched");
        return;
    }
    // SAFETY: exact 51-byte anchor verified above; patching first 28 bytes in place.
    match unsafe {
        patch(
            base + BEFORE_SLEEP_AT,
            &BEFORE_SLEEP_FULL[..IDLE_BEFORE_BOTH_POLLS.len()],
            &IDLE_BEFORE_BOTH_POLLS,
        )
    } {
        Ok(()) => tracing::info!("job workers: idle store moved before both queue polls"),
        Err(error) => tracing::warn!(%error, "job workers: patch failed"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reordered_call_target_matches_original_and_jnz_lands_on_busy_store() {
        // Original `call rel32` at offset 9..14 vs patched `call rel32` at offset 14..19.
        let orig_rel = i32::from_le_bytes(BEFORE_SLEEP_FULL[10..14].try_into().unwrap());
        let new_rel = i32::from_le_bytes(IDLE_BEFORE_BOTH_POLLS[15..19].try_into().unwrap());
        assert_eq!(14 + orig_rel, 19 + new_rel);
        // Patched `jnz +0x0d` at offset 22..28 lands at offset 41 (`mov rbx, rax; mov [rsi+0x10], 1`).
        let jnz_disp = i32::from_le_bytes(IDLE_BEFORE_BOTH_POLLS[24..28].try_into().unwrap());
        assert_eq!(28 + jnz_disp, 41);
        assert_eq!(&BEFORE_SLEEP_FULL[41..44], &[0x48, 0x89, 0xC3]);
    }
}
