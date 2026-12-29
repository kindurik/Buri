//! Storage batch ring spin-starvation fix for retail build `1.0.2.1` on `<= 12`-thread CPUs.
//!
//! Adapted from Xiaohu (`apps/xiaohu/src/ring_wait.rs`, GPL-3.0-or-later). When all 16 storage
//! batches are in flight (`+0x54DF0`), the title releases the batch lock (`+0x54E41`) and
//! immediately jumps back to retry with zero pause, starving background storage worker threads
//! on 4-6 core CPUs. Yielding briefly (~500 us) with no lock held lets storage threads complete
//! batches promptly.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Duration;

const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Call to `UNLOCK` when all 16 storage batches are in use.
const SITE: (usize, [u8; 5]) = (0x5_4E41, [0xE8, 0x6A, 0x8C, 0xD4, 0x04]);
/// Immediately following: `jmp +0x54E1F` and the lock-contention `Sleep(1)` path.
const AFTER: (usize, [u8; 7]) = (0x5_4E46, [0xEB, 0xD7, 0xB9, 0x01, 0x00, 0x00, 0x00]);
const UNLOCK: usize = 0x4D9_DAB0;

static UNLOCK_AT: AtomicUsize = AtomicUsize::new(0);
static ROUNDS: AtomicU64 = AtomicU64::new(0);

extern "system" fn unlock_and_nap(lock: usize) {
    // SAFETY: exact retail unlock signature `fn(usize)`.
    let unlock: extern "system" fn(usize) = unsafe { std::mem::transmute(UNLOCK_AT.load(Relaxed)) };
    unlock(lock);
    let rounds = ROUNDS.fetch_add(1, Relaxed) + 1;
    std::thread::sleep(Duration::from_micros(500));
    if rounds.is_power_of_two() && rounds <= 64 {
        tracing::info!(rounds, "storage batches: yielded full 16-batch spin so storage workers run");
    }
}

/// Installs the storage-ring yield on `<= 12`-thread CPUs for retail build `1.0.2.1`.
///
/// # Safety
/// `base..base + size` maps the retail title image and no title thread is running yet.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) {
    let threads = std::thread::available_parallelism().map_or(16, usize::from);
    if threads > 12 || !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        return;
    }
    let (after, expected) = AFTER;
    if after.checked_add(expected.len()).is_none_or(|end| end > size) {
        return;
    }
    // SAFETY: bounds checked against `size`.
    if unsafe { std::slice::from_raw_parts((base + after) as *const u8, expected.len()) } != expected {
        tracing::warn!("storage ring wait: title+{after:#x} bytes differ, left untouched");
        return;
    }
    UNLOCK_AT.store(base + UNLOCK, Relaxed);
    let (rva, bytes) = SITE;
    // SAFETY: exact direct call to UNLOCK verified above.
    match unsafe { larp_loader::call_site(base + rva, &bytes, unlock_and_nap as *const () as usize) } {
        Ok(()) => tracing::info!(threads, "storage ring wait: 500us yield active when all 16 batches busy"),
        Err(e) => tracing::warn!(%e, "storage ring wait: left untouched"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn site_calls_unlock_and_loops_immediately() {
        let (rva, bytes) = SITE;
        assert_eq!(bytes[0], 0xE8);
        let rel = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
        assert_eq!((rva as i64 + 5 + i64::from(rel)) as usize, UNLOCK);
        let (after, code) = AFTER;
        assert_eq!(after, rva + 5);
        assert_eq!(code[0], 0xEB);
        assert_eq!((after as i64 + 2 + i64::from(code[1] as i8)) as usize, 0x5_4E1F);
    }
}
