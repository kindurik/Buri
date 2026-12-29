//! Ordered queue turn-wait contention fix for retail build `1.0.2.1`.
//!
//! Adapted from Xiaohu (`apps/xiaohu/src/queue_turn.rs`, GPL-3.0-or-later). In the title's
//! ordered queue enqueue (`+0x2425D0`), a thread whose predecessor slot is not yet published
//! spins at `+0x2426C3` with zero `pause` or yield. On 4-6 core CPUs, if the predecessor is
//! preempted, spinning peers starve it for hundreds of milliseconds. This replaces that spin
//! with 64x `spin_loop`, 8x `yield_now`, then `WaitOnAddress` (2 ms max) with `WakeByAddressAll`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

#[link(name = "synchronization")]
unsafe extern "system" {
    fn WaitOnAddress(
        address: *const c_void,
        compare_address: *const c_void,
        address_size: usize,
        milliseconds: u32,
    ) -> i32;
    fn WakeByAddressAll(address: *const c_void);
}

const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// `mov eax, edi; lock cmpxchg [rsi+14h], dx; jne -10`
const WAIT: usize = 0x24_26C3;
const WAIT_CODE: [u8; 10] = [0x89, 0xF8, 0x66, 0xF0, 0x0F, 0xB1, 0x56, 0x14, 0x75, 0xF6];

#[rustfmt::skip]
const SITES: [(usize, &[u8]); 4] = [
    (0x24_25D0, &[
        0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x0F, 0xB7, 0x79, 0x16, 0x66, 0x8B, 0x41, 0x12,
    ]),
    (0x24_26B9, &[0x0F, 0xB7, 0x46, 0x10, 0x66, 0x39, 0xD0, 0x75, 0x01, 0xCC]),
    (WAIT, &WAIT_CODE),
    (0x24_26CD, &[0x48, 0x83, 0xC4, 0x20, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5E, 0xC3]),
];

const TURNS: u32 = 64;
const AWAKE: u32 = TURNS + 8;
const LOOK_AGAIN_MS: u32 = 2;

static SLEEPERS: AtomicU32 = AtomicU32::new(0);
static SLEPT: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);

fn sleep(counter: &AtomicU16, seen: u16) {
    SLEEPERS.fetch_add(1, Ordering::SeqCst);
    // SAFETY: two live 16-bit values read by WaitOnAddress.
    unsafe { WaitOnAddress(counter.as_ptr().cast::<c_void>(), (&raw const seen).cast(), 2, LOOK_AGAIN_MS) };
    SLEEPERS.fetch_sub(1, Ordering::SeqCst);
}

fn open(counter: &AtomicU16, before: u16, mine: u16) -> u32 {
    let mut waits: u32 = 0;
    while let Err(seen) = counter.compare_exchange(before, mine, Ordering::SeqCst, Ordering::SeqCst) {
        match waits {
            0..TURNS => std::hint::spin_loop(),
            TURNS..AWAKE => std::thread::yield_now(),
            _ => sleep(counter, seen),
        }
        waits += 1;
    }
    if SLEEPERS.load(Ordering::SeqCst) != 0 {
        // SAFETY: address key only.
        unsafe { WakeByAddressAll(counter.as_ptr().cast::<c_void>()) };
    }
    waits
}

extern "system" fn turn(counter: *const AtomicU16, before: u32, mine: u32) {
    // SAFETY: title's 16-bit atomic turn counter.
    let counter = unsafe { &*counter };
    let (before, mine) = (before as u16, mine as u16);
    if counter.load(Ordering::Relaxed) == before {
        open(counter, before, mine);
        return;
    }
    let began = Instant::now();
    if open(counter, before, mine) <= AWAKE {
        return;
    }
    let us = began.elapsed().as_micros() as u64;
    let times = SLEPT.fetch_add(1, Ordering::Relaxed) + 1;
    let longest = LONGEST_US.fetch_max(us, Ordering::Relaxed).max(us);
    if times.is_power_of_two() {
        tracing::info!(
            waited_ms = format_args!("{:.1}", us as f64 / 1000.0),
            times,
            longest_ms = format_args!("{:.1}", longest as f64 / 1000.0),
            "queue turn: yielded contended ordered-queue spin"
        );
    }
}

fn stub() -> Vec<u8> {
    let mut code = vec![
        0x48, 0x8D, 0x4E, 0x14, // lea rcx, [rsi + 14h]
        0x44, 0x0F, 0xB7, 0xC2, // movzx r8d, dx
        0x0F, 0xB7, 0xD7,       // movzx edx, di
        0x48, 0x83, 0xEC, 0x28, // sub rsp, 28h
        0x48, 0xB8,             // mov rax, turn
    ];
    code.extend((turn as *const () as u64).to_le_bytes());
    code.extend([0xFF, 0xD0, 0x48, 0x83, 0xC4, 0x28, 0xC3]); // call rax; add rsp, 28h; ret
    code
}

/// # Safety
/// `base..base + size` maps the retail title image and no title thread is running yet.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) {
    if !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        return;
    }
    let bad = SITES.iter().find(|(at, code)| {
        at.checked_add(code.len()).is_none_or(|end| end > size)
            // SAFETY: bounds checked against `size`.
            || unsafe { std::slice::from_raw_parts((base + at) as *const u8, code.len()) != *code }
    });
    if let Some((at, _)) = bad {
        tracing::warn!("queue turn: title+{at:#x} bytes differ, left untouched");
        return;
    }
    // SAFETY: exact 10-byte spin loop verified above; stub preserves all callee-saved registers.
    match unsafe { larp_loader::call_stub(base + WAIT, &WAIT_CODE, &stub()) } {
        Ok(()) => tracing::info!("queue turn: contended ordered-queue spin yields via WaitOnAddress"),
        Err(e) => tracing::warn!(%e, "queue turn: left untouched"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn places_open_in_order_across_wraparound() {
        const FROM: u16 = 65_300;
        let (taken, opened) = (AtomicU16::new(FROM), AtomicU16::new(FROM));
        let order = std::sync::Mutex::new(Vec::new());
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..40 {
                        let before = taken.fetch_add(1, Ordering::SeqCst);
                        let now = before.wrapping_sub(FROM);
                        if now % 40 == 0 {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        while opened.load(Ordering::SeqCst) != before {
                            std::thread::yield_now();
                        }
                        order.lock().unwrap().push(now);
                        open(&opened, before, before.wrapping_add(1));
                    }
                });
            }
        });
        assert_eq!(opened.load(Ordering::SeqCst), FROM.wrapping_add(320));
        assert!(order.lock().unwrap().iter().copied().eq(0..320));
        assert_eq!(SLEEPERS.load(Ordering::SeqCst), 0);
    }
}
