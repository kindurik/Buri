// Adapted from PengVIn 0.3.3 (`crates/pengvin-game/src/phone_exposure.rs`, GPL-3.0-or-later).

//! Retail `1.0.2.1` phone exposure-easing fix.
//!
//! Taking out or putting away the in-game phone sets/clears the phone DOF
//! timecycle modifier (`0x89fc4a95`), which resets the auto-exposure history
//! counter (`+0x765_9800`) to `3`, causing a jarring ~0.5 EV brightness snap
//! on the world behind the phone. Preserves the previous counter value across
//! the phone's own modifier set/clear while keeping the DOF blur and leaving
//! camera-cut exposure resets untouched.
//! `LARP_PHONE_EXPOSURE_FIX=0` leaves the title's code untouched.

use std::sync::atomic::Ordering::{Acquire, Relaxed};
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SWITCH: &str = "LARP_PHONE_EXPOSURE_FIX";

const SET_RVA: usize = 0x3c2_3680;
const SET_HEAD: [u8; 6] = [0x48, 0x83, 0xec, 0x28, 0x89, 0xca];
const CLEAR_RVA: usize = 0x3c3_5f40;
const CLEAR_HEAD: [u8; 10] = [0x48, 0xb8, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x80, 0x3f];

const COUNTER_RVA: usize = 0x765_9800;
const SCRIPT_MODIFIER_RVA: usize = 0xab4_bb04;
const REQUEST: u32 = 3;
const PHONE_MODIFIER_HASH: u32 = 0x89fc_4a95;

static ORIG_SET: AtomicUsize = AtomicUsize::new(0);
static ORIG_CLEAR: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);
static PHONE_INDEX: AtomicI32 = AtomicI32::new(-1);

fn enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn keep_counter(counter: &AtomicU32, phone: bool, call: impl FnOnce()) {
    let before = counter.load(Relaxed);
    call();
    if phone {
        let _ = counter.compare_exchange(REQUEST, before, Relaxed, Relaxed);
    }
}

fn is_phone(current: i32, phone: i32) -> bool {
    current >= 0 && current == phone
}

fn counter(base: usize) -> &'static AtomicU32 {
    // SAFETY: verified 4-byte-aligned global inside the mapped retail image.
    unsafe { AtomicU32::from_ptr((base + COUNTER_RVA) as *mut u32) }
}

fn script_modifier(base: usize) -> i32 {
    // SAFETY: verified 4-byte global inside the mapped retail image.
    unsafe { ((base + SCRIPT_MODIFIER_RVA) as *const i32).read_volatile() }
}

unsafe extern "win64" fn hk_set(hash: u32) -> u64 {
    // SAFETY: populated by `larp_loader::detour` before patching the entry.
    let title = unsafe {
        std::mem::transmute::<usize, unsafe extern "win64" fn(u32) -> u64>(ORIG_SET.load(Acquire))
    };
    let base = BASE.load(Relaxed);
    let mut made = 0;
    keep_counter(counter(base), hash == PHONE_MODIFIER_HASH, || {
        // SAFETY: forwarding the title's own call and argument.
        made = unsafe { title(hash) };
    });
    if hash == PHONE_MODIFIER_HASH {
        PHONE_INDEX.store(script_modifier(base), Relaxed);
    }
    made
}

unsafe extern "win64" fn hk_clear() -> u64 {
    // SAFETY: populated by `larp_loader::detour` before patching the entry.
    let title = unsafe {
        std::mem::transmute::<usize, unsafe extern "win64" fn() -> u64>(ORIG_CLEAR.load(Acquire))
    };
    let base = BASE.load(Relaxed);
    let phone = is_phone(script_modifier(base), PHONE_INDEX.load(Relaxed));
    let mut made = 0;
    keep_counter(counter(base), phone, || {
        // SAFETY: forwarding the title's own call.
        made = unsafe { title() };
    });
    made
}

/// # Safety
/// `base..base + size` must map the retail title image identified by `hash`, and
/// no title thread may be running yet.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    if hash != BUILD {
        return;
    }
    if !enabled(std::env::var(SWITCH).ok().as_deref()) {
        tracing::info!("phone exposure: disabled by {SWITCH}");
        return;
    }
    let regions = [
        (SET_RVA, 0x30, 0x2ed4_31b6_379c_cea2),
        (CLEAR_RVA, 0x2c, 0xac2b_57c5_5cde_c7c1),
        (0x5b7_d8f0, 7, 0x6479_7bed_5051_5227),
        (0x555_30a0, 0x1a5, 0x9e59_3af1_0098_09ac),
    ];
    for (at, len, expected) in regions {
        if at.checked_add(len).is_none_or(|end| end > size) {
            tracing::warn!(at = format_args!("{at:#x}"), "phone exposure: RVA outside image");
            return;
        }
        // SAFETY: bounds checked above; caller guarantees mapped image.
        let bytes = unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) };
        if fnv1a_64(bytes) != expected {
            tracing::warn!(at = format_args!("{at:#x}"), "phone exposure: retail bytes differ");
            return;
        }
    }
    if COUNTER_RVA + 4 > size || SCRIPT_MODIFIER_RVA + 4 > size {
        tracing::warn!("phone exposure: global RVAs outside image");
        return;
    }
    BASE.store(base, Relaxed);
    let hooks: [(usize, &[u8], usize, &AtomicUsize); 2] = [
        (SET_RVA, &SET_HEAD, hk_set as *const () as usize, &ORIG_SET),
        (CLEAR_RVA, &CLEAR_HEAD, hk_clear as *const () as usize, &ORIG_CLEAR),
    ];
    for (at, head, hook, original) in hooks {
        // SAFETY: verified whole instructions with no RIP-relative fields on idle image.
        if let Err(error) = unsafe { larp_loader::detour(base + at, head, &[], hook, original) } {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                %error,
                "phone exposure: detour not placed"
            );
            return;
        }
    }
    tracing::info!("phone exposure: phone modifier preserves smooth auto-exposure easing (PengVIn)");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_counter_restores_only_phone_request() {
        let counter = AtomicU32::new(0);
        keep_counter(&counter, true, || counter.store(REQUEST, Relaxed));
        assert_eq!(counter.load(Relaxed), 0);

        keep_counter(&counter, false, || counter.store(REQUEST, Relaxed));
        assert_eq!(counter.load(Relaxed), REQUEST);

        // If another frame decremented it in between, do not clobber.
        counter.store(1, Relaxed);
        keep_counter(&counter, true, || counter.store(2, Relaxed));
        assert_eq!(counter.load(Relaxed), 2);
    }

    #[test]
    fn phone_modifier_matching_and_switch_default() {
        assert!(!is_phone(-1, -1));
        assert!(!is_phone(4, -1));
        assert!(is_phone(4, 4));
        assert!(enabled(None));
        assert!(!enabled(Some("off")));
    }
}
