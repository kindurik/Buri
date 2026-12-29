//! Skip render phase 78 (RT scene instance/material/pose/structure prep) when inline ray
//! tracing is unavailable (`!larp_shader::emit::host_inline_rt()`), retail build `1.0.2.1` only.
//!
//! Adapted from Xiaohu (`apps/xiaohu/src/ray_scene.rs`, GPL-3.0-or-later). Even with ray tracing
//! off, the console title still runs phase 78 (`+0x93CD9C` -> `+0x16EF290` and `+0x325EDD8`)
//! every frame (~3.9 ms on a recording thread). Passing `in_full = 0` (the title's own menu
//! short form) and returning `0` from `own_queue` skips the wasted RT scene prep cleanly.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// `fn(in_full)`: brings the RT scene up to date.
const PREPARES: usize = 0x16E_F290;
const PREPARES_CALL: usize = 0x93_CD9C;
const PREPARES_CALL_CODE: [u8; 5] = [0xE8, 0xEF, 0x24, 0xDB, 0x00];
/// `fn() -> bool`: whether RT scene prep goes to its own queue.
const OWN_QUEUE: usize = 0x1F9_1A00;
const OWN_QUEUE_CALL: usize = 0x325_EDD8;
const OWN_QUEUE_CALL_CODE: [u8; 5] = [0xE8, 0x23, 0x2C, 0xD3, 0xFE];

#[rustfmt::skip]
const SITES: [(usize, &[u8]); 6] = [
    (0x93_CD9A, &[0x89, 0xD9]), // mov ecx, ebx
    (PREPARES_CALL, &PREPARES_CALL_CODE),
    (0x16E_F2FD, &[0x84, 0xC9, 0x0F, 0x84, 0xCF, 0x28, 0x00, 0x00]), // test cl, cl; je short_form
    (OWN_QUEUE, &[0xB9, 0x40, 0x00, 0x00, 0x00, 0xE9]), // mov ecx, 40h; jmp ...
    (OWN_QUEUE_CALL, &OWN_QUEUE_CALL_CODE),
    (0x325_EDE1, &[0x88, 0x05]), // mov [answer], al
];

static BASE: AtomicUsize = AtomicUsize::new(0);
static RESTS: AtomicBool = AtomicBool::new(false);

fn no_ray_reads_it() -> bool {
    !larp_shader::emit::host_inline_rt()
}

extern "system" fn own_queue() -> u8 {
    let rests = no_ray_reads_it();
    RESTS.store(rests, Ordering::Release);
    if rests {
        return 0;
    }
    // SAFETY: exact retail function signature `fn() -> u8`.
    unsafe { std::mem::transmute::<usize, extern "system" fn() -> u8>(BASE.load(Ordering::Acquire) + OWN_QUEUE)() }
}

extern "system" fn prepares(in_full: u8) {
    let rests = RESTS.load(Ordering::Acquire);
    // SAFETY: exact retail function signature `fn(u8)`.
    unsafe {
        std::mem::transmute::<usize, extern "system" fn(u8)>(BASE.load(Ordering::Acquire) + PREPARES)(if rests {
            0
        } else {
            in_full
        });
    }
}

/// Installs the No-RT phase-78 short-circuit on retail build `1.0.2.1` when inline RT is absent.
///
/// # Safety
/// `base..base + size` maps the retail title image for the lifetime of the process, and no title
/// thread is running yet.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) {
    if !no_ray_reads_it() || !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        return;
    }
    let bad = SITES.iter().find(|(at, code)| {
        at.checked_add(code.len()).is_none_or(|end| end > size)
            // SAFETY: bounds checked against `size`.
            || unsafe { std::slice::from_raw_parts((base + at) as *const u8, code.len()) != *code }
    });
    if let Some((at, _)) = bad {
        tracing::warn!("ray scene: title+{at:#x} bytes differ, left untouched");
        return;
    }
    BASE.store(base, Ordering::Release);
    // SAFETY: direct calls verified above, matching exact calling convention.
    let placed = unsafe {
        larp_loader::call_site(base + PREPARES_CALL, &PREPARES_CALL_CODE, prepares as *const () as usize).and_then(
            |()| larp_loader::call_site(base + OWN_QUEUE_CALL, &OWN_QUEUE_CALL_CODE, own_queue as *const () as usize),
        )
    };
    match placed {
        Ok(()) => tracing::info!("ray scene: No-RT phase-78 RT scene prep skipped (short form active)"),
        Err(e) => tracing::warn!(%e, "ray scene: left untouched"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_targets_match_expected_rvas() {
        let to = |at: usize, call: [u8; 5]| {
            (at + 5).wrapping_add_signed(i32::from_le_bytes(call[1..].try_into().unwrap()) as isize)
        };
        assert_eq!(to(PREPARES_CALL, PREPARES_CALL_CODE), PREPARES);
        assert_eq!(to(OWN_QUEUE_CALL, OWN_QUEUE_CALL_CODE), OWN_QUEUE);
        assert_eq!(SITES[0].0 + SITES[0].1.len(), PREPARES_CALL);
        assert_eq!(SITES[5].0, OWN_QUEUE_CALL + 9);
    }

    #[test]
    fn prepares_passes_zero_when_resting_and_forwards_otherwise() {
        static GOT: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());
        extern "system" fn fake_title(in_full: u8) {
            GOT.lock().unwrap().push(in_full);
        }
        BASE.store((fake_title as *const () as usize).wrapping_sub(PREPARES), Ordering::Release);
        for (rests, in_full) in [(false, 1), (false, 0), (true, 1), (true, 0)] {
            RESTS.store(rests, Ordering::Release);
            prepares(in_full);
        }
        assert_eq!(*GOT.lock().unwrap(), [1, 0, 0, 0]);
    }
}
