// Adapted from PengVIn 0.3.3 (`apps/pengvin/src/shadows.rs`, GPL-3.0-or-later).

//! Lifts the retail 4th-cascade (`C3`) directional shadow restriction on GPUs without
//! DXR 1.1 inline ray tracing (`!larp_gpu::has_inline_rt()`), using the title's native
//! shadow atlas (`0 MB` extra VRAM, ~0 FPS cost).
//!
//! In retail build `1.0.2.1`, the cascade builder already computes a full ~318 m outer
//! split (`planes[3] ≈ 317.8 m`), but writes a 1-byte restriction flag at `+0x84D_DF24`
//! (`setl [rip + 0x07B5D820]` at `+0x98_06FD`) whenever `edi == 3`, relying on
//! `CS_RTDistantShadowTrace*` for sun shadows past the near cascades. On non-DXR GPUs
//! (e.g. GTX 16-series), those RT passes return all-miss (`1.0` = sunlit), creating a
//! visible ~25–30 m shadow pop-in bubble around the camera as the player walks forward.
//!
//! Clearing `[base + 0x84D_DF24]` right after the writer (`+0x98_0721`) unlocks the
//! title's native 4th cascade cleanly without stretching light-space depth or altering
//! shadow bias.
//!
//! Active automatically when `!larp_gpu::has_inline_rt()`. Set `LARP_NO_RT_LONG_SHADOWS=0`
//! to leave the title's 4th-cascade restriction untouched.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SWITCH: &str = "LARP_NO_RT_LONG_SHADOWS";

/// Retail 1.0.2.1 `setl byte ptr [rip + 0x07B5D820]` (`base + 0x84D_DF24`).
const RESTRICTION_WRITER: (usize, [u8; 7]) =
    (0x98_06FD, [0x0F, 0x9C, 0x05, 0x20, 0xD8, 0xB5, 0x07]);
/// Call immediately following `RESTRICTION_WRITER` where `edi` still holds the cascade count.
const RESTRICTION_CALL: (usize, [u8; 5]) = (0x98_0721, [0xE8, 0xFA, 0xB7, 0x4E, 0x04]);
/// Retail global flag restricting the 4th cascade when `edi == 3`.
const RESTRICTION_FLAG_RVA: usize = 0x84D_DF24;

static AVAILABLE: AtomicBool = AtomicBool::new(false);
static NEXT: AtomicUsize = AtomicUsize::new(0);
static FLAGS: AtomicUsize = AtomicUsize::new(0);

fn call_target(rva: usize, bytes: &[u8; 5]) -> usize {
    let disp = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
    (rva + 5).wrapping_add_signed(disp as isize)
}

/// Clears the 4th-cascade restriction flag when `edi == 3`, right after `RESTRICTION_WRITER`.
#[unsafe(naked)]
unsafe extern "win64" fn after_count() {
    core::arch::naked_asm!(
        "cmp byte ptr [rip + {ready}], 0",
        "je 2f",
        "cmp edi, 3",
        "jne 2f",
        "mov r10, [rip + {flag}]",
        "cmp byte ptr [r10], 1",
        "jne 2f",
        "mov byte ptr [r10], 0",
        "2:",
        "jmp qword ptr [rip + {next}]",
        ready = sym AVAILABLE,
        flag = sym FLAGS,
        next = sym NEXT,
    );
}

/// Installs the non-DXR 4th-cascade unlock hook on verified retail `1.0.2.1`.
///
/// # Safety
/// `base..base + size` is the mapped idle title image for `hash` and no title thread is running.
pub(super) unsafe fn install(hash: &str, base: usize, size: usize) {
    if larp_gpu::has_inline_rt() {
        return;
    }
    if larp_core::switch::off(SWITCH) {
        tracing::info!("sun_shadows: no-RT Cascade 3 unlock off ({SWITCH}=0)");
        return;
    }
    if !hash.eq_ignore_ascii_case(BUILD) || base == 0 {
        return;
    }

    let check = |rva: usize, expected: &[u8]| -> bool {
        rva + expected.len() <= size
            // SAFETY: bounds checked against mapped idle image size.
            && unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) }
                == expected
    };
    let all_match = check(RESTRICTION_WRITER.0, &RESTRICTION_WRITER.1)
        && check(RESTRICTION_CALL.0, &RESTRICTION_CALL.1)
        && RESTRICTION_FLAG_RVA < size;
    if !all_match {
        tracing::warn!(
            "sun_shadows: Cascade 3 unlock left out (image bytes did not match retail 1.0.2.1)"
        );
        return;
    }

    NEXT.store(
        base + call_target(RESTRICTION_CALL.0, &RESTRICTION_CALL.1),
        Ordering::Release,
    );
    FLAGS.store(base + RESTRICTION_FLAG_RVA, Ordering::Release);

    // SAFETY: verified retail call site on idle image; `after_count` tail-jumps preserving ABI.
    if let Err(error) = unsafe {
        larp_loader::call_site(
            base + RESTRICTION_CALL.0,
            &RESTRICTION_CALL.1,
            after_count as *const () as usize,
        )
    } {
        tracing::warn!(%error, at = %format_args!("+{:#x}", RESTRICTION_CALL.0), "sun_shadows: hook left out");
        return;
    }

    AVAILABLE.store(true, Ordering::Release);
    tracing::info!(
        "sun_shadows: no-RT Cascade 3 restriction lifted (native atlas, 0 MB extra VRAM; {SWITCH}=0: off)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restriction_writer_targets_flag_rva() {
        let disp = i32::from_le_bytes(RESTRICTION_WRITER.1[3..7].try_into().unwrap());
        let target = (RESTRICTION_WRITER.0 + RESTRICTION_WRITER.1.len())
            .wrapping_add_signed(disp as isize);
        assert_eq!(target, RESTRICTION_FLAG_RVA);
    }

    #[test]
    fn restriction_call_decodes_to_expected_retail_target() {
        assert_eq!(call_target(RESTRICTION_CALL.0, &RESTRICTION_CALL.1), 0x4E6_BF20);
    }
}
