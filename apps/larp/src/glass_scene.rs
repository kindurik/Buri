// Adapted from PengVIn 0.3.3 (`apps/pengvin/src/glass_scene.rs` + `hooks/table.rs`, GPL-3.0-or-later).

//! Underwater glass refraction copy fix for retail build `1.0.2.1` (#2158).
//!
//! When the camera is under water, the title draws glass a second time after its
//! water pass. The pass setup binds the quarter-size copy of the scene made for
//! it, then tests the pass type and overwrites the binding with its black
//! default — turning underwater glass solid black where alpha is 1.
//!
//! Replaces the 8-byte pass-type test at `title+0x20_5046` with an instruction
//! sequence of identical length that also checks the setup's `dil` flag asking
//! for the quarter-size copy, keeping the scene copy bound for that pass.
//! `LARP_GLASS_SCENE_FIX=0` leaves the title's code untouched.

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SWITCH: &str = "LARP_GLASS_SCENE_FIX";

/// `mov eax, esi; or eax, 0x20; cmp eax, 0x2B` before `je 0x20533E`.
const DEFAULT_TEST_RVA: usize = 0x20_5046;
const DEFAULT_TEST_OLD: [u8; 8] = [0x89, 0xF0, 0x83, 0xC8, 0x20, 0x83, 0xF8, 0x2B];

/// `lea eax, [rsi-0xB]; and al, 0xDF; or al, dil`: ZF is set for the following
/// `je` iff the pass type in `esi` is `0xB` or `0x2B` AND `dil` is clear.
const DEFAULT_TEST_KEEP: [u8; 8] = [0x8D, 0x46, 0xF5, 0x24, 0xDF, 0x40, 0x08, 0xF8];

fn enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// # Safety
/// `base..base + size` must map the retail title image identified by `hash`, and
/// no title thread may be running yet.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    if hash != BUILD {
        return;
    }
    if !enabled(std::env::var(SWITCH).ok().as_deref()) {
        tracing::info!("glass scene: disabled by {SWITCH}");
        return;
    }
    if DEFAULT_TEST_RVA
        .checked_add(DEFAULT_TEST_OLD.len())
        .is_none_or(|end| end > size)
    {
        tracing::warn!("glass scene: RVA outside image, skipping");
        return;
    }
    // SAFETY: verified bounds and matching retail build before title starts;
    // three whole instructions with no mid-sequence branch target, same length,
    // writes only `eax` and flags for the following `je`.
    match unsafe { larp_loader::patch(base + DEFAULT_TEST_RVA, &DEFAULT_TEST_OLD, &DEFAULT_TEST_KEEP) } {
        Ok(()) => tracing::info!(
            rva = format_args!("{DEFAULT_TEST_RVA:#x}"),
            "glass scene: underwater glass scene copy preserved (PengVIn)"
        ),
        Err(error) => tracing::warn!(
            rva = format_args!("{DEFAULT_TEST_RVA:#x}"),
            %error,
            "glass scene: patch not placed"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_patch_matches_original_length_and_switch_defaults_on() {
        assert_eq!(DEFAULT_TEST_OLD.len(), DEFAULT_TEST_KEEP.len());
        assert!(enabled(None));
        assert!(enabled(Some("1")));
        assert!(!enabled(Some("0")));
        assert!(!enabled(Some("off")));
        assert!(!enabled(Some("false")));
    }

    #[test]
    fn keep_logic_preserves_copy_only_when_dil_is_set() {
        let zf = |esi: u8, dil: u8| ((esi.wrapping_sub(0x0B) & 0xDF) | dil) == 0;
        // Pass types 0xB and 0x2B still take the black default when dil == 0.
        assert!(zf(0x0B, 0));
        assert!(zf(0x2B, 0));
        // Other callers (0xC, 0xE) never take the default.
        assert!(!zf(0x0C, 0));
        assert!(!zf(0x0E, 0));
        // When dil == 1 (quarter-size copy requested), the scene copy stays bound.
        assert!(!zf(0x0B, 1));
        assert!(!zf(0x2B, 1));
    }
}
