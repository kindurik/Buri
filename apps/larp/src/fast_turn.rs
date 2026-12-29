// Adapted from PengVIn 0.3.3 (`crates/pengvin-game/src/fast_turn.rs`, GPL-3.0-or-later).

//! Pure 6-byte inline `NOP` fix for fast camera turns (retail build `1.0.2.1`).
//!
//! Prevents the title from clamping `prevCam` closer to the current camera on
//! fast mouse turns (`+0x8752cf`), eliminating temporal GI/upscaler reprojection
//! ghosting and hitches during rapid turns.

use larp_loader::patch;

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const TURN_SPEED_AT: usize = 0x875_2cf;
const TURN_SPEED: [u8; 5] = [0xC4, 0x41, 0x78, 0x2E, 0xDC];
const HOLD_BACK_AT: usize = 0x875_2d4;
const HOLD_BACK: [u8; 6] = [0x0F, 0x87, 0x26, 0x03, 0x00, 0x00];
const NOP_6: [u8; 6] = [0x90; 6];

/// # Safety
/// `base..base + size` must map the retail title image identified by `hash`, and
/// no title thread may be executing yet.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    if hash != BUILD {
        return;
    }
    if HOLD_BACK_AT
        .checked_add(HOLD_BACK.len())
        .is_none_or(|end| end > size)
    {
        return;
    }
    // SAFETY: bounds checked above; idle image.
    let anchor = unsafe {
        std::slice::from_raw_parts((base + TURN_SPEED_AT) as *const u8, TURN_SPEED.len())
    };
    if anchor != TURN_SPEED {
        tracing::warn!("fast turns: anchor bytes differ at +0x8752cf, left untouched");
        return;
    }
    // SAFETY: exact anchor & target verified; 6-byte `ja rel32` replaced with NOPs.
    match unsafe { patch(base + HOLD_BACK_AT, &HOLD_BACK, &NOP_6) } {
        Ok(()) => tracing::info!("fast turns: previous camera hold-back removed"),
        Err(error) => tracing::warn!(%error, "fast turns: patch failed"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hold_back_follows_turn_speed_immediately() {
        assert_eq!(TURN_SPEED_AT + TURN_SPEED.len(), HOLD_BACK_AT);
        assert_eq!(HOLD_BACK.len(), NOP_6.len());
    }
}
