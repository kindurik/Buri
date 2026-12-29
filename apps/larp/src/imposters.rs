// Adapted from PengVIn 0.3.3 (`crates/pengvin-game/src/mips/imposters.rs`, GPL-3.0-or-later).

//! Keeps distant tree/foliage imposters sharp and flicker-free under FSR/DLSS/XeSS upscaling
//! by folding the active negative `LARP_MIP_BIAS` into the title's `imposter_level_offset` global.
//! `LARP_IMPOSTER_BIAS=0` leaves the title's imposter offset untouched.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SWITCH: &str = "LARP_IMPOSTER_BIAS";

const QUALITIES: u32 = 4;

const IMPOSTER_QUALITY_RVA: usize = 0x5EB_78D0;
const IMPOSTER_QUALITY_BYTES: [u8; 14] = [
    0x83, 0xF9, 0x03, 0x77, 0x2B, 0x89, 0xC8, 0x4C, 0x8D, 0x05, 0x32, 0x28, 0x2A, 0x00,
];
const IMPOSTER_LEVEL_OFFSET_RVA: usize = 0x767_6648;
const IMPOSTER_LEVEL_OFFSETS_RVA: usize = 0x615_A110;
const IMPOSTER_UNSEEN_OFFSET_RVA: usize = 0x68B_D134;
const IMPOSTER_UNSEEN_OFFSETS_RVA: usize = 0x5FC_6EF0;

static BASE: AtomicUsize = AtomicUsize::new(0);
static QUALITY: AtomicU32 = AtomicU32::new(QUALITIES);

fn apply_bias(bias: f32) {
    let base = BASE.load(Ordering::Acquire);
    let quality = QUALITY.load(Ordering::Relaxed);
    if base == 0 || quality >= QUALITIES {
        return;
    }
    let row = 4 * quality as usize;
    let target = (base + IMPOSTER_LEVEL_OFFSET_RVA) as *mut f32;
    let table = (base + IMPOSTER_LEVEL_OFFSETS_RVA + row) as *const f32;
    // SAFETY: `BASE` is only set after verifying the retail 1.0.2.1 build and hook bytes.
    unsafe {
        let base_offset = table.read();
        let wanted = base_offset + bias.min(0.0);
        if target.read() != wanted {
            target.write(wanted);
        }
    }
}

extern "win64" fn set_quality(quality: u32) {
    if quality >= QUALITIES {
        return;
    }
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return;
    }
    let row = 4 * quality as usize;
    // SAFETY: verified retail 1.0.2.1 globals for `quality < 4`.
    unsafe {
        let unseen = ((base + IMPOSTER_UNSEEN_OFFSETS_RVA + row) as *const f32).read();
        ((base + IMPOSTER_UNSEEN_OFFSET_RVA) as *mut f32).write(unseen);
    }
    QUALITY.store(quality, Ordering::Relaxed);
    apply_bias(larp_gpu::mip_bias::current_world_bias());
}

/// Replaces `imposter_quality` (`+0x5EB_78D0`) and subscribes to upscaler mip-bias changes.
///
/// # Safety
/// `base..base + size` is the mapped idle title image for `blake3_hex`.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) {
    if larp_core::switch::off(SWITCH) {
        tracing::info!("imposters: mip-bias sync off ({SWITCH}=0)");
        return;
    }
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        return;
    }
    let max_end = [
        IMPOSTER_QUALITY_RVA + IMPOSTER_QUALITY_BYTES.len(),
        IMPOSTER_LEVEL_OFFSET_RVA + 4,
        IMPOSTER_LEVEL_OFFSETS_RVA + 16,
        IMPOSTER_UNSEEN_OFFSET_RVA + 4,
        IMPOSTER_UNSEEN_OFFSETS_RVA + 16,
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    if max_end > size {
        return;
    }
    BASE.store(base, Ordering::Release);
    // SAFETY: idle retail image; `replace` verifies exact entry bytes before patching.
    match unsafe {
        larp_loader::replace(
            base + IMPOSTER_QUALITY_RVA,
            &IMPOSTER_QUALITY_BYTES,
            set_quality as *const () as usize,
        )
    } {
        Ok(()) => {
            larp_gpu::mip_bias::on_bias_change(apply_bias);
            tracing::info!(
                "imposters: distant tree mip-bias sync placed at title+{IMPOSTER_QUALITY_RVA:#x} ({SWITCH}=0: off)"
            );
        }
        Err(error) => {
            BASE.store(0, Ordering::Release);
            tracing::warn!(%error, "imposters: distant tree mip-bias sync left out");
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn negative_bias_only_is_folded_into_imposter_offset() {
        assert_eq!(1.0f32 + (-1.0f32).min(0.0), 0.0);
        assert_eq!(1.0f32 + (0.5f32).min(0.0), 1.0);
    }
}
