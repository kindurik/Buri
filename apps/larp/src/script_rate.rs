//! The frame rate that the game tells its scripts.
//!
//! Without a frame-rate limit the engine asks the title for 1,000 FPS, so mission scripts that convert seconds
//! to frames wait ~16x too long. Without a limit they hear 60 now (the fastest console mode), while explicit
//! caps up to 300 are passed through unchanged.
//!
//! Adapted from Suspect v2.4.0 (`engine/apps/suspect/src/script_rate.rs`, after Coroq, GPL-3.0-or-later).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use crate::title_code::{self, Site};

const ASK_CALL: [u8; 5] = [0xE8, 0x5D, 0x77, 0x02, 0x00];
const ASK: Site = Site {
    at: 0x3E8_7E6E,
    bytes: &[0xE8, 0x5D, 0x77, 0x02, 0x00, 0x48, 0x8B, 0x4E, 0x08, 0x48, 0x98, 0x48, 0x89, 0x01],
};
const RATE: usize = 0x3EA_F5D0;
const FASTEST_MODE: i32 = 60;
const HIGHEST_LIMIT: i32 = 300;

static OWN: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn rate() -> i32 {
    static SAID: AtomicBool = AtomicBool::new(false);
    // SAFETY: the function the compared call went to: no arguments, a number back.
    let asked = unsafe { std::mem::transmute::<usize, unsafe extern "system" fn() -> i32>(OWN.load(Relaxed))() };
    let told = if asked > HIGHEST_LIMIT { FASTEST_MODE } else { asked };
    if !SAID.swap(true, Relaxed) {
        tracing::info!("script rate: a script asked for the frame rate and was told {told}; the title runs for {asked}");
    }
    told
}

/// # Safety
/// `base` is the mapped image of the build, before any title thread runs.
unsafe fn place(base: usize) -> Result<(), String> {
    // SAFETY: by the contract.
    unsafe { title_code::compare(base, &[&ASK]) }?;
    OWN.store(base + RATE, Relaxed);
    // SAFETY: a direct call of the title's function, compared above; ours takes and answers the same.
    unsafe { larp_loader::call_site(base + ASK.at, &ASK_CALL, rate as *const () as usize) }.map_err(|e| e.to_string())
}

pub fn install(blake3_hex: &str, base: usize) {
    title_code::guard(
        blake3_hex,
        "LARP_SCRIPT_RATE",
        "script frame rate",
        "without a frame-rate limit scripts are told 1,000 frames a second",
        // SAFETY: the mapped image of the build, before any title thread runs.
        || unsafe { place(base) },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_call_is_that_of_the_function() {
        let distance = i32::from_le_bytes(ASK_CALL[1..].try_into().unwrap());
        assert_eq!((ASK.at + 5).wrapping_add_signed(distance as isize), RATE);
        assert_eq!(ASK.bytes[..5], ASK_CALL);
    }

    #[cfg(windows)]
    #[test]
    fn scripts_hear_the_limit_and_without_one_the_fastest_mode() {
        use crate::title_code::image::Image;
        let image = Image::new(&[&ASK]);
        image.write(ASK.at - 8, &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE]);
        image.write(ASK.at + ASK.bytes.len(), &[0x48, 0x83, 0xC4, 0x20, 0x5E, 0xC3]);
        let told = |asked: u32| {
            let [a, b, c, d] = asked.to_le_bytes();
            image.write(RATE, &[0xB8, a, b, c, d, 0xC3]);
            let mut answer = i64::MIN;
            let call = [0, &raw mut answer as usize];
            // SAFETY: the code written above, given what the title gives its commands.
            unsafe {
                std::mem::transmute::<usize, unsafe extern "system" fn(*const usize)>(image.base + ASK.at - 8)(call.as_ptr());
            }
            answer
        };
        assert_eq!([30, 60, 1000].map(told), [30, 60, 1000]);
        // SAFETY: the test's own image.
        unsafe { place(image.base) }.unwrap();
        assert_eq!([0, 30, 40, 60, 61, 120, 300, 999, 1000].map(told), [0, 30, 40, 60, 61, 120, 300, 60, 60]);
        // SAFETY: as above.
        assert!(unsafe { place(image.base) }.is_err(), "placed once");
    }
}
