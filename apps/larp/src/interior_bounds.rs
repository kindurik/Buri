//! An interior without bounds yet is passed over by the title's scan of its interiors.
//!
//! Adapted from Suspect v2.4.0 (`engine/apps/suspect/src/interior_bounds.rs`, after PengVIn, GPL-3.0-or-later).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::title_code::{self, Site};

const SCAN: Site = Site {
    at: 0x50E_7321,
    bytes: &[
        0x4A, 0x8B, 0x8C, 0x2B, 0x88, 0x01, 0x00, 0x00, 0xE8, 0xE2, 0x02, 0x00, 0x00, 0xC5, 0xF8, 0x28, 0x08, 0xC5, 0xF8, 0x28,
        0x50, 0x10, 0xC5, 0xF0, 0xC2, 0xC2, 0x02, 0xC5, 0xF8, 0x50, 0xC0, 0xF6, 0xD0, 0xA8, 0x07, 0x0F, 0x85, 0x9C, 0x00, 0x00,
        0x00,
    ],
};
const CALL: usize = 8;
const CALL_BYTES: [u8; 5] = [0xE8, 0xE2, 0x02, 0x00, 0x00];
const BOUNDS_OF: Site = Site { at: 0x50E_7610, bytes: &[0x48, 0x8D, 0x41, BOUNDS as u8, 0xC3] };
const BOUNDS: usize = 0x70;

#[allow(dead_code)]
#[repr(C, align(16))]
struct Box3 {
    least: [f32; 4],
    greatest: [f32; 4],
}

static EMPTY: Box3 = Box3 { least: [1.0, 1.0, 1.0, 0.0], greatest: [-1.0, -1.0, -1.0, 0.0] };
static PASSED: AtomicU64 = AtomicU64::new(0);

extern "system" fn bounds(object: usize) -> usize {
    if object != 0 {
        return object.wrapping_add(BOUNDS);
    }
    let passed = PASSED.fetch_add(1, Relaxed) + 1;
    if title_code::to_say(passed) {
        tracing::info!("interior bounds: {passed} interiors without bounds passed over so far (said at 1, 2, 4, 8, ...)");
    }
    &raw const EMPTY as usize
}

/// # Safety
/// `base` is a mapped image that reaches past both, and no title code runs yet.
unsafe fn place(base: usize) -> Result<(), String> {
    // SAFETY: by the contract.
    unsafe { title_code::compare(base, &[&SCAN, &BOUNDS_OF]) }?;
    // SAFETY: a direct call, compared above; ours takes and answers the same.
    unsafe { larp_loader::call_site(base + SCAN.at + CALL, &CALL_BYTES, bounds as *const () as usize) }
        .map_err(|e| e.to_string())
}

pub fn install(blake3_hex: &str, base: usize) {
    title_code::guard(
        blake3_hex,
        "LARP_INTERIOR_BOUNDS_GUARD",
        "interior bounds",
        "an interior without bounds ends the game",
        // SAFETY: the mapped image of the build, before any title thread runs.
        || unsafe { place(base) },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_call_is_the_one_of_the_function_that_answers_the_bounds() {
        assert_eq!(SCAN.bytes[CALL..CALL + 5], CALL_BYTES);
        let distance = u32::from_le_bytes(CALL_BYTES[1..].try_into().unwrap()) as usize;
        assert_eq!(SCAN.at + CALL + 5 + distance, BOUNDS_OF.at);
    }

    #[test]
    fn an_object_answers_as_before_and_none_an_empty_box() {
        assert_eq!(bounds(0x1234_5000), 0x1234_5070);
        let at = bounds(0);
        assert_eq!(at % 16, 0);
        // SAFETY: the box above.
        let empty = unsafe { &*(at as *const Box3) };
        assert!((0..3).all(|axis| empty.least[axis] > empty.greatest[axis]));
    }

    #[cfg(windows)]
    mod run {
        use super::*;
        use crate::title_code::image::Image;

        #[allow(dead_code)]
        #[repr(C, align(16))]
        struct Interior {
            before: [u8; BOUNDS],
            bounds: Box3,
        }

        type Scan = extern "system" fn(*const usize) -> u32;

        #[test]
        fn the_scan_passes_over_an_interior_without_bounds() {
            if !std::arch::is_x86_feature_detected!("avx") {
                return;
            }
            let image = Image::new(&[&SCAN, &BOUNDS_OF]);
            let before = [0x53, 0x41, 0x55, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCB, 0x45, 0x31, 0xED];
            image.write(SCAN.at - before.len(), &before);
            let leave = |answer| [0xB8, answer, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0x41, 0x5D, 0x5B, 0xC3];
            image.write(SCAN.at + SCAN.bytes.len(), &leave(1));
            image.write(0x50E_73E6, &leave(0));
            // SAFETY: the code just written, for this signature.
            let scan = unsafe { std::mem::transmute::<usize, Scan>(image.base + SCAN.at - before.len()) };
            let ask = |object: usize| {
                let mut place = [0usize; 0x190 / 8];
                place[0x188 / 8] = object;
                scan(place.as_ptr())
            };
            let interior = |least, greatest| Interior { before: [0; BOUNDS], bounds: Box3 { least, greatest } };
            let whole = interior([-1.0, -2.0, -3.0, 0.0], [1.0, 2.0, 3.0, 0.0]);
            let turned = interior([-1.0, 5.0, -3.0, 0.0], [1.0, 2.0, 3.0, 0.0]);
            let both = || (ask(&raw const whole as usize), ask(&raw const turned as usize));
            assert_eq!(both(), (1, 0));
            // SAFETY: the code of the test's own image, which nothing runs now.
            unsafe { place(image.base) }.unwrap();
            assert_eq!(both(), (1, 0));
            assert_eq!(ask(0), 0);
        }

        #[test]
        fn other_code_is_left_as_it_is() {
            let sites = [&SCAN, &BOUNDS_OF];
            Image::new(&sites).refuses_other_code(&sites, place);
        }
    }
}
