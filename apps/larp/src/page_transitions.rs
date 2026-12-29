//! A page of the title's menus that moves to another screen forgets the animation it had on the last one.
//!
//! Adapted from Suspect v2.4.0 (`engine/apps/suspect/src/page_transitions.rs`, after PengVIn, GPL-3.0-or-later).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use crate::title_code::{self, Site};

const PLAY: Site = Site {
    at: 0x2A2_ECF0,
    bytes: &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x38, 0x48, 0x89, 0xCB, 0x48, 0x89, 0xD1, 0x44,
        0x89, 0xC7, 0x48, 0x89, 0xD6, 0xE8, 0x42, 0x3F, 0xAD, 0xFE, 0x48, 0x8B, 0x8B, 0x08, 0x03, 0x00, 0x00, 0xE8, 0x26, 0xD3,
        0xFF, 0xFF, 0x48, 0x85, 0xC0, 0x0F, 0x84, 0x94, 0x00, 0x00, 0x00, 0x8B, 0x8B, 0xD8, 0x02, 0x00, 0x00, 0x48, 0x8B, 0x93,
        0xE0, 0x02, 0x00, 0x00, 0x49, 0x89, 0xC7, 0x4C, 0x8D, 0xB3, 0xD8, 0x02, 0x00, 0x00, 0xE8, 0x61, 0x91, 0xB6, 0xFD, 0x84,
        0xC0, 0x74, 0x08, 0x4C, 0x89, 0xF1, 0xE8, 0x75, 0x59, 0x00, 0xFF,
    ],
};
const ENTERS_CALL: [u8; 5] = [0xE8, 0x51, 0x03, 0x00, 0x00];
const LEAVES_CALL: [u8; 5] = [0xE8, 0xFD, 0x00, 0x00, 0x00];
const ENTERS: Site = Site { at: 0x2A2_E99A, bytes: &ENTERS_CALL };
const LEAVES: Site = Site { at: 0x2A2_EBEE, bytes: &LEAVES_CALL };
const WIDGET_OF: Site = Site {
    at: 0x2A2_C040,
    bytes: &[0x48, 0x85, 0xC9, 0x74, 0x09, 0x48, 0x8B, 0x49, 0x08, 0xE9, 0x12, 0x53, 0xB6, 0xFD, 0x31, 0xC0, 0xC3],
};
const ANIMATIONS_OF: Site = Site {
    at: 0x1A3_47F0,
    bytes: &[
        0x48, 0x83, 0xEC, 0x28, 0xE8, 0x77, 0x77, 0xD3, 0xFE, 0x48, 0x89, 0xC1, 0x48, 0x83, 0xC4, 0x28, 0xE9, 0x6B, 0x8C, 0x8D,
        0x03,
    ],
};
const SITES: [&Site; 5] = [&PLAY, &ENTERS, &LEAVES, &WIDGET_OF, &ANIMATIONS_OF];

const NUMBER: usize = 0x2D8;
const ANIMATIONS: usize = 0x2E0;
const ANIMATED: usize = 0x308;

type Play = unsafe extern "system" fn(usize, usize, u32) -> usize;
type Lookup = unsafe extern "system" fn(usize) -> usize;

static BASE: AtomicUsize = AtomicUsize::new(0);
static FORGOTTEN: AtomicU64 = AtomicU64::new(0);

unsafe extern "system" fn play(shows: usize, started: usize, name: u32) -> usize {
    let base = BASE.load(Relaxed);
    // SAFETY: functions of the title, compared before the hook went in, with their signatures.
    unsafe {
        let widget_of = std::mem::transmute::<usize, Lookup>(base + WIDGET_OF.at);
        let animations_of = std::mem::transmute::<usize, Lookup>(base + ANIMATIONS_OF.at);
        let original = std::mem::transmute::<usize, Play>(base + PLAY.at);
        let animations = (shows + ANIMATIONS) as *mut usize;
        if animations.read() != 0 {
            let widget = widget_of(((shows + ANIMATED) as *const usize).read());
            if widget != 0 && animations.read() != animations_of(widget) {
                ((shows + NUMBER) as *mut u32).write(u32::MAX);
                animations.write(0);
                let forgotten = FORGOTTEN.fetch_add(1, Relaxed) + 1;
                if title_code::to_say(forgotten) {
                    tracing::info!(
                        "page transitions: a page moved to another screen and its last animation is forgotten \
                         ({forgotten} times so far; said at 1, 2, 4, 8, ...)"
                    );
                }
            }
        }
        original(shows, started, name)
    }
}

/// # Safety
/// `base` is a mapped image that holds every site for good, and no title code runs yet.
unsafe fn place(base: usize) -> Result<(), String> {
    // SAFETY: by the contract.
    unsafe { title_code::compare(base, &SITES) }?;
    BASE.store(base, Relaxed);
    for (site, call) in [(&ENTERS, &ENTERS_CALL), (&LEAVES, &LEAVES_CALL)] {
        // SAFETY: a direct call of the title's function, compared above; ours takes and answers the same.
        unsafe { larp_loader::call_site(base + site.at, call, play as *const () as usize) }
            .map_err(|e| format!("title+{:#x}: {e}", site.at))?;
    }
    Ok(())
}

pub fn install(blake3_hex: &str, base: usize) {
    title_code::guard(
        blake3_hex,
        "LARP_PAGE_TRANSITION_GUARD",
        "page transition",
        "a menu page that moved to another screen can end the game",
        // SAFETY: the mapped image of the build, before any title thread runs.
        || unsafe { place(base) },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn goes_to(site: &Site, at: usize) -> usize {
        let distance = i32::from_le_bytes(site.bytes[at + 1..at + 5].try_into().unwrap());
        (site.at + at + 5).wrapping_add_signed(distance as isize)
    }

    #[test]
    fn the_calls_are_those_of_the_function() {
        assert_eq!((goes_to(&ENTERS, 0), goes_to(&LEAVES, 0)), (PLAY.at, PLAY.at));
        assert_eq!(goes_to(&PLAY, 37), WIDGET_OF.at);
    }

    #[cfg(windows)]
    mod run {
        use super::*;
        use crate::title_code::image::Image;
        use std::sync::atomic::Ordering::SeqCst;

        static ASKED: AtomicUsize = AtomicUsize::new(0);
        static TIMES: AtomicUsize = AtomicUsize::new(0);

        fn image() -> Image {
            let image = Image::new(&SITES);
            image.write(goes_to(&PLAY, 25), &[0xC3]);
            image.write(goes_to(&WIDGET_OF, 9), &[0x48, 0x89, 0xC8, 0xC3]);
            image.write(goes_to(&ANIMATIONS_OF, 4), &[0x48, 0x8B, 0x01, 0xC3]);
            image.write(goes_to(&ANIMATIONS_OF, 16), &[0x48, 0x8D, 0x41, 0x40, 0xC3]);
            let mut plays = vec![0x48, 0xB8];
            plays.extend((ASKED.as_ptr() as u64).to_le_bytes());
            plays.extend([0x48, 0x89, 0x10, 0x48, 0xB8]);
            plays.extend((TIMES.as_ptr() as u64).to_le_bytes());
            plays.extend([0xF0, 0x48, 0xFF, 0x00, 0x31, 0xC0, 0xC3]);
            image.write(goes_to(&PLAY, 74), &plays);
            let end = [0x48, 0x83, 0xC4, 0x38, 0x5B, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5E, 0x41, 0x5F, 0xC3];
            image.write(PLAY.at + PLAY.bytes.len(), &end);
            image.write(PLAY.at + 51 + 0x94, &end);
            for call in [&ENTERS, &LEAVES] {
                image.write(call.at - 4, &[0x48, 0x83, 0xEC, 0x28]);
                image.write(call.at + 5, &[0x48, 0x83, 0xC4, 0x28, 0xC3]);
            }
            image
        }

        #[test]
        fn a_page_on_another_screen_asks_nothing_of_the_last_one() {
            let image = image();
            let screens = [[0usize; 16]; 2];
            let animations = |n: usize| &raw const screens[n] as usize + 0x40;
            let widget = [&raw const screens[1] as usize];
            let reference = [0usize, widget.as_ptr() as usize];
            let show = |call: &Site, number: u32, last: usize, reference: usize| {
                let mut shows = [0usize; ANIMATED / 8 + 1];
                shows[NUMBER / 8] = number as usize;
                shows[ANIMATIONS / 8] = last;
                shows[ANIMATED / 8] = reference;
                ASKED.store(0xBAD, SeqCst);
                let times = TIMES.load(SeqCst);
                // SAFETY: the code round the call, for this signature.
                unsafe { std::mem::transmute::<usize, Play>(image.base + call.at - 4)(shows.as_mut_ptr() as usize, 0, 7) };
                let asked = (TIMES.load(SeqCst) - times == 1).then(|| ASKED.load(SeqCst));
                (asked, shows[NUMBER / 8] as u32, shows[ANIMATIONS / 8])
            };
            let (old, new) = (animations(0), animations(1));
            let named = reference.as_ptr() as usize;

            assert_eq!(show(&ENTERS, 5, old, named), (Some(old), 5, old));
            // SAFETY: the code of the test's own image, which nothing runs now.
            unsafe { place(image.base) }.unwrap();
            for call in [&ENTERS, &LEAVES] {
                assert_eq!(show(call, 5, old, named), (Some(0), u32::MAX, 0), "the old screen");
                assert_eq!(show(call, 5, new, named), (Some(new), 5, new), "the same screen");
                assert_eq!(show(call, u32::MAX, 0, named), (Some(0), u32::MAX, 0), "no animation yet");
                assert_eq!(show(call, 5, old, 0), (None, 5, old), "no widget");
            }
        }

        #[test]
        fn other_code_is_left_as_it_is() {
            Image::new(&SITES).refuses_other_code(&SITES, place);
        }
    }
}
