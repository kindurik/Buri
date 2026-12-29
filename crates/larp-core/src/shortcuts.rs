// Copyright (C) 2026 the Coroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from Coroq (`coroq-base/src/shortcuts.rs`) via VIctory Suspect v2.3.0.

//! Windows keyboard accessibility shortcuts that open a dialog over the game
//! (Sticky Keys on 5× Shift, Filter Keys on 8s Right Shift, Toggle Keys on 5s Num Lock).
//!
//! Sets the hotkey triggers aside while the game window is focused, never touches the
//! registry, preserves features a user already enabled, and restores on blur, exit, or crash.
//! `LARP_STICKY_KEYS_GUARD=0` leaves the shortcuts to Windows.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError, TryLockError};
use std::time::Duration;

const SWITCH: &str = "LARP_STICKY_KEYS_GUARD";
const IN_USE: u32 = 1;
const SHORTCUT: u32 = 4 | 8;
const WORDS: usize = 6;

struct Feature {
    name: &'static str,
    read: u32,
    write: u32,
    bytes: u32,
    key: &'static str,
}

const FEATURES: [Feature; 3] = [
    Feature { name: "Sticky Keys", read: 0x3a, write: 0x3b, bytes: 8, key: "StickyKeys" },
    Feature { name: "Toggle Keys", read: 0x34, write: 0x35, bytes: 8, key: "ToggleKeys" },
    Feature { name: "Filter Keys", read: 0x32, write: 0x33, bytes: 24, key: "Keyboard Response" },
];

const LOOKS_AGAIN: [Duration; 3] = [Duration::from_secs(1), Duration::from_secs(4), Duration::from_secs(10)];

type Settings = [u32; WORDS];
type Held = [[AtomicU32; WORDS]; FEATURES.len()];

static HELD: Held = [const { [const { AtomicU32::new(0) }; WORDS] }; FEATURES.len()];
static TURN: Mutex<()> = Mutex::new(());
static ENDED: AtomicBool = AtomicBool::new(false);
static TURNS: AtomicU64 = AtomicU64::new(0);

trait Keyboard {
    fn read(&self, feature: &Feature) -> Option<Settings>;
    fn saved(&self, feature: &Feature) -> Option<u32>;
    fn write(&self, feature: &Feature, settings: Settings) -> bool;
}

/// The game's window came to the front, or left the front.
pub fn window_in_front(front: bool) {
    if !guarded() {
        return;
    }
    let (names, turn) = {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        (turned(&system::Windows, &HELD, front, &ENDED), TURNS.fetch_add(1, Ordering::Relaxed) + 1)
    };
    if front {
        look_again(turn);
    }
    static SAID: AtomicBool = AtomicBool::new(false);
    if !names.is_empty() && !SAID.swap(true, Ordering::Relaxed) {
        tracing::info!(
            "keyboard: suppressed {} hotkeys while game window is focused ({SWITCH}=0: off)",
            names.join(", ")
        );
    }
}

fn look_again(turn: u64) {
    let _ = std::thread::Builder::new().name("larp-shortcuts".into()).spawn(move || {
        for wait in LOOKS_AGAIN {
            std::thread::sleep(wait);
            let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
            if TURNS.load(Ordering::Relaxed) != turn {
                return;
            }
            turned(&system::Windows, &HELD, true, &ENDED);
        }
    });
}

/// Restores held shortcuts immediately without blocking (safe in panic hooks).
pub fn put_back_now() {
    if let Some(_turn) = free(&TURN) {
        put_back(&system::Windows, &HELD);
    }
}

/// Permanently restores held shortcuts when the run ends or crashes.
pub fn put_back_for_good() {
    ENDED.store(true, Ordering::SeqCst);
    if let Some(_turn) = free(&TURN) {
        put_back(&system::Windows, &HELD);
    }
}

fn free(turn: &Mutex<()>) -> Option<MutexGuard<'_, ()>> {
    match turn.try_lock() {
        Ok(turn) => Some(turn),
        Err(TryLockError::Poisoned(turn)) => Some(turn.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

fn guarded() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !crate::switch::off(SWITCH))
}

fn turned(keyboard: &impl Keyboard, held: &Held, front: bool, ended: &AtomicBool) -> Vec<&'static str> {
    let names = if front && !ended.load(Ordering::SeqCst) { set_aside(keyboard, held) } else { Vec::new() };
    if !front || ended.load(Ordering::SeqCst) {
        put_back(keyboard, held);
    }
    names
}

fn quiet(mut settings: Settings) -> Settings {
    settings[1] &= !SHORTCUT;
    settings
}

fn to_put_back(keyboard: &impl Keyboard, feature: &Feature) -> Option<Settings> {
    let mut found = keyboard.read(feature)?;
    if found[1] & SHORTCUT == 0 {
        found[1] = keyboard.saved(feature).filter(|saved| saved & !SHORTCUT == found[1])?;
    }
    (found[1] & IN_USE == 0 && found[1] & SHORTCUT != 0).then_some(found)
}

fn set_aside(keyboard: &impl Keyboard, held: &Held) -> Vec<&'static str> {
    let mut names = Vec::new();
    for (feature, place) in FEATURES.iter().zip(held) {
        if place[0].load(Ordering::Acquire) != 0 {
            let kept: Settings = std::array::from_fn(|w| place[w].load(Ordering::Acquire));
            if keyboard.read(feature) == Some(kept) {
                keyboard.write(feature, quiet(kept));
            }
            continue;
        }
        let Some(found) = to_put_back(keyboard, feature) else { continue };
        for (word, value) in place.iter().zip(found).rev() {
            word.store(value, Ordering::Release);
        }
        if keyboard.write(feature, quiet(found)) {
            names.push(feature.name);
        } else {
            place[0].store(0, Ordering::Release);
        }
    }
    names
}

fn put_back(keyboard: &impl Keyboard, held: &Held) -> Vec<&'static str> {
    let mut names = Vec::new();
    for (feature, place) in FEATURES.iter().zip(held) {
        let found: Settings = std::array::from_fn(|w| place[w].load(Ordering::Acquire));
        if found[0] == feature.bytes
            && keyboard.read(feature) == Some(quiet(found))
            && keyboard.write(feature, found)
        {
            names.push(feature.name);
        }
        place[0].store(0, Ordering::Release);
    }
    names
}

#[cfg(windows)]
mod system {
    use super::{Feature, Keyboard, Settings};
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use std::sync::OnceLock;

    type Call = unsafe extern "system" fn(u32, u32, *mut c_void, u32) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegGetValueW(
            key: isize,
            path: *const u16,
            name: *const u16,
            flags: u32,
            kind: *mut u32,
            data: *mut c_void,
            bytes: *mut u32,
        ) -> i32;
    }

    pub(super) struct Windows;

    fn system_parameters() -> Option<Call> {
        const SYSTEM32: u32 = 0x800;
        static CALL: OnceLock<Option<Call>> = OnceLock::new();
        *CALL.get_or_init(|| {
            let name: Vec<u16> = "user32.dll\0".encode_utf16().collect();
            let found = unsafe {
                let module = LoadLibraryExW(name.as_ptr(), null_mut(), SYSTEM32);
                if module.is_null() { null_mut() } else { GetProcAddress(module, c"SystemParametersInfoW".as_ptr().cast()) }
            };
            (!found.is_null()).then(|| unsafe { std::mem::transmute::<*mut c_void, Call>(found) })
        })
    }

    impl Keyboard for Windows {
        fn read(&self, feature: &Feature) -> Option<Settings> {
            let mut settings = [feature.bytes, 0, 0, 0, 0, 0];
            let done = unsafe { system_parameters()?(feature.read, feature.bytes, settings.as_mut_ptr().cast(), 0) };
            (done != 0).then_some(settings)
        }

        fn saved(&self, feature: &Feature) -> Option<u32> {
            const USER: isize = 0x8000_0001_u32 as i32 as isize;
            const TEXT: u32 = 2;
            let path: Vec<u16> =
                format!("Control Panel\\Accessibility\\{}\0", feature.key).encode_utf16().collect();
            let name: Vec<u16> = "Flags\0".encode_utf16().collect();
            let mut text = [0u16; 16];
            let mut bytes = size_of_val(&text) as u32;
            let failed = unsafe {
                RegGetValueW(USER, path.as_ptr(), name.as_ptr(), TEXT, null_mut(), text.as_mut_ptr().cast(), &mut bytes)
            };
            let end = text.iter().position(|&c| c == 0)?;
            if failed != 0 { None } else { String::from_utf16_lossy(&text[..end]).trim().parse().ok() }
        }

        fn write(&self, feature: &Feature, mut settings: Settings) -> bool {
            system_parameters()
                .is_some_and(|call| unsafe { call(feature.write, feature.bytes, settings.as_mut_ptr().cast(), 0) } != 0)
        }
    }
}

#[cfg(not(windows))]
mod system {
    use super::{Feature, Keyboard, Settings};
    pub(super) struct Windows;
    impl Keyboard for Windows {
        fn read(&self, _: &Feature) -> Option<Settings> { None }
        fn saved(&self, _: &Feature) -> Option<u32> { None }
        fn write(&self, _: &Feature, _: Settings) -> bool { false }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    struct Pc {
        settings: RefCell<[Settings; 3]>,
        saved: [u32; 3],
        writes: Cell<usize>,
        refuses: bool,
    }

    impl Keyboard for Pc {
        fn read(&self, feature: &Feature) -> Option<Settings> {
            let at = FEATURES.iter().position(|f| f.read == feature.read)?;
            Some(self.settings.borrow()[at])
        }
        fn saved(&self, feature: &Feature) -> Option<u32> {
            FEATURES.iter().position(|f| f.key == feature.key).map(|at| self.saved[at])
        }
        fn write(&self, feature: &Feature, settings: Settings) -> bool {
            if self.refuses { return false; }
            let at = FEATURES.iter().position(|f| f.write == feature.write).unwrap();
            self.settings.borrow_mut()[at] = settings;
            self.writes.set(self.writes.get() + 1);
            true
        }
    }

    fn pc(flags: [u32; 3]) -> Pc {
        let [sticky, toggle, filter] = flags;
        let settings = [[8, sticky, 0, 0, 0, 0], [8, toggle, 0, 0, 0, 0], [24, filter, 1000, 1000, 500, 0]];
        Pc { settings: RefCell::new(settings), saved: flags, writes: Cell::new(0), refuses: false }
    }

    fn none() -> Held {
        std::array::from_fn(|_| std::array::from_fn(|_| AtomicU32::new(0)))
    }

    fn flags(pc: &Pc) -> [u32; 3] {
        pc.settings.borrow().map(|s| s[1])
    }

    const NEW_PC: [u32; 3] = [510, 62, 126];
    const SET_ASIDE: [u32; 3] = [498, 50, 114];

    #[test]
    fn shortcuts_suppressed_in_game_and_restored_after() {
        let (pc, held) = (pc(NEW_PC), none());
        let before = *pc.settings.borrow();
        assert_eq!(set_aside(&pc, &held), ["Sticky Keys", "Toggle Keys", "Filter Keys"]);
        assert_eq!(flags(&pc), SET_ASIDE);
        assert_eq!(put_back(&pc, &held), ["Sticky Keys", "Toggle Keys", "Filter Keys"]);
        assert_eq!(*pc.settings.borrow(), before);
    }

    #[test]
    fn active_accessibility_features_are_untouched() {
        let (pc, held) = (pc([510 | IN_USE, 50, 126 | IN_USE]), none());
        assert!(set_aside(&pc, &held).is_empty());
        assert_eq!((flags(&pc), pc.writes.get()), ([511, 50, 127], 0));
    }

    #[test]
    fn killed_run_leftovers_are_repaired_on_next_blur() {
        let (mut pc, held) = (pc(SET_ASIDE), none());
        pc.saved = NEW_PC;
        assert_eq!(set_aside(&pc, &held).len(), 3);
        assert_eq!(put_back(&pc, &held).len(), 3);
        assert_eq!(flags(&pc), NEW_PC);
    }
}
