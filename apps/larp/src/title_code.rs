//! Shared helper for retail title-code guards (`event_pool.rs`, `interior_bounds.rs`,
//! `page_transitions.rs`, `script_rate.rs`): build hash check, byte comparison before
//! patching, and unified `larp_core::switch::off` gating.
//!
//! Adapted from Suspect v2.4.0 (`engine/apps/suspect/src/title_code.rs`, GPL-3.0-or-later).

/// The image whose code these guards were written for.
const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Code of the title: its offset in the image, and its bytes.
pub struct Site {
    pub at: usize,
    pub bytes: &'static [u8],
}

/// Puts a guard in with `place`, unless its switch says no or the image is of another build, and says in the log what came
/// of it. `without` is what the title does without the guard.
pub fn guard(blake3_hex: &str, switch: &str, what: &str, without: &str, place: impl FnOnce() -> Result<(), String>) {
    if larp_core::switch::off(switch) {
        tracing::info!("hook: {what} guard off ({switch}=0)");
        return;
    }
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        tracing::debug!("hook: none for this build ({what})");
        return;
    }
    match place() {
        Ok(()) => tracing::info!("hook: {what} guard on ({switch}=0 turns it off)"),
        Err(why) => tracing::warn!("hook: {what} guard not placed whole: {why}; {without}"),
    }
}

/// Compares all of `sites` with the image, before a guard writes to any of them.
///
/// # Safety
/// `base` is a mapped image that reaches past every site.
pub unsafe fn compare(base: usize, sites: &[&Site]) -> Result<(), String> {
    for site in sites {
        // SAFETY: inside the image, by the contract.
        if unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) } != site.bytes {
            return Err(format!("title+{:#x} is not the code this guard was written for", site.at));
        }
    }
    Ok(())
}

/// Whether a count is one to say in the log: 1, 2, 4, 8, ...
pub fn to_say(count: u64) -> bool {
    count.is_power_of_two()
}

/// Memory laid out as the title's image, for the guards' tests: only the pages that are written exist.
#[cfg(all(test, windows))]
pub mod image {
    use super::Site;
    use std::ffi::c_void;

    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(address: *const c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
        fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
    }

    /// Past every offset the guards name.
    const SIZE: usize = 0xA00_0000;

    pub struct Image {
        pub base: usize,
    }

    impl Image {
        pub fn new(sites: &[&Site]) -> Self {
            // SAFETY: addresses kept for this test alone.
            let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
            assert_ne!(base, 0);
            let image = Self { base };
            for site in sites {
                image.write(site.at, site.bytes);
            }
            image
        }

        pub fn write(&self, at: usize, bytes: &[u8]) {
            assert!(at + bytes.len() <= SIZE);
            // SAFETY: inside the addresses kept above; the pages of these bytes are made first.
            unsafe {
                let made = VirtualAlloc((self.base + at) as *const _, bytes.len(), MEM_COMMIT, PAGE_EXECUTE_READWRITE);
                assert!(!made.is_null());
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.base + at) as *mut u8, bytes.len());
            }
        }

        pub fn read(&self, at: usize, len: usize) -> Vec<u8> {
            // SAFETY: made in `write`.
            unsafe { std::slice::from_raw_parts((self.base + at) as *const u8, len) }.to_vec()
        }

        pub fn refuses_other_code(&self, sites: &[&Site], place: unsafe fn(usize) -> Result<(), String>) {
            let all = || sites.iter().map(|s| self.read(s.at, s.bytes.len())).collect::<Vec<_>>();
            for site in sites {
                for n in 0..site.bytes.len() {
                    let at = site.at + n;
                    let was = self.read(at, 1)[0];
                    self.write(at, &[was ^ 1]);
                    let before = all();
                    // SAFETY: the code of the test's own image, which nothing runs now.
                    let why = unsafe { place(self.base) }.expect_err("another build's code");
                    assert!(why.contains("not the code"), "title+{at:#x}: {why}");
                    assert_eq!(all(), before, "title+{at:#x}");
                    self.write(at, &[was]);
                }
            }
        }
    }

    impl Drop for Image {
        fn drop(&mut self) {
            // SAFETY: made in `new`, and nothing runs in it any more.
            unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn another_build_is_left_alone() {
        let mut placed = 0;
        let upper = BUILD.to_ascii_uppercase();
        for (hash, expected) in [("", 0), (&BUILD[1..], 0), (BUILD, 1), (upper.as_str(), 2)] {
            guard(hash, "LARP_TEST_NO_SUCH_SWITCH", "test", "nothing", || {
                placed += 1;
                Ok(())
            });
            assert_eq!(placed, expected, "{hash}");
        }
    }
}
