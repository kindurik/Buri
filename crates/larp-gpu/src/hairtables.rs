//! Snapshot hair colour and strand-width uploads when recording the copy (#4932, larpcity/larp#3450).
//! Adapted from Tequila commit `31adb2df6` via Vodka Continued `b6f2bd9c` (GPL-3.0-or-later).
//!
//! The title fills three small textures from buffers every frame: two with
//! strand colours and one with strand widths. Each character references rows
//! whose positions can change as characters come and go. At 30 fps the title
//! can reuse the buffer before submission, so a deferred copy can pair this
//! frame's row indices with next frame's rows.
//!
//! The compute programs' descriptor tables identify the three textures
//! ([`views`], [`note_entries`]). Subsequent uploads to any of them are read
//! at recording in `crate::list`.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

use crate::descriptor::View;

/// The three tables: two for strand colours and one for strand widths.
const TABLE_COUNT: usize = 3;

/// The hair resolve's programs (`CS_ResolveToGBufferTiled_0` to `_7`).
const RESOLVE: [&str; 8] = [
    "1c8165626a581de4",
    "0ccc14877cbec21e",
    "a83a0864ccef9b67",
    "738350c1a01b713a",
    "d240837d597ce9d1",
    "f7fecc64e2b98ed5",
    "0c0380d9ec648626",
    "54bcc8478432ba15",
];
/// Makes vertices of hair strands using the width table.
const STRAND_WIDTH: &str = "72f552f4553fb5f9";
/// Where the resolve's first table (root slot 0) holds the colour views, in bytes.
pub(crate) const VIEWS_AT: [u64; 2] = [31 * 32, 32 * 32];
const RESOLVE_VIEWS: [(usize, u64); 2] = [(0, VIEWS_AT[0]), (1, VIEWS_AT[1])];
/// Where `STRAND_WIDTH`'s first table (root slot 0) holds the width view, in bytes (240 dwords).
const WIDTH_VIEWS: [(usize, u64); 1] = [(2, 30 * 32)];

/// The three textures, as the last resolve or width shader named them (0: none yet).
struct Tables {
    slots: [AtomicUsize; TABLE_COUNT],
    forgets: AtomicU64,
    lock: Mutex<()>,
}

static TABLES: Tables = Tables::new();

impl Tables {
    const fn new() -> Tables {
        Tables {
            slots: [const { AtomicUsize::new(0) }; TABLE_COUNT],
            forgets: AtomicU64::new(0),
            lock: Mutex::new(()),
        }
    }

    #[cfg(test)]
    fn note(&self, mut views: [Option<View>; 2]) {
        self.note_entries(&RESOLVE_VIEWS, |at| {
            if at == VIEWS_AT[0] { views[0].take() } else { views[1].take() }
        });
    }

    /// Resolve views outside our lock and publish only the listed `(table_index, byte_offset)`
    /// slots if no resource release interleaved between lookup and publication.
    fn note_entries(&self, entries: &[(usize, u64)], mut read_view: impl FnMut(u64) -> Option<View>) {
        if entries.is_empty() {
            return;
        }
        for _ in 0..2 {
            let before = self.forgets.load(Acquire);
            let mut resolved = [None; TABLE_COUNT];
            let mut unchanged = true;
            for &(table, at) in entries {
                if table < TABLE_COUNT && let Some(View::Shader(resource, _)) = read_view(at) {
                    resolved[table] = Some(resource);
                    if self.slots[table].load(Acquire) != resource {
                        unchanged = false;
                    }
                }
            }
            if unchanged && self.forgets.load(Acquire) == before {
                return;
            }
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            if self.forgets.load(Acquire) != before {
                continue;
            }
            for (slot, resource) in self.slots.iter().zip(resolved) {
                if let Some(resource) = resource {
                    slot.store(resource, Release);
                }
            }
            return;
        }
    }

    fn holds(&self, resource: usize) -> bool {
        resource != 0 && self.slots.iter().any(|t| t.load(Relaxed) == resource)
    }

    /// The title released `resource`: a new object at its address is not a
    /// table until a resolve or width shader names it.
    fn forget(&self, resource: usize) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.forgets.fetch_add(1, Release);
        for table in &self.slots {
            if table.load(Relaxed) == resource {
                table.store(0, Release);
            }
        }
    }
}

/// The `(table_index, byte_offset)` entries in root table 0 read by compute program `hash`.
pub(crate) fn views(hash: &str) -> &'static [(usize, u64)] {
    if RESOLVE.contains(&hash) {
        &RESOLVE_VIEWS
    } else if hash == STRAND_WIDTH {
        &WIDTH_VIEWS
    } else {
        &[]
    }
}

/// Whether the program `hash` reads any of the hair table textures.
pub(crate) fn resolves(hash: &str) -> bool {
    !views(hash).is_empty()
}

/// Record the hair table textures listed in `entries`, resolving each descriptor
/// byte offset outside the tables lock.
pub(crate) fn note_entries(entries: &[(usize, u64)], read_view: impl FnMut(u64) -> Option<View>) {
    TABLES.note_entries(entries, read_view);
}

/// The title released the object `resource` (`crate::resource`).
pub(crate) fn forget(resource: usize) {
    if resource != 0 {
        TABLES.forget(resource);
    }
}

/// Only uploads to a known table texture need a snapshot. A destination
/// described by a placed footprint is a buffer.
pub(crate) fn read_at_recording(footprint: bool, resource: usize) -> bool {
    let read = !footprint && TABLES.holds(resource);
    if read {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| tracing::info!("hair tables: snapshotting colour and width uploads at recording (#4932)"));
    }
    read
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_textures_the_last_resolve_named_are_tables() {
        let tables = Tables::new();
        assert!(!tables.holds(0) && !tables.holds(0x10));
        tables.note([Some(View::Shader(0x10, None)), Some(View::Shader(0x20, None))]);
        assert!(tables.holds(0x10) && tables.holds(0x20) && !tables.holds(0x30));
        tables.note([None, Some(View::Constant(0x30, 256))]);
        assert!(tables.holds(0x10) && tables.holds(0x20) && !tables.holds(0x30));
        tables.note([Some(View::Shader(0x40, None)), None]);
        assert!(tables.holds(0x40) && !tables.holds(0x10));
    }

    #[test]
    fn a_released_table_is_forgotten_and_only_it() {
        let tables = Tables::new();
        tables.note([Some(View::Shader(0x10, None)), Some(View::Shader(0x20, None))]);
        tables.forget(0x10);
        assert!(!tables.holds(0x10) && tables.holds(0x20));
        tables.forget(0x30);
        assert!(tables.holds(0x20));
        tables.note([Some(View::Shader(0x10, None)), None]);
        assert!(tables.holds(0x10) && tables.holds(0x20));
    }

    #[test]
    fn only_a_copy_into_a_table_texture_is_read_at_recording() {
        TABLES.note([Some(View::Shader(0x7a10, None)), Some(View::Shader(0x7a20, None))]);
        assert!(read_at_recording(false, 0x7a10) && read_at_recording(false, 0x7a20));
        assert!(!read_at_recording(true, 0x7a10));
        assert!(!read_at_recording(false, 0x7a30) && !read_at_recording(false, 0));
        forget(0x7a10);
        assert!(!read_at_recording(false, 0x7a10) && read_at_recording(false, 0x7a20));
        forget(0x7a20);
    }

    #[test]
    fn a_table_copy_keeps_the_rows_it_had_when_recorded() {
        let mut rows = vec![0x11u8; 64 * 4 * 150];
        let mut upload = vec![0u8; rows.len()];
        crate::host::fill_at_recording(upload.as_mut_ptr(), rows.as_ptr(), rows.len());
        rows.fill(0x22);
        assert!(upload.iter().all(|&b| b == 0x11), "the copy took the next frame's rows");
    }

    #[test]
    fn views_identify_colour_resolve_and_strand_width_shaders() {
        for hash in RESOLVE {
            assert_eq!(views(hash), &[(0, 31 * 32), (1, 32 * 32)][..], "{hash}");
            assert!(resolves(hash), "{hash}");
        }
        assert_eq!(views("72f552f4553fb5f9"), &[(2, 30 * 32)][..]);
        assert!(resolves("72f552f4553fb5f9"));
        assert!(!resolves("9a33a94e28209a2f"));
        assert!(!resolves("1c81") && !resolves(""));
    }

    #[test]
    fn note_entries_updates_width_slot_without_clobbering_colours_and_forget_clears_it() {
        let tables = Tables::new();
        tables.note_entries(views("1c8165626a581de4"), |at| match at {
            992 => Some(View::Shader(0x10, None)),
            1024 => Some(View::Shader(0x20, None)),
            _ => None,
        });
        assert!(tables.holds(0x10) && tables.holds(0x20));
        tables.note_entries(views("72f552f4553fb5f9"), |at| {
            assert_eq!(at, 30 * 32);
            Some(View::Shader(0x30, None))
        });
        assert!(tables.holds(0x10) && tables.holds(0x20) && tables.holds(0x30));
        tables.forget(0x30);
        assert!(!tables.holds(0x30) && tables.holds(0x10) && tables.holds(0x20));
    }
}
