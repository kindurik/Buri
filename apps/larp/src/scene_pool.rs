// Adapted from PengVIn 0.3.3 (`crates/pengvin-game/src/scene_pool.rs`, GPL-3.0-or-later).

//! Relocates the title's 47,500-entry scene queue (`+0x940bff0`, retail build `1.0.2.1`)
//! into a 128 MiB demand-paged buffer near the image so entry 47,501 can never overwrite
//! the queue cursor at `+0x957f170` and corrupt `.data`/`.pdata`. Zero extern hooks.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_loader::{patch, restore_bytes};

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(addr: *const c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void;
    fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
}

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

struct Site {
    at: usize,
    what: &'static str,
    bytes: &'static [u8],
}

const QUEUE: usize = 0x0940_bff0;
const BEFORE: usize = 0x093f_6820;
const GAP: usize = 0x1_57d0;
const ENTRY: usize = 0x20;
const MIB: usize = 1 << 20;
const _: () = assert!(QUEUE - BEFORE == GAP);
const _: () = assert!(0x957_f170 - QUEUE == 47_500 * ENTRY);

const ENTRIES: usize = 4 << 20;
const BYTES: usize = ENTRIES * ENTRY;
const _: () = assert!(BYTES == 128 * MIB);

const ALIGN: usize = 0x10_0000;
const WINDOW: usize = 0x7000_0000;
const FIELD: usize = 0xc;

static MOVED: AtomicUsize = AtomicUsize::new(0);

static BASE: [Site; 29] = [
    Site { at: 0x80d5d1, what: "queue base", bytes: &[0x48, 0x8d, 0x0d, 0x18, 0xea, 0xbf, 0x08] },
    Site { at: 0xd31124, what: "queue base", bytes: &[0x48, 0x8d, 0x0d, 0xc5, 0xae, 0x6d, 0x08] },
    Site { at: 0xd311bf, what: "queue base", bytes: &[0x48, 0x8d, 0x15, 0x2a, 0xae, 0x6d, 0x08] },
    Site { at: 0xd311ce, what: "queue base", bytes: &[0x4c, 0x8d, 0x0d, 0x1b, 0xae, 0x6d, 0x08] },
    Site { at: 0xd31220, what: "queue base", bytes: &[0x48, 0x8d, 0x05, 0xc9, 0xad, 0x6d, 0x08] },
    Site { at: 0xe49d18, what: "queue base", bytes: &[0x48, 0x8d, 0x05, 0xd1, 0x22, 0x5c, 0x08] },
    Site { at: 0x25f54ca, what: "queue base", bytes: &[0x48, 0x8d, 0x15, 0x1f, 0x6b, 0xe1, 0x06] },
    Site { at: 0x25f79e3, what: "queue base", bytes: &[0x4c, 0x8d, 0x3d, 0x06, 0x46, 0xe1, 0x06] },
    Site { at: 0x25fae6f, what: "queue base", bytes: &[0x4c, 0x8d, 0x35, 0x7a, 0x11, 0xe1, 0x06] },
    Site { at: 0x25fc412, what: "queue base", bytes: &[0x4c, 0x8d, 0x3d, 0xd7, 0xfb, 0xe0, 0x06] },
    Site { at: 0x25fd432, what: "queue base", bytes: &[0x48, 0x8d, 0x1d, 0xb7, 0xeb, 0xe0, 0x06] },
    Site { at: 0x25fdc55, what: "queue base", bytes: &[0x48, 0x8d, 0x2d, 0x94, 0xe3, 0xe0, 0x06] },
    Site { at: 0x25fea4c, what: "queue base", bytes: &[0x48, 0x8d, 0x2d, 0x9d, 0xd5, 0xe0, 0x06] },
    Site { at: 0x2600186, what: "queue base", bytes: &[0x4c, 0x8d, 0x35, 0x63, 0xbe, 0xe0, 0x06] },
    Site { at: 0x260098f, what: "queue base", bytes: &[0x4c, 0x8d, 0x2d, 0x5a, 0xb6, 0xe0, 0x06] },
    Site { at: 0x26015f3, what: "queue base", bytes: &[0x4c, 0x8d, 0x2d, 0xf6, 0xa9, 0xe0, 0x06] },
    Site { at: 0x2601863, what: "queue base", bytes: &[0x4c, 0x8d, 0x2d, 0x86, 0xa7, 0xe0, 0x06] },
    Site { at: 0x2601b7e, what: "queue base", bytes: &[0x4c, 0x8d, 0x2d, 0x6b, 0xa4, 0xe0, 0x06] },
    Site { at: 0x260263c, what: "queue base", bytes: &[0x48, 0x8d, 0x1d, 0xad, 0x99, 0xe0, 0x06] },
    Site { at: 0x2602b1d, what: "queue base", bytes: &[0x4c, 0x8d, 0x35, 0xcc, 0x94, 0xe0, 0x06] },
    Site { at: 0x26786e7, what: "queue base", bytes: &[0x48, 0x8d, 0x05, 0x02, 0x39, 0xd9, 0x06] },
    Site { at: 0x32aee16, what: "queue base", bytes: &[0x4c, 0x8d, 0x25, 0xd3, 0xd1, 0x15, 0x06] },
    Site { at: 0x32aee47, what: "queue base", bytes: &[0x4c, 0x8d, 0x25, 0xa2, 0xd1, 0x15, 0x06] },
    Site { at: 0x3d75839, what: "queue base", bytes: &[0x48, 0x8d, 0x0d, 0xb0, 0x67, 0x69, 0x05] },
    Site { at: 0x3d77249, what: "queue base", bytes: &[0x48, 0x8d, 0x0d, 0xa0, 0x4d, 0x69, 0x05] },
    Site { at: 0x544cb67, what: "queue base", bytes: &[0x48, 0x8d, 0x0d, 0x82, 0xf4, 0xfb, 0x03] },
    Site { at: 0x546c69d, what: "queue base", bytes: &[0x48, 0x8d, 0x0d, 0x4c, 0xf9, 0xf9, 0x03] },
    Site { at: 0x547bea4, what: "queue base", bytes: &[0x48, 0x8d, 0x35, 0x45, 0x01, 0xf9, 0x03] },
    Site { at: 0x547beb7, what: "queue base", bytes: &[0x48, 0x8d, 0x15, 0x32, 0x01, 0xf9, 0x03] },
];

static PLUS_FIELD: [Site; 2] = [
    Site { at: 0x220117a, what: "entry+0x18", bytes: &[0x48, 0x8d, 0xbc, 0x11, 0xe8, 0x57, 0x01, 0x00] },
    Site { at: 0x266b925, what: "entry+0x18", bytes: &[0x4f, 0x8d, 0xac, 0x02, 0xe8, 0x57, 0x01, 0x00] },
];

static PLUS: [Site; 7] = [
    Site { at: 0x10e0d32, what: "entry addr", bytes: &[0x4c, 0x8d, 0xac, 0x11, 0xd0, 0x57, 0x01, 0x00] },
    Site { at: 0x10e0d3a, what: "entry addr", bytes: &[0x48, 0x8d, 0xac, 0x10, 0xd0, 0x57, 0x01, 0x00] },
    Site { at: 0x25f550e, what: "entry addr", bytes: &[0x48, 0x8d, 0x94, 0x08, 0xd0, 0x57, 0x01, 0x00] },
    Site { at: 0x25f5516, what: "entry addr", bytes: &[0x49, 0x8d, 0x8c, 0x08, 0xd0, 0x57, 0x01, 0x00] },
    Site { at: 0x3d758fd, what: "entry addr", bytes: &[0x48, 0x8d, 0x84, 0x08, 0xd0, 0x57, 0x01, 0x00] },
    Site { at: 0x3d77272, what: "entry addr", bytes: &[0x4c, 0x8d, 0x8c, 0x0a, 0xd0, 0x57, 0x01, 0x00] },
    Site { at: 0x547c0bb, what: "entry addr", bytes: &[0x48, 0x8d, 0x84, 0x01, 0xd0, 0x57, 0x01, 0x00] },
];

static MINUS: [Site; 2] = [
    Site { at: 0x266b8b0, what: "entry index", bytes: &[0x48, 0x8d, 0x84, 0x08, 0x30, 0xa8, 0xfe, 0xff] },
    Site { at: 0x3d771d7, what: "entry index", bytes: &[0x48, 0x8d, 0x84, 0x08, 0x30, 0xa8, 0xfe, 0xff] },
];

static FIELD_READ: Site = Site {
    at: 0x547bff3,
    what: "first bucket field",
    bytes: &[0x45, 0x8b, 0x94, 0x02, 0xdc, 0x57, 0x01, 0x00],
};

static ENTRY0: Site = Site {
    at: 0x547bf6c,
    what: "entry 0 field",
    bytes: &[0x44, 0x8b, 0x1d, 0x89, 0x00, 0xf9, 0x03],
};

static ADD: [Site; 5] = [
    Site { at: 0x2200f2f, what: "entry index", bytes: &[0x48, 0x81, 0xc7, 0x30, 0xa8, 0xfe, 0xff] },
    Site { at: 0x3d758bd, what: "entry index", bytes: &[0x49, 0x81, 0xc0, 0x30, 0xa8, 0xfe, 0xff] },
    Site { at: 0x3d758ea, what: "page count", bytes: &[0x41, 0x81, 0xc0, 0x30, 0xa8, 0xfe, 0xff] },
    Site { at: 0x546c604, what: "used pages", bytes: &[0x48, 0x81, 0xc1, 0x30, 0xa8, 0xfe, 0xff] },
    Site { at: 0x547bf84, what: "queue length", bytes: &[0x48, 0x81, 0xc1, 0x30, 0xa8, 0xfe, 0xff] },
];

fn sites() -> impl Iterator<Item = &'static Site> {
    BASE.iter()
        .chain(PLUS.iter())
        .chain(PLUS_FIELD.iter())
        .chain(MINUS.iter())
        .chain([&FIELD_READ, &ENTRY0])
        .chain(ADD.iter())
}

fn rip(base: usize, site: &Site) -> i64 {
    (base + site.at + site.bytes.len()) as i64
}

fn rewritten(site: &Site, field: usize, value: i64) -> Option<Vec<u8>> {
    let value = i32::try_from(value).ok()?;
    let mut code = site.bytes.to_vec();
    code[field..field + 4].copy_from_slice(&value.to_le_bytes());
    Some(code)
}

fn patches(base: usize, new_base: usize) -> Option<Vec<(&'static Site, Vec<u8>)>> {
    let before = (base + BEFORE) as i64;
    let new_base = new_base as i64;
    let mut out = Vec::with_capacity(47);
    for site in &BASE {
        out.push((site, rewritten(site, 3, new_base - rip(base, site))?));
    }
    for site in &PLUS {
        out.push((site, rewritten(site, 4, new_base - before)?));
    }
    for site in &PLUS_FIELD {
        out.push((site, rewritten(site, 4, new_base + 0x18 - before)?));
    }
    for site in &MINUS {
        out.push((site, rewritten(site, 4, before - new_base)?));
    }
    out.push((&FIELD_READ, rewritten(&FIELD_READ, 4, new_base + FIELD as i64 - before)?));
    out.push((&ENTRY0, rewritten(&ENTRY0, 3, new_base + FIELD as i64 - rip(base, &ENTRY0))?));
    for site in &ADD {
        out.push((site, rewritten(site, 3, before - new_base)?));
    }
    Some(out)
}

/// Reserves and commits a 128 MiB demand-paged buffer within 1.75 GiB above `base`.
fn reserve_near(base: usize, size: usize) -> Option<usize> {
    let start = base.checked_add(size)?.checked_next_multiple_of(ALIGN)?;
    let limit = base.checked_add(WINDOW)?.checked_sub(BYTES)?;
    let mut addr = start;
    while addr <= limit {
        // SAFETY: requesting a new private allocation at a specific aligned VA.
        let p = unsafe { VirtualAlloc(addr as *const _, BYTES, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if !p.is_null() {
            let got = p as usize;
            if got >= start && got <= limit {
                return Some(got);
            }
            // SAFETY: freeing an allocation we just created outside the requested window.
            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
        }
        addr = addr.checked_add(4 * ALIGN)?;
    }
    None
}

/// # Safety
/// `base..base + size` must map the retail title image identified by `hash`, stay mapped
/// for the lifetime of the process, and no title thread may be executing yet.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    if hash != BUILD {
        return;
    }
    for site in sites() {
        if site.at.checked_add(site.bytes.len()).is_none_or(|end| end > size) {
            tracing::warn!(at = format_args!("{:#x}", site.at), "scene queue: RVA outside image");
            return;
        }
        // SAFETY: bounds checked above; idle image.
        let found = unsafe { std::slice::from_raw_parts((base + site.at) as *const u8, site.bytes.len()) };
        if found != site.bytes {
            tracing::warn!(at = format_args!("{:#x}", site.at), what = site.what, "scene queue: bytes differ, skipped");
            return;
        }
    }
    let Some(new_base) = reserve_near(base, size) else {
        tracing::warn!("scene queue: could not reserve 128 MiB within 32-bit reach");
        return;
    };
    let Some(writes) = patches(base, new_base) else {
        // SAFETY: freeing unused allocation.
        unsafe { VirtualFree(new_base as *mut _, 0, MEM_RELEASE) };
        tracing::warn!("scene queue: displacement out of reach");
        return;
    };
    let mut placed: Vec<(usize, &'static [u8])> = Vec::with_capacity(writes.len());
    for (site, code) in &writes {
        let addr = base + site.at;
        // SAFETY: exact retail bytes verified above; idle image.
        if let Err(error) = unsafe { patch(addr, site.bytes, code) } {
            tracing::warn!(at = format_args!("{:#x}", site.at), %error, "scene queue: patch failed, rolling back");
            for (prev_addr, prev_bytes) in placed.into_iter().rev() {
                let _ = unsafe { restore_bytes(prev_addr, prev_bytes) };
            }
            unsafe { VirtualFree(new_base as *mut _, 0, MEM_RELEASE) };
            return;
        }
        placed.push((addr, site.bytes));
    }
    MOVED.store(new_base, Ordering::Relaxed);
    tracing::info!(
        to = format_args!("{new_base:#x}"),
        entries = ENTRIES,
        references = placed.len(),
        "scene queue: relocated to 128 MiB demand-paged buffer"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disp32(code: &[u8], field: usize) -> i64 {
        i64::from(i32::from_le_bytes(code[field..field + 4].try_into().unwrap()))
    }

    #[test]
    fn patches_retarget_all_47_sites_and_preserve_identity() {
        let base = 0x1_4000_0000usize;
        let expected_count = BASE.len() + PLUS.len() + PLUS_FIELD.len() + MINUS.len() + 2 + ADD.len();
        assert_eq!(expected_count, 47);

        let identity = patches(base, base + QUEUE).expect("stock queue in reach");
        assert_eq!(identity.len(), expected_count);
        for (site, code) in identity {
            assert_eq!(code, site.bytes, "identity mismatch at {:#x}", site.at);
        }

        let new_base = base + 0x1000_0000;
        let moved = patches(base, new_base).expect("relocated queue in reach");
        assert_eq!(moved.len(), expected_count);
        let before = (base + BEFORE) as i64;
        let target = new_base as i64;
        for (site, code) in moved {
            let field = code.len() - 4;
            let d = disp32(&code, field);
            if BASE.iter().any(|s| s.at == site.at) {
                assert_eq!(rip(base, site) + d, target);
            } else if site.at == ENTRY0.at {
                assert_eq!(rip(base, site) + d, target + FIELD as i64);
            } else if PLUS.iter().any(|s| s.at == site.at) {
                assert_eq!(before + d, target);
            } else if PLUS_FIELD.iter().any(|s| s.at == site.at) {
                assert_eq!(before + d, target + 0x18);
            } else if site.at == FIELD_READ.at {
                assert_eq!(before + d, target + FIELD as i64);
            } else {
                assert_eq!((target - before) + d, 0);
            }
        }
    }
}
