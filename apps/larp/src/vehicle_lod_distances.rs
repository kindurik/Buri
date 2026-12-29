// Adapted from PengVIn 0.3.3 (`crates/pengvin-game/src/vehicle_lod_distances.rs`, GPL-3.0-or-later).

//! Retail `1.0.2.1` append-site guard preventing stack buffer overflow in the
//! vehicle detail/LOD distance updater (`+0x3D4_3BD0`).
//!
//! During high-FPS pause menus, `title+0x314_B2A0` appends unbounded duplicate
//! entries into `[this + 0x4CC]` / `[this + 0x4D0]`, which overflows the fixed
//! 256-float stack array at `[rsp + 0x1B8]` when `+0x3D4_3BD0` next runs.
//! Places a verified `call_stub` guard at `+0x314_BC94` that compacts the list
//! in-place down to `<= 34` most recent distinct entries whenever the count
//! reaches `MAX_SAFE_EXTRA = 35`.
//! `LARP_VEHICLE_LOD_GUARD=0` leaves the title's code untouched.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SWITCH: &str = "LARP_VEHICLE_LOD_GUARD";

/// Context around the sole extra-point append check in `title+0x314_B2A0`.
const APPEND_CONTEXT_RVA: usize = 0x314_BC8F;
const APPEND_CONTEXT_BYTES: [u8; 23] = [
    0x48, 0x8B, 0x54, 0x24, 0x40, 0x8B, 0x85, 0xCC, 0x04, 0x00, 0x00, 0x3B, 0x85, 0xC8, 0x04, 0x00,
    0x00, 0x0F, 0x85, 0xB1, 0x02, 0x00, 0x00,
];

/// Patch site inside `title+0x314_B2A0`: `mov eax, [rbp+0x4cc]; cmp eax, [rbp+0x4c8]` (12 bytes).
const APPEND_GUARD_RVA: usize = 0x314_BC94;
const APPEND_GUARD_BYTES: [u8; 12] = [
    0x8B, 0x85, 0xCC, 0x04, 0x00, 0x00, 0x3B, 0x85, 0xC8, 0x04, 0x00, 0x00,
];

/// Fast-path append store in `title+0x314_B2A0` (target of `jne` at `+0x314_BCA0`).
const APPEND_STORE_RVA: usize = 0x314_BF57;
const APPEND_STORE_BYTES: [u8; 45] = [
    0x48, 0x8B, 0xBD, 0xD0, 0x04, 0x00, 0x00, 0x8D, 0x48, 0x01, 0x89, 0xC0, 0x89, 0x8D, 0xCC, 0x04,
    0x00, 0x00, 0x48, 0x8B, 0x8C, 0x24, 0xC8, 0x00, 0x00, 0x00, 0x48, 0xC1, 0xE0, 0x05, 0xC5, 0xF8,
    0x29, 0x3C, 0x07, 0xC5, 0xFA, 0x11, 0x74, 0x07, 0x10, 0x88, 0x4C, 0x07, 0x14,
];

const STACK_ARRAY_INIT_RVA: usize = 0x3D4_3CE7;
const STACK_ARRAY_INIT_BYTES: [u8; 12] = [
    0x48, 0xC7, 0x84, 0x24, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
];

const EXTRA_COUNT_LOAD_RVA: usize = 0x3D4_3E00;
const EXTRA_COUNT_LOAD_BYTES: [u8; 7] = [0x44, 0x8B, 0xA6, 0xCC, 0x04, 0x00, 0x00];

const EXTRA_PTR_LOAD_RVA: usize = 0x3D4_3E15;
const EXTRA_PTR_LOAD_BYTES: [u8; 7] = [0x4C, 0x8B, 0xAE, 0xD0, 0x04, 0x00, 0x00];

const CAM_COUNT_CMP_RVA: usize = 0x3D4_4284;
const CAM_COUNT_CMP_BYTES: [u8; 7] = [0x83, 0x3D, 0x19, 0x2D, 0xE1, 0x06, 0x00];

const EXTRA_RESET_RVA: usize = 0x3D4_4BD4;
const EXTRA_RESET_BYTES: [u8; 10] = [0xC7, 0x86, 0xCC, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];

const APPEND_PUSH1_RVA: usize = 0x51E_CE45;
const APPEND_PUSH1_BYTES: [u8; 18] = [
    0x41, 0x8B, 0x4E, 0x04, 0x8D, 0x41, 0x01, 0x41, 0x89, 0x46, 0x04, 0xC4, 0xC1, 0x7A, 0x11, 0x44,
    0x8E, 0x08,
];

const APPEND_PUSH2_RVA: usize = 0x51E_CF70;
const APPEND_PUSH2_BYTES: [u8; 16] = [
    0x41, 0x89, 0xC1, 0xFF, 0xC0, 0x41, 0x89, 0x46, 0x04, 0xC4, 0x81, 0x7A, 0x11, 0x6C, 0x8E, 0x08,
];

const CAM_COUNT_RVA: usize = 0xAB5_6FA4;
const STACK_DISTANCES_CAP: usize = 0x100;
const MAX_SECONDARY_CAMS: u32 = 6;
const MAX_SAFE_EXTRA: usize = (STACK_DISTANCES_CAP / (MAX_SECONDARY_CAMS as usize + 1)) - 1;
const EXTRA_COUNT_OFFSET: usize = 0x4CC;
const EXTRA_PTR_OFFSET: usize = 0x4D0;
const EXTRA_ENTRY_STRIDE: usize = 0x20;
const EXTRA_KEY_LEN: usize = 21;

const ANCHORS: [(usize, &[u8]); 9] = [
    (APPEND_CONTEXT_RVA, &APPEND_CONTEXT_BYTES),
    (APPEND_STORE_RVA, &APPEND_STORE_BYTES),
    (STACK_ARRAY_INIT_RVA, &STACK_ARRAY_INIT_BYTES),
    (EXTRA_COUNT_LOAD_RVA, &EXTRA_COUNT_LOAD_BYTES),
    (EXTRA_PTR_LOAD_RVA, &EXTRA_PTR_LOAD_BYTES),
    (CAM_COUNT_CMP_RVA, &CAM_COUNT_CMP_BYTES),
    (EXTRA_RESET_RVA, &EXTRA_RESET_BYTES),
    (APPEND_PUSH1_RVA, &APPEND_PUSH1_BYTES),
    (APPEND_PUSH2_RVA, &APPEND_PUSH2_BYTES),
];

static CAM_COUNT: AtomicUsize = AtomicUsize::new(0);
static CLAMPED: AtomicU64 = AtomicU64::new(0);

fn enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

#[inline]
fn max_extra_entries(cam_count: u32) -> usize {
    let per_point = cam_count.saturating_add(1).max(MAX_SECONDARY_CAMS + 1) as usize;
    (STACK_DISTANCES_CAP / per_point).saturating_sub(1)
}

#[inline]
fn max_before_append(cam_count: u32) -> usize {
    max_extra_entries(cam_count).saturating_sub(1)
}

fn compact_extra_entries(entries: &mut [[u8; EXTRA_ENTRY_STRIDE]], max_extra: usize) -> usize {
    if entries.len() <= max_extra {
        return entries.len();
    }
    let cap = max_extra.min(MAX_SAFE_EXTRA);
    if cap == 0 {
        return 0;
    }
    let mut kept = [[0u8; EXTRA_ENTRY_STRIDE]; MAX_SAFE_EXTRA];
    let mut kept_len = 0usize;
    for entry in entries.iter().rev() {
        let key = &entry[..EXTRA_KEY_LEN];
        if !kept[..kept_len].iter().any(|k| &k[..EXTRA_KEY_LEN] == key) {
            kept[kept_len] = *entry;
            kept_len += 1;
            if kept_len == cap {
                break;
            }
        }
    }
    kept[..kept_len].reverse();
    entries[..kept_len].copy_from_slice(&kept[..kept_len]);
    kept_len
}

unsafe fn sanitize_before_append(this: *mut u8, cam_count: u32) -> Option<(u32, u32)> {
    if this.is_null() {
        return None;
    }
    // SAFETY: caller guarantees `this` points to a live vehicle detail component
    // whose `[+0x4CC]` count matches the `[+0x4D0]` heap array when non-null.
    unsafe {
        let count_ptr = this.add(EXTRA_COUNT_OFFSET).cast::<u32>();
        let count = count_ptr.read();
        if count == 0 {
            return None;
        }
        let data_ptr = this
            .add(EXTRA_PTR_OFFSET)
            .cast::<*mut [u8; EXTRA_ENTRY_STRIDE]>()
            .read();
        if data_ptr.is_null() {
            count_ptr.write(0);
            return Some((count, 0));
        }
        let limit = max_before_append(cam_count);
        if (count as usize) <= limit {
            return None;
        }
        let entries = std::slice::from_raw_parts_mut(data_ptr, count as usize);
        let kept = compact_extra_entries(entries, limit) as u32;
        count_ptr.write(kept);
        Some((count, kept))
    }
}

extern "win64" fn compact_before_append(component: *mut u8) {
    let cam_count_addr = CAM_COUNT.load(Ordering::Relaxed);
    let cam_count = if cam_count_addr != 0 {
        // SAFETY: verified 4-byte-aligned global inside the mapped title image.
        unsafe { (cam_count_addr as *const u32).read_volatile() }
    } else {
        MAX_SECONDARY_CAMS
    };
    // SAFETY: `component` is `rbp` at `title+0x314_BC94` (the vehicle detail component).
    if let Some((old_count, new_count)) = unsafe { sanitize_before_append(component, cam_count) } {
        let clamped = CLAMPED.fetch_add(1, Ordering::Relaxed) + 1;
        if clamped == 1 || clamped.is_power_of_two() {
            tracing::info!(
                clamped,
                old_count,
                new_count,
                cam_count,
                "vehicle LOD distances: compacted extra-point list before append (title+0x314bc94)"
            );
        }
    }
}

fn append_guard_stub(helper_addr: usize) -> Vec<u8> {
    let slow_path = {
        let mut s = Vec::with_capacity(56);
        // Save all volatile Win64 GPRs (6 pushes = 48B; +8B return addr + 0x28 = 96B, 16B-aligned).
        s.extend_from_slice(&[
            0x51, // push rcx
            0x52, // push rdx
            0x41, 0x50, // push r8
            0x41, 0x51, // push r9
            0x41, 0x52, // push r10
            0x41, 0x53, // push r11
        ]);
        // sub rsp, 0x28                 ; Win64 shadow space + 16-byte stack alignment
        s.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
        // mov rcx, rbp                  ; arg0 = vehicle detail component
        s.extend_from_slice(&[0x48, 0x89, 0xE9]);
        // mov rax, imm64                ; compact_before_append
        s.extend_from_slice(&[0x48, 0xB8]);
        s.extend_from_slice(&(helper_addr as u64).to_le_bytes());
        // call rax
        s.extend_from_slice(&[0xFF, 0xD0]);
        // add rsp, 0x28
        s.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28]);
        s.extend_from_slice(&[
            0x41, 0x5B, // pop r11
            0x41, 0x5A, // pop r10
            0x41, 0x59, // pop r9
            0x41, 0x58, // pop r8
            0x5A, // pop rdx
            0x59, // pop rcx
        ]);
        // mov eax, dword ptr [rbp+0x4cc] ; reload compacted count
        s.extend_from_slice(&[0x8B, 0x85, 0xCC, 0x04, 0x00, 0x00]);
        s
    };

    let skip = i8::try_from(slow_path.len()).expect("slow path fits in rel8");
    let mut stub = Vec::with_capacity(11 + slow_path.len() + 7);
    // mov eax, dword ptr [rbp+0x4cc]
    stub.extend_from_slice(&[0x8B, 0x85, 0xCC, 0x04, 0x00, 0x00]);
    // cmp eax, MAX_SAFE_EXTRA (35)
    stub.extend_from_slice(&[0x83, 0xF8, MAX_SAFE_EXTRA as u8]);
    // jb .done
    stub.extend_from_slice(&[0x72, skip as u8]);
    stub.extend_from_slice(&slow_path);
    // .done:
    // cmp eax, dword ptr [rbp+0x4c8]
    stub.extend_from_slice(&[0x3B, 0x85, 0xC8, 0x04, 0x00, 0x00]);
    // ret
    stub.push(0xC3);
    stub
}

fn within_image(size: usize, rva: usize, len: usize) -> bool {
    rva.checked_add(len).is_some_and(|end| end <= size)
}

/// # Safety
/// `base..base + size` must map the retail title image identified by `hash`, and
/// no title thread may be running yet.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    if hash != BUILD {
        return;
    }
    if !enabled(std::env::var(SWITCH).ok().as_deref()) {
        tracing::info!("vehicle LOD distances: disabled by {SWITCH}");
        return;
    }
    if !within_image(size, CAM_COUNT_RVA, size_of::<u32>()) {
        tracing::warn!("vehicle LOD distances: camera count RVA outside image, skipping");
        return;
    }
    for (rva, expected) in ANCHORS {
        if !within_image(size, rva, expected.len()) {
            tracing::warn!(rva = format_args!("{rva:#x}"), "vehicle LOD distances: RVA outside image");
            return;
        }
        // SAFETY: bounds checked above; caller guarantees mapped image.
        let found = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) };
        if found != expected {
            tracing::warn!(rva = format_args!("{rva:#x}"), "vehicle LOD distances: retail bytes differ");
            return;
        }
    }
    CAM_COUNT.store(base + CAM_COUNT_RVA, Ordering::Relaxed);
    let stub = append_guard_stub(compact_before_append as *const () as usize);
    // SAFETY: verified 12-byte instruction pair at `+0x314_BC94` with no
    // mid-sequence branch targets; stub preserves all live registers.
    match unsafe { larp_loader::call_stub(base + APPEND_GUARD_RVA, &APPEND_GUARD_BYTES, &stub) } {
        Ok(()) => tracing::info!(
            rva = format_args!("{APPEND_GUARD_RVA:#x}"),
            max_safe_extra = MAX_SAFE_EXTRA,
            "vehicle LOD distances: append guard placed (PengVIn)"
        ),
        Err(error) => tracing::warn!(
            rva = format_args!("{APPEND_GUARD_RVA:#x}"),
            %error,
            "vehicle LOD distances: guard not placed"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_entry(id: u32, flag: u8, pad: u8) -> [u8; EXTRA_ENTRY_STRIDE] {
        let mut entry = [0u8; EXTRA_ENTRY_STRIDE];
        entry[0..4].copy_from_slice(&(id as f32).to_le_bytes());
        entry[20] = flag;
        // Bytes 21..32 are unwritten padding outside the 21-byte semantic key.
        entry[EXTRA_KEY_LEN..].fill(pad);
        entry
    }

    fn entry_id(entry: &[u8; EXTRA_ENTRY_STRIDE]) -> u32 {
        f32::from_le_bytes(entry[0..4].try_into().unwrap()) as u32
    }

    #[test]
    fn limits_keep_writes_and_reads_inside_256_floats() {
        for (cam_count, want_max, want_before) in [(0, 35, 34), (1, 35, 34), (6, 35, 34), (7, 31, 30), (128, 0, 0)] {
            assert_eq!(max_extra_entries(cam_count), want_max);
            assert_eq!(max_before_append(cam_count), want_before);
            if want_max > 0 {
                let per_point = (cam_count + 1).max(MAX_SECONDARY_CAMS + 1) as usize;
                assert!((1 + want_before + 1) * per_point <= STACK_DISTANCES_CAP);
            }
        }
    }

    #[test]
    fn compact_deduplicates_on_21_byte_key_and_keeps_most_recent() {
        let mut entries = Vec::new();
        for i in 0..100u32 {
            // Same semantic key modulo 10, varying unwritten padding bytes.
            entries.push(make_entry(i % 10, 1, (i & 0xFF) as u8));
        }
        let kept = compact_extra_entries(&mut entries, 34);
        assert_eq!(kept, 10);
        let ids: Vec<u32> = entries[..kept].iter().map(entry_id).collect();
        assert_eq!(ids, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let pads: Vec<u8> = entries[..kept].iter().map(|e| e[EXTRA_KEY_LEN]).collect();
        assert_eq!(pads, vec![90, 91, 92, 93, 94, 95, 96, 97, 98, 99]);
    }

    #[test]
    fn stub_encodes_expected_fast_path_and_return() {
        let stub = append_guard_stub(0x1122_3344_5566_7788);
        assert_eq!(&stub[..6], &[0x8B, 0x85, 0xCC, 0x04, 0x00, 0x00]);
        assert_eq!(&stub[6..9], &[0x83, 0xF8, MAX_SAFE_EXTRA as u8]);
        assert_eq!(stub[9], 0x72);
        assert_eq!(*stub.last().unwrap(), 0xC3);
    }
}
