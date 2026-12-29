// Adapted from PengVIn 0.3.3 (`crates/pengvin-game/src/skeleton_bone_lookup.rs`, GPL-3.0-or-later).

//! Bounds and null guards for the attachment break-transfer skeleton bone lookup
//! (`+0x131_A310` -> `+0x4DA_1090`), retail build `1.0.2.1`.
//!
//! Guards against `SEH 0xC0000005` use-after-free faults when a breakable entity shrinks its
//! `crSkeleton` chunk list and a stale `bone_index` walks past `m_NumChunks`.
//! `LARP_SKELETON_BONE_GUARD=0` leaves the title's code as is.

use larp_loader::{absolute_jump, jump_stub, restore_bytes};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SWITCH: &str = "LARP_SKELETON_BONE_GUARD";

/// Inline `crSkeletonData*` pointer capacity in `crSkeleton` (`+0x18 .. +0x198`).
const MAX_SKELETON_CHUNKS: u8 = 48;

const ENTITY_GUARD_AT: usize = 0x131_A8B8;
const ENTITY_GUARD: [u8; 10] = [0x48, 0x8B, 0x44, 0x24, 0x68, 0x48, 0x89, 0x4C, 0x24, 0x78];

const ENTITY_CONT_AT: usize = 0x131_A8C2;
const ENTITY_CONT: [u8; 12] = [
    0x8B, 0x68, 0x10, 0x48, 0x8B, 0x01, 0xFF, 0x90, 0x88, 0x02, 0x00, 0x00,
];

const SKEL_A_CALL_AT: usize = 0x131_A8DD;
const SKEL_A_CALL: [u8; 14] = [
    0x48, 0x8B, 0x4C, 0x24, 0x78, 0x48, 0x8B, 0x01, 0xFF, 0x90, 0xA8, 0x00, 0x00, 0x00,
];

const BONE_LOOKUP_AT: usize = 0x131_A8EB;
const BONE_LOOKUP: [u8; 23] = [
    0x8B, 0x54, 0x24, 0x74, 0x48, 0x89, 0xC1, 0x4C, 0x8D, 0x84, 0x24, 0xA0, 0x00, 0x00, 0x00, 0xE8,
    0x91, 0x67, 0xA8, 0x03, 0x8B, 0x48, 0x1C,
];

const BONE_CONT_AT: usize = 0x131_A902;
const BONE_CONT: [u8; 12] = [
    0x89, 0x4C, 0x24, 0x78, 0x48, 0x8B, 0x8C, 0x24, 0x80, 0x00, 0x00, 0x00,
];

const SKEL_B_CALL_AT: usize = 0x131_A927;
const SKEL_B_CALL: [u8; 9] = [0x48, 0x8B, 0x01, 0xFF, 0x90, 0xA8, 0x00, 0x00, 0x00];

const SKEL_B_GUARD_AT: usize = 0x131_A930;
const SKEL_B_GUARD: [u8; 8] = [0x44, 0x8B, 0x44, 0x24, 0x78, 0x48, 0x89, 0xC1];

const SKEL_B_CONT_AT: usize = 0x131_A938;
const SKEL_B_CONT: [u8; 13] = [
    0x48, 0x8D, 0x94, 0x24, 0xA0, 0x00, 0x00, 0x00, 0xE8, 0xFB, 0x3E, 0xD5, 0xFE,
];

const SKIP_TARGET_AT: usize = 0x131_AB2A;
const SKIP_TARGET: [u8; 15] = [
    0x48, 0x8B, 0xAC, 0x24, 0x88, 0x00, 0x00, 0x00, 0xFF, 0xC7, 0xE9, 0x30, 0xFC, 0xFF, 0xFF,
];

const ANCHORS: [(usize, &[u8]); 9] = [
    (ENTITY_GUARD_AT, &ENTITY_GUARD),
    (ENTITY_CONT_AT, &ENTITY_CONT),
    (SKEL_A_CALL_AT, &SKEL_A_CALL),
    (BONE_LOOKUP_AT, &BONE_LOOKUP),
    (BONE_CONT_AT, &BONE_CONT),
    (SKEL_B_CALL_AT, &SKEL_B_CALL),
    (SKEL_B_GUARD_AT, &SKEL_B_GUARD),
    (SKEL_B_CONT_AT, &SKEL_B_CONT),
    (SKIP_TARGET_AT, &SKIP_TARGET),
];

fn patch_rel8(code: &mut [u8], pos: usize, target: usize) {
    let rel = target as isize - (pos + 1) as isize;
    code[pos] = i8::try_from(rel).expect("rel8 in range") as u8;
}

fn entity_guard_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x74, 0x00]);
    let je_entity_a = code.len() - 1;
    code.extend_from_slice(&[
        0x48, 0x83, 0xBC, 0x24, 0x80, 0x00, 0x00, 0x00, 0x00, 0x74, 0x00,
    ]);
    let je_entity_b = code.len() - 1;
    code.extend_from_slice(&ENTITY_GUARD);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(ENTITY_CONT_AT)));
    let skip = code.len();
    code.extend_from_slice(&absolute_jump(base.wrapping_add(SKIP_TARGET_AT)));
    patch_rel8(&mut code, je_entity_a, skip);
    patch_rel8(&mut code, je_entity_b, skip);
    code
}

fn bone_lookup_guard_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(144);
    let mut skips = Vec::with_capacity(8);

    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x00]);
    skips.push(code.len() - 1);
    code.extend_from_slice(&[0x8B, 0x54, 0x24, 0x74]);
    code.extend_from_slice(&[
        0x44, 0x8B, 0x88, 0xD4, 0x01, 0x00, 0x00, 0x45, 0x85, 0xC9, 0x7E, 0x00,
    ]);
    skips.push(code.len() - 1);
    code.extend_from_slice(&[0x44, 0x39, 0xCA, 0x73, 0x00]);
    skips.push(code.len() - 1);
    code.extend_from_slice(&[0x44, 0x8B, 0x50, 0x14, 0x45, 0x85, 0xD2, 0x7E, 0x00]);
    skips.push(code.len() - 1);
    code.extend_from_slice(&[0x41, 0x83, 0xFA, MAX_SKELETON_CHUNKS, 0x77, 0x00]);
    skips.push(code.len() - 1);
    code.extend_from_slice(&[0x45, 0x31, 0xC9]);

    let chunk_loop = code.len();
    code.extend_from_slice(&[0x4E, 0x8B, 0x5C, 0xC8, 0x18, 0x4D, 0x85, 0xDB, 0x74, 0x00]);
    skips.push(code.len() - 1);
    code.extend_from_slice(&[0x41, 0x0F, 0xB7, 0x4B, 0x6C, 0x39, 0xCA, 0x72, 0x00]);
    let jb_found = code.len() - 1;
    code.extend_from_slice(&[0x29, 0xCA, 0x41, 0xFF, 0xC1, 0x45, 0x39, 0xD1, 0x72, 0x00]);
    let jb_loop = code.len() - 1;
    code.extend_from_slice(&[0xEB, 0x00]);
    skips.push(code.len() - 1);

    let found = code.len();
    code.extend_from_slice(&[0x49, 0x8B, 0x4B, 0x28, 0x48, 0x85, 0xC9, 0x74, 0x00]);
    skips.push(code.len() - 1);
    code.extend_from_slice(&[
        0x48, 0x63, 0xD2, 0x48, 0x8D, 0x14, 0x92, 0x48, 0xC1, 0xE2, 0x04, 0x8B, 0x4C, 0x11, 0x1C,
    ]);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(BONE_CONT_AT)));

    let skip = code.len();
    code.extend_from_slice(&absolute_jump(base.wrapping_add(SKIP_TARGET_AT)));

    patch_rel8(&mut code, jb_found, found);
    patch_rel8(&mut code, jb_loop, chunk_loop);
    for pos in skips {
        patch_rel8(&mut code, pos, skip);
    }
    code
}

fn target_skeleton_guard_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(48);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x00]);
    let je_null = code.len() - 1;
    code.extend_from_slice(&SKEL_B_GUARD);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(SKEL_B_CONT_AT)));
    let skip = code.len();
    code.extend_from_slice(&absolute_jump(base.wrapping_add(SKIP_TARGET_AT)));
    patch_rel8(&mut code, je_null, skip);
    code
}

/// Guards attachment break-transfer skeleton bone lookups against stale out-of-range bone indices
/// and null entities or skeletons.
///
/// # Safety
/// `base..base + size` is the mapped idle title image for `blake3_hex`.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) {
    if larp_core::switch::off(SWITCH) {
        tracing::info!("skeleton bone lookup: guards off ({SWITCH}=0)");
        return;
    }
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        return;
    }
    let fits = ANCHORS
        .iter()
        .all(|&(rva, bytes)| rva.checked_add(bytes.len()).is_some_and(|end| end <= size));
    if !fits {
        tracing::warn!(image_size = format_args!("{size:#x}"), "skeleton bone lookup: RVA outside image");
        return;
    }
    for &(rva, expected) in &ANCHORS {
        // SAFETY: verified within `0..size` above.
        if unsafe { std::slice::from_raw_parts(base.wrapping_add(rva) as *const u8, expected.len()) }
            != expected
        {
            tracing::warn!("skeleton bone lookup: retail bytes differ; left out");
            return;
        }
    }
    let sites: [(usize, &[u8], Vec<u8>); 3] = [
        (ENTITY_GUARD_AT, &ENTITY_GUARD, entity_guard_stub(base)),
        (BONE_LOOKUP_AT, &BONE_LOOKUP, bone_lookup_guard_stub(base)),
        (SKEL_B_GUARD_AT, &SKEL_B_GUARD, target_skeleton_guard_stub(base)),
    ];
    let mut placed = 0usize;
    for &(rva, displaced, ref stub) in &sites {
        // SAFETY: exact retail sequences verified above; idle image.
        if let Err(error) = unsafe { jump_stub(base.wrapping_add(rva), displaced, stub) } {
            tracing::warn!(%error, rva = format_args!("{rva:#x}"), "skeleton bone lookup: stub failed; rolling back");
            for &(prev_rva, prev_bytes, _) in sites[..placed].iter().rev() {
                let _ = unsafe { restore_bytes(base.wrapping_add(prev_rva), prev_bytes) };
            }
            return;
        }
        placed += 1;
    }
    tracing::info!("skeleton bone lookup: attachment bone-lookup guards placed ({SWITCH}=0: off)");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skeleton_stubs_assemble_cleanly() {
        let base = 0x1_4000_0000usize;
        assert!(!entity_guard_stub(base).is_empty());
        assert!(!bone_lookup_guard_stub(base).is_empty());
        assert!(!target_skeleton_guard_stub(base).is_empty());
    }
}
