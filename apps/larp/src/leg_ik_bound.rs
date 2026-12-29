// Adapted from PengVIn 0.3.3 (`crates/pengvin-game/src/leg_ik_bound.rs`, GPL-3.0-or-later).

//! Pure inline x86-64 null-bound guards for the Leg/Foot IK solvers (retail build `1.0.2.1`).
//!
//! Guards all six `CLegIkSolver` sites (`+0x202_1010`, `+0x340_A190`, `+0x00D_5BE0`,
//! `+0x00D_1530`, `+0x00C_A9A0`, `+0x202_6F30`) against null `[comp_32 + 0x928]` physics
//! bound pointers cleared during ped teardown, with atomic rollback and zero Rust calls.

use larp_loader::{absolute_jump, jump_stub, restore_bytes};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

// 1. Async pelvis IK (+0x202_1010)
const ASYNC_PELVIS_CHECK_AT: usize = 0x202_15C5;
const ASYNC_PELVIS_CHECK: [u8; 11] = [
    0x48, 0x83, 0x7E, 0x08, 0x00, 0x0F, 0x84, 0x0D, 0x01, 0x00, 0x00,
];
const ASYNC_PELVIS_CONT: usize = ASYNC_PELVIS_CHECK_AT + ASYNC_PELVIS_CHECK.len();
const ASYNC_PELVIS_FALLBACK: usize = 0x202_16DD;

const ASYNC_PELVIS_DEREF_AT: usize = 0x202_1659;
const ASYNC_PELVIS_DEREF: [u8; 17] = [
    0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC4, 0xE2, 0x49, 0xAB, 0xC8, 0xC5, 0xF2, 0x58,
    0x40, 0x28,
];
const ASYNC_PELVIS_DEREF_CONT: usize = ASYNC_PELVIS_DEREF_AT + ASYNC_PELVIS_DEREF.len();

// 2. Async foot IK (+0x340_A190)
const ASYNC_FOOT_CHECK_AT: usize = 0x340_A363;
const ASYNC_FOOT_CHECK: [u8; 7] = [0x48, 0x83, 0x7F, 0x08, 0x00, 0x74, 0x1C];
const ASYNC_FOOT_CONT: usize = ASYNC_FOOT_CHECK_AT + ASYNC_FOOT_CHECK.len();
const ASYNC_FOOT_FALLBACK: usize = 0x340_A386;

const ASYNC_FOOT_DEREF_AT: usize = 0x340_A482;
const ASYNC_FOOT_DEREF: [u8; 12] = [
    0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC5, 0x7A, 0x10, 0x58, 0x28,
];
const ASYNC_FOOT_DEREF_CONT: usize = ASYNC_FOOT_DEREF_AT + ASYNC_FOOT_DEREF.len();

// 3. Sync pelvis IK (+0x00D_5BE0)
const SYNC_PELVIS_CHECK_AT: usize = 0x00D_6243;
const SYNC_PELVIS_CHECK: [u8; 7] = [0x48, 0x83, 0x7E, 0x08, 0x00, 0x74, 0x18];
const SYNC_PELVIS_CONT: usize = SYNC_PELVIS_CHECK_AT + SYNC_PELVIS_CHECK.len();
const SYNC_PELVIS_FALLBACK: usize = 0x00D_6262;

const SYNC_PELVIS_DEREF_AT: usize = 0x00D_644C;
const SYNC_PELVIS_DEREF: [u8; 17] = [
    0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC4, 0xE2, 0x41, 0xAB, 0xC8, 0xC5, 0xF2, 0x58,
    0x40, 0x28,
];
const SYNC_PELVIS_DEREF_CONT: usize = SYNC_PELVIS_DEREF_AT + SYNC_PELVIS_DEREF.len();

// 4. Sync foot IK (+0x00D_1530)
const SYNC_FOOT_CHECK_AT: usize = 0x00D_16FF;
const SYNC_FOOT_CHECK: [u8; 7] = [0x48, 0x83, 0x7F, 0x08, 0x00, 0x74, 0x19];
const SYNC_FOOT_CONT: usize = SYNC_FOOT_CHECK_AT + SYNC_FOOT_CHECK.len();
const SYNC_FOOT_FALLBACK: usize = 0x00D_171F;

const SYNC_FOOT_DEREF_AT: usize = 0x00D_181C;
const SYNC_FOOT_DEREF: [u8; 12] = [
    0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC5, 0x7A, 0x10, 0x50, 0x28,
];
const SYNC_FOOT_DEREF_CONT: usize = SYNC_FOOT_DEREF_AT + SYNC_FOOT_DEREF.len();

// 5. Leg IK root-height helper (+0x00C_A9A0)
const ROOT_HELPER_CHECK_AT: usize = 0x00C_AA2A;
const ROOT_HELPER_CHECK: [u8; 10] = [0x4D, 0x85, 0xF6, 0x0F, 0x94, 0xC1, 0x08, 0xC1, 0x75, 0x5F];
const ROOT_HELPER_CONT: usize = ROOT_HELPER_CHECK_AT + ROOT_HELPER_CHECK.len();
const ROOT_HELPER_FALLBACK: usize = 0x00C_AA93;

const ROOT_HELPER_DEREF_AT: usize = 0x00C_AA76;
const ROOT_HELPER_DEREF: [u8; 27] = [
    0x49, 0x8B, 0x86, 0x28, 0x09, 0x00, 0x00, 0xC5, 0xF8, 0x59, 0xC6, 0xC4, 0xE2, 0x79, 0x18,
    0x48, 0x28, 0xC5, 0xF8, 0x5C, 0xC9, 0xC4, 0xE3, 0x79, 0x0C, 0xF9, 0x04,
];
const ROOT_HELPER_DEREF_CONT: usize = ROOT_HELPER_DEREF_AT + ROOT_HELPER_DEREF.len();

// 6. Leg IK contact Z-offset helper (+0x202_6F30)
const CONTACT_Z_DEREF_AT: usize = 0x202_6FD2;
const CONTACT_Z_DEREF: [u8; 17] = [
    0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC5, 0xC1, 0xC6, 0xC7, 0x01, 0xC5, 0xFA, 0x58,
    0x40, 0x28,
];
const CONTACT_Z_INSERT_AT: usize = 0x202_6FE3;
const CONTACT_Z_INSERT: [u8; 6] = [0xC4, 0xE3, 0x41, 0x21, 0xF8, 0x20];
const CONTACT_Z_SKIP: usize = 0x202_6FE9;

const ANCHORS: [(usize, &[u8]); 12] = [
    (ASYNC_PELVIS_CHECK_AT, &ASYNC_PELVIS_CHECK),
    (ASYNC_PELVIS_DEREF_AT, &ASYNC_PELVIS_DEREF),
    (ASYNC_FOOT_CHECK_AT, &ASYNC_FOOT_CHECK),
    (ASYNC_FOOT_DEREF_AT, &ASYNC_FOOT_DEREF),
    (SYNC_PELVIS_CHECK_AT, &SYNC_PELVIS_CHECK),
    (SYNC_PELVIS_DEREF_AT, &SYNC_PELVIS_DEREF),
    (SYNC_FOOT_CHECK_AT, &SYNC_FOOT_CHECK),
    (SYNC_FOOT_DEREF_AT, &SYNC_FOOT_DEREF),
    (ROOT_HELPER_CHECK_AT, &ROOT_HELPER_CHECK),
    (ROOT_HELPER_DEREF_AT, &ROOT_HELPER_DEREF),
    (CONTACT_Z_DEREF_AT, &CONTACT_Z_DEREF),
    (CONTACT_Z_INSERT_AT, &CONTACT_Z_INSERT),
];

fn state_bound_check_stub(base: usize, load_modrm: u8, cont: usize, fallback: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[0x48, 0x8B, load_modrm, 0x08, 0x48, 0x85, 0xC0, 0x74, 0x00]);
    let je_null_comp = code.len() - 1;
    code.extend_from_slice(&[0x48, 0x83, 0xB8, 0x28, 0x09, 0x00, 0x00, 0x00, 0x74, 0x00]);
    let je_null_bound = code.len() - 1;
    code.extend_from_slice(&absolute_jump(base.wrapping_add(cont)));
    let fb = code.len();
    code.extend_from_slice(&absolute_jump(base.wrapping_add(fallback)));
    code[je_null_comp] = (fb - (je_null_comp + 1)) as u8;
    code[je_null_bound] = (fb - (je_null_bound + 1)) as u8;
    code
}

fn pelvis_deref_stub(base: usize, vfmsub_bytes: &[u8; 5], cont: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00]);
    code.extend_from_slice(vfmsub_bytes);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x00]);
    let je_null = code.len() - 1;
    code.extend_from_slice(&[0xC5, 0xF2, 0x58, 0x40, 0x28]);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(cont)));
    let null_bound = code.len();
    code.extend_from_slice(&[0xC5, 0xF8, 0x28, 0xC1]);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(cont)));
    code[je_null] = (null_bound - (je_null + 1)) as u8;
    code
}

fn foot_deref_stub(
    base: usize,
    vmovss_bytes: &[u8; 5],
    vxorps_bytes: &[u8; 5],
    cont: usize,
) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0x48, 0x85, 0xC0, 0x74, 0x00]);
    let je_null = code.len() - 1;
    code.extend_from_slice(vmovss_bytes);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(cont)));
    let null_bound = code.len();
    code.extend_from_slice(vxorps_bytes);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(cont)));
    code[je_null] = (null_bound - (je_null + 1)) as u8;
    code
}

fn root_helper_check_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[0x84, 0xC0, 0x75, 0x00]);
    let jne_al = code.len() - 1;
    code.extend_from_slice(&[0x4D, 0x85, 0xF6, 0x74, 0x00]);
    let je_r14 = code.len() - 1;
    code.extend_from_slice(&[0x49, 0x83, 0xBE, 0x28, 0x09, 0x00, 0x00, 0x00, 0x74, 0x00]);
    let je_bound = code.len() - 1;
    code.extend_from_slice(&absolute_jump(base.wrapping_add(ROOT_HELPER_CONT)));
    let fb = code.len();
    code.extend_from_slice(&absolute_jump(base.wrapping_add(ROOT_HELPER_FALLBACK)));
    code[jne_al] = (fb - (jne_al + 1)) as u8;
    code[je_r14] = (fb - (je_r14 + 1)) as u8;
    code[je_bound] = (fb - (je_bound + 1)) as u8;
    code
}

fn root_helper_deref_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[
        0x49, 0x8B, 0x86, 0x28, 0x09, 0x00, 0x00, 0xC5, 0xF8, 0x59, 0xC6, 0x48, 0x85, 0xC0, 0x74,
        0x00,
    ]);
    let je_null = code.len() - 1;
    code.extend_from_slice(&[
        0xC4, 0xE2, 0x79, 0x18, 0x48, 0x28, 0xC5, 0xF8, 0x5C, 0xC9, 0xC4, 0xE3, 0x79, 0x0C, 0xF9,
        0x04,
    ]);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(ROOT_HELPER_DEREF_CONT)));
    let null_bound = code.len();
    code.extend_from_slice(&[0xC5, 0xF8, 0x28, 0xF8]);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(ROOT_HELPER_DEREF_CONT)));
    code[je_null] = (null_bound - (je_null + 1)) as u8;
    code
}

fn contact_z_deref_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x00]);
    let je_comp = code.len() - 1;
    code.extend_from_slice(&[0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0x48, 0x85, 0xC0, 0x74, 0x00]);
    let je_bound = code.len() - 1;
    code.extend_from_slice(&[0xC5, 0xC1, 0xC6, 0xC7, 0x01, 0xC5, 0xFA, 0x58, 0x40, 0x28]);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(CONTACT_Z_INSERT_AT)));
    let skip = code.len();
    code.extend_from_slice(&absolute_jump(base.wrapping_add(CONTACT_Z_SKIP)));
    code[je_comp] = (skip - (je_comp + 1)) as u8;
    code[je_bound] = (skip - (je_bound + 1)) as u8;
    code
}

struct Patch {
    name: &'static str,
    rva: usize,
    old: &'static [u8],
    stub: Vec<u8>,
}

fn build_patches(base: usize) -> [Patch; 11] {
    [
        Patch {
            name: "async pelvis check",
            rva: ASYNC_PELVIS_CHECK_AT,
            old: &ASYNC_PELVIS_CHECK,
            stub: state_bound_check_stub(base, 0x46, ASYNC_PELVIS_CONT, ASYNC_PELVIS_FALLBACK),
        },
        Patch {
            name: "async pelvis deref",
            rva: ASYNC_PELVIS_DEREF_AT,
            old: &ASYNC_PELVIS_DEREF,
            stub: pelvis_deref_stub(base, &[0xC4, 0xE2, 0x49, 0xAB, 0xC8], ASYNC_PELVIS_DEREF_CONT),
        },
        Patch {
            name: "async foot check",
            rva: ASYNC_FOOT_CHECK_AT,
            old: &ASYNC_FOOT_CHECK,
            stub: state_bound_check_stub(base, 0x47, ASYNC_FOOT_CONT, ASYNC_FOOT_FALLBACK),
        },
        Patch {
            name: "async foot deref",
            rva: ASYNC_FOOT_DEREF_AT,
            old: &ASYNC_FOOT_DEREF,
            stub: foot_deref_stub(
                base,
                &[0xC5, 0x7A, 0x10, 0x58, 0x28],
                &[0xC4, 0x41, 0x20, 0x57, 0xDB],
                ASYNC_FOOT_DEREF_CONT,
            ),
        },
        Patch {
            name: "sync pelvis check",
            rva: SYNC_PELVIS_CHECK_AT,
            old: &SYNC_PELVIS_CHECK,
            stub: state_bound_check_stub(base, 0x46, SYNC_PELVIS_CONT, SYNC_PELVIS_FALLBACK),
        },
        Patch {
            name: "sync pelvis deref",
            rva: SYNC_PELVIS_DEREF_AT,
            old: &SYNC_PELVIS_DEREF,
            stub: pelvis_deref_stub(base, &[0xC4, 0xE2, 0x41, 0xAB, 0xC8], SYNC_PELVIS_DEREF_CONT),
        },
        Patch {
            name: "sync foot check",
            rva: SYNC_FOOT_CHECK_AT,
            old: &SYNC_FOOT_CHECK,
            stub: state_bound_check_stub(base, 0x47, SYNC_FOOT_CONT, SYNC_FOOT_FALLBACK),
        },
        Patch {
            name: "sync foot deref",
            rva: SYNC_FOOT_DEREF_AT,
            old: &SYNC_FOOT_DEREF,
            stub: foot_deref_stub(
                base,
                &[0xC5, 0x7A, 0x10, 0x50, 0x28],
                &[0xC4, 0x41, 0x28, 0x57, 0xD2],
                SYNC_FOOT_DEREF_CONT,
            ),
        },
        Patch {
            name: "root helper check",
            rva: ROOT_HELPER_CHECK_AT,
            old: &ROOT_HELPER_CHECK,
            stub: root_helper_check_stub(base),
        },
        Patch {
            name: "root helper deref",
            rva: ROOT_HELPER_DEREF_AT,
            old: &ROOT_HELPER_DEREF,
            stub: root_helper_deref_stub(base),
        },
        Patch {
            name: "contact Z deref",
            rva: CONTACT_Z_DEREF_AT,
            old: &CONTACT_Z_DEREF,
            stub: contact_z_deref_stub(base),
        },
    ]
}

/// # Safety
/// `base..base + size` must map the retail title image identified by `hash`, stay mapped
/// for the lifetime of the process, and no title thread may be executing yet.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    if hash != BUILD {
        return;
    }
    let fits = ANCHORS
        .iter()
        .all(|&(rva, bytes)| rva.checked_add(bytes.len()).is_some_and(|end| end <= size));
    if !fits {
        tracing::warn!(image_size = format_args!("{size:#x}"), "leg IK bound guard: RVA outside image");
        return;
    }
    for &(rva, expected) in &ANCHORS {
        // SAFETY: verified within `base..base + size`.
        let found = unsafe { std::slice::from_raw_parts(base.wrapping_add(rva) as *const u8, expected.len()) };
        if found != expected {
            tracing::warn!(rva = format_args!("{rva:#x}"), "leg IK bound guard: anchor mismatch, left unplaced");
            return;
        }
    }
    let patches = build_patches(base);
    let mut placed: Vec<(usize, &'static [u8])> = Vec::with_capacity(patches.len());
    for patch in &patches {
        let addr = base.wrapping_add(patch.rva);
        // SAFETY: exact retail bytes verified above; no branch enters mid-sequence.
        if let Err(error) = unsafe { jump_stub(addr, patch.old, &patch.stub) } {
            tracing::warn!(
                site = patch.name,
                rva = format_args!("{:#x}", patch.rva),
                %error,
                "leg IK bound guard: stub failed, restoring prior sites"
            );
            for (prev_addr, prev_old) in placed.into_iter().rev() {
                // SAFETY: reverting idle sites just patched.
                let _ = unsafe { restore_bytes(prev_addr, prev_old) };
            }
            return;
        }
        placed.push((addr, patch.old));
    }
    tracing::info!("leg IK bound guard: 11 stubs placed across 6 sites");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_eleven_stubs_are_compact_and_end_with_expected_jumps() {
        let base = 0x1_4000_0000usize;
        let patches = build_patches(base);
        assert_eq!(patches.len(), 11);
        for p in &patches {
            assert!(p.old.len() >= 5, "{} old too short", p.name);
            assert!(p.stub.len() <= 96, "{} stub unexpectedly large: {}", p.name, p.stub.len());
            // Every stub ends with a 14-byte `jmp [rip+0]` (`FF 25 00 00 00 00`).
            let tail = p.stub.len() - 14;
            assert_eq!(&p.stub[tail..tail + 6], &[0xFF, 0x25, 0, 0, 0, 0], "{} missing tail jmp", p.name);
        }
        // Spot-check fallback target on async pelvis check.
        let ap = &patches[0].stub;
        let fb = ap.len() - 14;
        assert_eq!(&ap[fb..], &absolute_jump(base + ASYNC_PELVIS_FALLBACK));
        assert_eq!(9 + ap[8] as usize, fb);
        assert_eq!(19 + ap[18] as usize, fb);
    }
}
