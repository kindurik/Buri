// Adapted from PengVIn 0.3.3 (`crates/pengvin-game/src/secmo_colliders.rs`, GPL-3.0-or-later).

//! Pure inline x86-64 dirty-table rebuild and invalidation fixes for
//! `CAnimDirectorComponentSecMo` collider overlap (`+0x4F0_14E0`, retail build `1.0.2.1`).
//!
//! Prevents dangling Swiss-table pointers in `[obj + 0x80]` when secondary-motion cloth/chain
//! arrays reallocate without marking `byte [obj + 0x204] |= 0x40` or when `+0x4F0_14E0` reads
//! `[obj + 0x78/0x80]` without rebuilding dirty tables first. Zero Rust calls, atomic rollback.

use larp_loader::{absolute_jump, jump_stub, patch, restore_bytes};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

// 1. Collider overlap dirty check (+0x4F0_14E0)
const OVERLAP_ENTRY_AT: usize = 0x4F0_14E0;
const OVERLAP_ENTRY: [u8; 26] = [
    0x55, 0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x18, 0x48, 0x8D, 0x6C,
    0x24, 0x10, 0x83, 0xB9, 0xAC, 0x00, 0x00, 0x00, 0x00, 0x75, 0x0D,
];
const OVERLAP_LOAD_AT: usize = 0x4F0_1507;
const OVERLAP_LOAD: [u8; 16] = [
    0x8B, 0x59, 0x78, 0x4C, 0x8B, 0xB1, 0x80, 0x00, 0x00, 0x00, 0x4C, 0x89, 0xC6, 0x48, 0x89,
    0xD7,
];
const OVERLAP_CONT_AT: usize = 0x4F0_1517;
const OVERLAP_CONT: [u8; 14] = [
    0x48, 0x83, 0xEC, 0x20, 0x89, 0xD9, 0x4C, 0x89, 0xF2, 0xE8, 0xAB, 0x00, 0x00, 0x00,
];
const REBUILD_PROLOGUE_AT: usize = 0x509_0B80;
const REBUILD_PROLOGUE: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC,
    0x78,
];

// 2. Out-of-line pre-reserve / growth reallocations (+0x1FC_9800, +0x1D3_DAC0)
const REALLOC_COLLIDERS_WRITE_AT: usize = 0x1FC_9847;
const REALLOC_COLLIDERS_WRITE: [u8; 6] = [0x48, 0x89, 0x5F, 0x08, 0x89, 0x37];
const REALLOC_COLLIDERS_EPILOGUE_AT: usize = 0x1FC_984D;
const REALLOC_COLLIDERS_EPILOGUE: [u8; 17] = [
    0x48, 0x83, 0xC4, 0x58, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41,
    0x5F, 0xC3,
];

const REALLOC_CLOTHS_WRITE_AT: usize = 0x1D3_DB0B;
const REALLOC_CLOTHS_WRITE: [u8; 6] = [0x48, 0x89, 0x47, 0x08, 0x89, 0x37];
const REALLOC_CLOTHS_EPILOGUE_AT: usize = 0x1D3_DB11;
const REALLOC_CLOTHS_EPILOGUE: [u8; 17] = [
    0x48, 0x83, 0xC4, 0x48, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41,
    0x5F, 0xC3,
];

// 3. Inline pre-reserve reallocations in +0x2B9_9620
const PRESERVE_CHAINS_CTX_AT: usize = 0x2B9_9E8B;
const PRESERVE_CHAINS_CTX: [u8; 22] = [
    0x49, 0x89, 0x87, 0xB0, 0x00, 0x00, 0x00, 0x41, 0x89, 0xB7, 0xA8, 0x00, 0x00, 0x00, 0x48,
    0x8B, 0x47, 0x08, 0x4C, 0x8B, 0x78, 0x40,
];
const PRESERVE_SIM0_A_CTX_AT: usize = 0x2B9_9F24;
const PRESERVE_SIM0_B_CTX_AT: usize = 0x2B9_9FA7;
const PRESERVE_SIM0_C_CTX_AT: usize = 0x2B9_A027;
const PRESERVE_SIM0_CTX: [u8; 22] = [
    0x49, 0x89, 0x87, 0x90, 0x00, 0x00, 0x00, 0x41, 0x89, 0xB7, 0x88, 0x00, 0x00, 0x00, 0x48,
    0x8B, 0x47, 0x08, 0x4C, 0x8B, 0x78, 0x40,
];
const REDUNDANT_R15_RELOAD: [u8; 8] = [0x48, 0x8B, 0x47, 0x08, 0x4C, 0x8B, 0x78, 0x40];
const OR_R15_DIRTY: [u8; 8] = [0x41, 0x80, 0x8F, 0x04, 0x02, 0x00, 0x00, 0x40];
const PRESERVE_PATCH_RVAS: [usize; 4] = [0x2B9_9E99, 0x2B9_9F32, 0x2B9_9FB5, 0x2B9_A035];

// 4. `add_*` dirty-bit skips
const ADD_CHAINS_DIRTY_CTX_AT: usize = 0x060_46D8;
const ADD_CHAINS_DIRTY_CTX: [u8; 19] = [
    0x83, 0xB9, 0xCC, 0x00, 0x00, 0x00, 0x00, 0x48, 0x89, 0xCE, 0x74, 0x07, 0x80, 0x8E, 0x04,
    0x02, 0x00, 0x00, 0x40,
];
const ADD_SIM0_DIRTY_CTX_AT: usize = 0x086_95BC;
const ADD_CLOTHS_DIRTY_CTX_AT: usize = 0x42A_805A;
const ADD_AUX_DIRTY_CTX_AT: usize = 0x42A_8240;
const ADD_RSI_DIRTY_CTX: [u8; 16] = [
    0x83, 0xBE, 0xCC, 0x00, 0x00, 0x00, 0x00, 0x74, 0x07, 0x80, 0x8E, 0x04, 0x02, 0x00, 0x00,
    0x40,
];
const JE_SKIP_7: [u8; 2] = [0x74, 0x07];
const NOP_2: [u8; 2] = [0x90, 0x90];
const ADD_SKIP_RVAS: [usize; 4] = [0x060_46E2, 0x086_95C3, 0x42A_8061, 0x42A_8247];

const ANCHORS: [(usize, &[u8]); 16] = [
    (OVERLAP_ENTRY_AT, &OVERLAP_ENTRY),
    (OVERLAP_LOAD_AT, &OVERLAP_LOAD),
    (OVERLAP_CONT_AT, &OVERLAP_CONT),
    (REBUILD_PROLOGUE_AT, &REBUILD_PROLOGUE),
    (REALLOC_COLLIDERS_WRITE_AT, &REALLOC_COLLIDERS_WRITE),
    (REALLOC_COLLIDERS_EPILOGUE_AT, &REALLOC_COLLIDERS_EPILOGUE),
    (REALLOC_CLOTHS_WRITE_AT, &REALLOC_CLOTHS_WRITE),
    (REALLOC_CLOTHS_EPILOGUE_AT, &REALLOC_CLOTHS_EPILOGUE),
    (PRESERVE_CHAINS_CTX_AT, &PRESERVE_CHAINS_CTX),
    (PRESERVE_SIM0_A_CTX_AT, &PRESERVE_SIM0_CTX),
    (PRESERVE_SIM0_B_CTX_AT, &PRESERVE_SIM0_CTX),
    (PRESERVE_SIM0_C_CTX_AT, &PRESERVE_SIM0_CTX),
    (ADD_CHAINS_DIRTY_CTX_AT, &ADD_CHAINS_DIRTY_CTX),
    (ADD_SIM0_DIRTY_CTX_AT, &ADD_RSI_DIRTY_CTX),
    (ADD_CLOTHS_DIRTY_CTX_AT, &ADD_RSI_DIRTY_CTX),
    (ADD_AUX_DIRTY_CTX_AT, &ADD_RSI_DIRTY_CTX),
];

fn overlap_rebuild_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(144);
    code.extend_from_slice(&[
        0x4C, 0x89, 0xC6, // mov rsi, r8
        0x48, 0x89, 0xD7, // mov rdi, rdx
        0xF6, 0x81, 0x04, 0x02, 0x00, 0x00, 0x40, // test byte ptr [rcx + 0x204], 0x40
        0x75, 0x00, // jne rebuild
    ]);
    let jne_rebuild = code.len() - 1;
    let after_rebuild = code.len();
    code.extend_from_slice(&[
        0x8B, 0x59, 0x78, // mov ebx, dword ptr [rcx + 0x78]
        0x4C, 0x8B, 0xB1, 0x80, 0x00, 0x00, 0x00, // mov r14, qword ptr [rcx + 0x80]
    ]);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(OVERLAP_CONT_AT)));

    let rebuild = code.len();
    code[jne_rebuild] = (rebuild - (jne_rebuild + 1)) as u8;
    code.extend_from_slice(&[
        0x48, 0x89, 0xCB, // mov rbx, rcx
        0x48, 0x8B, 0x83, 0xE8, 0x00, 0x00, 0x00, // mov rax, qword ptr [rbx + 0xe8]
        0x48, 0x85, 0xC0, // test rax, rax
        0x74, 0x00, // je no_child
    ]);
    let je_no_child = code.len() - 1;
    code.extend_from_slice(&[0x48, 0x05, 0xC8, 0x00, 0x00, 0x00]); // add rax, 0xc8
    let no_child = code.len();
    code[je_no_child] = (no_child - (je_no_child + 1)) as u8;

    code.extend_from_slice(&[
        0x48, 0x8D, 0x4B, 0x68, // lea rcx, [rbx + 0x68]
        0x48, 0x8D, 0x93, 0x88, 0x00, 0x00, 0x00, // lea rdx, [rbx + 0x88]
        0x4C, 0x8D, 0x83, 0x98, 0x00, 0x00, 0x00, // lea r8, [rbx + 0x98]
        0x4C, 0x8D, 0x8B, 0xA8, 0x00, 0x00, 0x00, // lea r9, [rbx + 0xa8]
        0x4C, 0x8D, 0x93, 0xC8, 0x00, 0x00, 0x00, // lea r10, [rbx + 0xc8]
        0x48, 0x83, 0xEC, 0x30, // sub rsp, 0x30
        0x4C, 0x89, 0x54, 0x24, 0x20, // mov qword ptr [rsp + 0x20], r10
        0x48, 0x89, 0x44, 0x24, 0x28, // mov qword ptr [rsp + 0x28], rax
        0x48, 0xB8, // movabs rax, rebuild_swiss_tables
    ]);
    code.extend_from_slice(&(base.wrapping_add(REBUILD_PROLOGUE_AT) as u64).to_le_bytes());
    code.extend_from_slice(&[
        0xFF, 0xD0, // call rax
        0x48, 0x83, 0xC4, 0x30, // add rsp, 0x30
        0x80, 0xA3, 0x04, 0x02, 0x00, 0x00, 0xBF, // and byte ptr [rbx + 0x204], 0xbf
        0x48, 0x89, 0xD9, // mov rcx, rbx
        0xEB, 0x00, // jmp after_rebuild
    ]);
    let jmp_back = code.len() - 1;
    let rel = (after_rebuild as isize) - ((jmp_back + 1) as isize);
    debug_assert!((-128..=127).contains(&rel));
    code[jmp_back] = rel as i8 as u8;
    code
}

fn realloc_colliders_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(48);
    code.extend_from_slice(&REALLOC_COLLIDERS_WRITE);
    code.extend_from_slice(&[
        0x80, 0x8F, 0x3C, 0x01, 0x00, 0x00, 0x40, // or byte ptr [rdi + 0x13c], 0x40
        0x48, 0x8B, 0x47, 0x28, // mov rax, qword ptr [rdi + 0x28]
        0x48, 0x85, 0xC0, // test rax, rax
        0x74, 0x00, // je done
    ]);
    let je_done = code.len() - 1;
    code.extend_from_slice(&[0x80, 0x88, 0x04, 0x02, 0x00, 0x00, 0x40]); // or byte ptr [rax + 0x204], 0x40
    let done = code.len();
    code[je_done] = (done - (je_done + 1)) as u8;
    code.extend_from_slice(&absolute_jump(base.wrapping_add(REALLOC_COLLIDERS_EPILOGUE_AT)));
    code
}

fn realloc_cloths_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(32);
    code.extend_from_slice(&REALLOC_CLOTHS_WRITE);
    code.extend_from_slice(&[0x80, 0x8F, 0x6C, 0x01, 0x00, 0x00, 0x40]); // or byte ptr [rdi + 0x16c], 0x40
    code.extend_from_slice(&absolute_jump(base.wrapping_add(REALLOC_CLOTHS_EPILOGUE_AT)));
    code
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
        tracing::warn!(image_size = format_args!("{size:#x}"), "secmo colliders: RVA outside image");
        return;
    }
    for &(rva, expected) in &ANCHORS {
        // SAFETY: verified within `base..base + size`.
        let found = unsafe { std::slice::from_raw_parts(base.wrapping_add(rva) as *const u8, expected.len()) };
        if found != expected {
            tracing::warn!(rva = format_args!("{rva:#x}"), "secmo colliders: anchor mismatch, left unplaced");
            return;
        }
    }

    let mut placed: Vec<(usize, &'static [u8])> = Vec::with_capacity(11);
    let rollback = |placed: Vec<(usize, &'static [u8])>| {
        for (addr, old) in placed.into_iter().rev() {
            // SAFETY: reverting idle sites just patched.
            let _ = unsafe { restore_bytes(addr, old) };
        }
    };

    let stubs: [(&'static str, usize, &'static [u8], Vec<u8>); 3] = [
        ("overlap rebuild", OVERLAP_LOAD_AT, &OVERLAP_LOAD, overlap_rebuild_stub(base)),
        (
            "colliders realloc dirty",
            REALLOC_COLLIDERS_WRITE_AT,
            &REALLOC_COLLIDERS_WRITE,
            realloc_colliders_stub(base),
        ),
        (
            "cloths realloc dirty",
            REALLOC_CLOTHS_WRITE_AT,
            &REALLOC_CLOTHS_WRITE,
            realloc_cloths_stub(base),
        ),
    ];

    for (name, rva, old, stub) in stubs {
        let addr = base.wrapping_add(rva);
        // SAFETY: exact retail sequences verified above.
        if let Err(error) = unsafe { jump_stub(addr, old, &stub) } {
            tracing::warn!(site = name, rva = format_args!("{rva:#x}"), %error, "secmo colliders: stub failed, restoring");
            rollback(placed);
            return;
        }
        placed.push((addr, old));
    }

    for rva in PRESERVE_PATCH_RVAS {
        let addr = base.wrapping_add(rva);
        // SAFETY: exact 8-byte redundant reload verified in ANCHORS.
        if let Err(error) = unsafe { patch(addr, &REDUNDANT_R15_RELOAD, &OR_R15_DIRTY) } {
            tracing::warn!(rva = format_args!("{rva:#x}"), %error, "secmo colliders: pre-reserve patch failed, restoring");
            rollback(placed);
            return;
        }
        placed.push((addr, &REDUNDANT_R15_RELOAD));
    }

    for rva in ADD_SKIP_RVAS {
        let addr = base.wrapping_add(rva);
        // SAFETY: exact 2-byte `je +7` skip verified in ANCHORS.
        if let Err(error) = unsafe { patch(addr, &JE_SKIP_7, &NOP_2) } {
            tracing::warn!(rva = format_args!("{rva:#x}"), %error, "secmo colliders: add skip patch failed, restoring");
            rollback(placed);
            return;
        }
        placed.push((addr, &JE_SKIP_7));
    }

    tracing::info!("secmo colliders: Swiss-table dirty rebuild and invalidation guards placed");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stubs_encode_expected_targets_and_short_branches() {
        let base = 0x1_4000_0000usize;
        let overlap = overlap_rebuild_stub(base);
        // `jne rebuild` at offset 13..15 lands on `mov rbx, rcx` (`48 89 CB`).
        let rebuild = 15 + overlap[14] as usize;
        assert_eq!(&overlap[rebuild..rebuild + 3], &[0x48, 0x89, 0xCB]);
        // Backwards `jmp after_rebuild` at end of stub lands at offset 15 (`mov ebx, [rcx+0x78]`).
        let back = (overlap.len() as isize + *overlap.last().unwrap() as i8 as isize) as usize;
        assert_eq!(back, 15);
        assert_eq!(&overlap[15..18], &[0x8B, 0x59, 0x78]);

        let coll = realloc_colliders_stub(base);
        let done = coll.len() - 14;
        assert_eq!(&coll[done..], &absolute_jump(base + REALLOC_COLLIDERS_EPILOGUE_AT));
        assert_eq!(22 + coll[21] as usize, done);

        let cloth = realloc_cloths_stub(base);
        assert_eq!(&cloth[cloth.len() - 14..], &absolute_jump(base + REALLOC_CLOTHS_EPILOGUE_AT));
    }
}
