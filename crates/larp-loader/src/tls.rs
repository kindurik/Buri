//! Static TLS of an executable mapped as a DLL.
//!
//! An exe always gets TLS index 0, so title code reaches its thread-local
//! block as `mov r64, gs:[0x58]` (the thread's TLS array) followed by
//! `[r64]`, without reading `_tls_index`. Mapped as a DLL, the image gets
//! another index. Every such load is turned into a call to a thunk that
//! yields `&array[index]` instead, and the image's `_tls_index` (which CRT
//! code does read, and adds to the array pointer) is set to 0.

use std::ffi::c_void;

use anyhow::{Result, bail};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};
use larp_pe::ImageInfo;
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
    VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const TLS64_ADDRESS_OF_INDEX: usize = 16;
/// `mov r64, gs:[0x58]` is `65 REX 8B ModRM 25 58 00 00 00`.
const LOAD_LEN: usize = 9;
const THUNK_SIZE: usize = 32;

/// Whether selective TLS un-thunking is enabled (default ON; `LARP_TLS_SELECTIVE=0`
/// falls back to the legacy patch-all-and-zero-`_tls_index` mode).
fn selective_enabled() -> bool {
    !matches!(
        std::env::var("LARP_TLS_SELECTIVE").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct IndexedDeref {
    offset: usize,
    len: usize,
    dst: u8,
    base: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TlsSiteKind {
    /// Dereferenced ONLY as `[tls_arr + idx*8]` (`_tls_index`-indexed): needs NO thunk
    /// when `_tls_index` is left at the OS-assigned non-zero index.
    Indexed(Vec<usize>),
    /// Dereferenced ONLY as `[tls_arr]` (hardcoded index 0): must call `thunks[reg]`
    /// to receive `&array[index]`.
    ZeroFolded,
    /// MSVC CSE reused one `mov reg, gs:[0x58]` for BOTH `[reg]` and `[reg + idx*8]`.
    /// Patched via `call thunks[reg]` plus in-place `[base + idx*8]` -> `[base]`.
    DualUse(Vec<IndexedDeref>),
    /// Could not be proven safely: forces fail-closed fallback to patching all sites
    /// and zeroing `_tls_index`.
    Ambiguous,
}

/// Encodes `mov dst64, [base64]` padded to `orig_len` bytes (`orig_len >= 4`)
/// with single-byte `0x90` NOPs.
fn encode_mov_deref_zero(dst: u8, base: u8, orig_len: usize) -> Option<Vec<u8>> {
    if orig_len < 4 || dst >= 16 || base >= 16 || base == 4 {
        return Option::None;
    }
    let rex = 0x48 | ((dst >> 3) << 2) | (base >> 3);
    let dst_lo = dst & 7;
    let base_lo = base & 7;
    let mut out = Vec::with_capacity(orig_len);
    match base_lo {
        4 => {
            // `r12`: requires SIB `0x24` (`[r12]`, 4 bytes).
            out.extend_from_slice(&[rex, 0x8B, (dst_lo << 3) | 4, 0x24]);
        }
        5 => {
            // `rbp`/`r13`: requires `mod=01 disp8=0` (`[base+0]`, 4 bytes).
            out.extend_from_slice(&[rex, 0x8B, 0x40 | (dst_lo << 3) | 5, 0x00]);
        }
        _ => {
            // 3-byte `mov dst, [base]` + 1-byte `nop`.
            out.extend_from_slice(&[rex, 0x8B, (dst_lo << 3) | base_lo, 0x90]);
        }
    }
    while out.len() < orig_len {
        out.push(0x90);
    }
    Some(out)
}

#[inline]
fn reg_gpr_id(reg: Register) -> Option<u8> {
    use Register::*;
    Some(match reg {
        AL | AH | AX | EAX | RAX => 0,
        CL | CH | CX | ECX | RCX => 1,
        DL | DH | DX | EDX | RDX => 2,
        BL | BH | BX | EBX | RBX => 3,
        SPL | SP | ESP | RSP => 4,
        BPL | BP | EBP | RBP => 5,
        SIL | SI | ESI | RSI => 6,
        DIL | DI | EDI | RDI => 7,
        R8L | R8W | R8D | R8 => 8,
        R9L | R9W | R9D | R9 => 9,
        R10L | R10W | R10D | R10 => 10,
        R11L | R11W | R11D | R11 => 11,
        R12L | R12W | R12D | R12 => 12,
        R13L | R13W | R13D | R13 => 13,
        R14L | R14W | R14D | R14 => 14,
        R15L | R15W | R15D | R15 => 15,
        _ => return Option::None,
    })
}

#[inline]
fn is_gpr64(reg: Register) -> bool {
    matches!(
        reg,
        Register::RAX
            | Register::RCX
            | Register::RDX
            | Register::RBX
            | Register::RSP
            | Register::RBP
            | Register::RSI
            | Register::RDI
            | Register::R8
            | Register::R9
            | Register::R10
            | Register::R11
            | Register::R12
            | Register::R13
            | Register::R14
            | Register::R15
    )
}

/// Parses sorted `(begin_rva, end_rva)` function ranges from the PE64 `.pdata`
/// exception directory inside a mapped virtual-address image.
fn parse_pdata_bounds(image: &[u8]) -> Vec<(u32, u32)> {
    if image.len() < 0x40 || image[0..2] != *b"MZ" {
        return Vec::new();
    }
    let pe = u32::from_le_bytes(image[0x3C..0x40].try_into().unwrap()) as usize;
    if pe + 24 + 112 + 4 * 8 > image.len() || image[pe..pe + 4] != *b"PE\0\0" {
        return Vec::new();
    }
    let opt = pe + 24;
    let magic = u16::from_le_bytes(image[opt..opt + 2].try_into().unwrap());
    if magic != 0x20B {
        return Vec::new();
    }
    // PE32+ IMAGE_DIRECTORY_ENTRY_EXCEPTION is directory index 3 at opt+112+24.
    let dir_off = opt + 112 + 3 * 8;
    let exc_rva = u32::from_le_bytes(image[dir_off..dir_off + 4].try_into().unwrap()) as usize;
    let exc_size = u32::from_le_bytes(image[dir_off + 4..dir_off + 8].try_into().unwrap()) as usize;
    if exc_rva == 0 || exc_size < 12 || exc_rva.saturating_add(exc_size) > image.len() {
        return Vec::new();
    }
    let count = exc_size / 12;
    let mut bounds = Vec::with_capacity(count);
    for i in 0..count {
        let off = exc_rva + i * 12;
        let begin = u32::from_le_bytes(image[off..off + 4].try_into().unwrap());
        let end = u32::from_le_bytes(image[off + 4..off + 8].try_into().unwrap());
        if begin < end && (end as usize) <= image.len() {
            bounds.push((begin, end));
        }
    }
    bounds.sort_unstable_by_key(|&(b, _)| b);
    bounds
}

/// Returns the `.pdata` `[begin_rva, end_rva)` containing `rva`, if any.
fn find_fn_bounds(pdata: &[(u32, u32)], rva: usize) -> Option<(usize, usize)> {
    let rva_u32 = u32::try_from(rva).ok()?;
    let idx = pdata.partition_point(|&(b, _)| b <= rva_u32);
    if idx == 0 {
        return Option::None;
    }
    let (begin, end) = pdata[idx - 1];
    if rva_u32 >= begin && rva_u32 < end {
        Some((begin as usize, end as usize))
    } else {
        Option::None
    }
}

/// Returns true if `target_rva` is the standard MSVC x64 `__chkstk` helper, which
/// saves and restores `r10`/`r11` and preserves all GPRs (except flags) across the call.
fn is_msvc_chkstk(image: &[u8], target_rva: usize) -> bool {
    const CHKSTK_PREFIX: &[u8] = &[
        0x48, 0x83, 0xEC, 0x10,             // sub rsp, 10h
        0x4C, 0x89, 0x14, 0x24,             // mov [rsp], r10
        0x4C, 0x89, 0x5C, 0x24, 0x08,       // mov [rsp+8], r11
        0x4D, 0x33, 0xDB,                   // xor r11, r11
        0x4C, 0x8D, 0x54, 0x24, 0x18,       // lea r10, [rsp+18h]
        0x4C, 0x2B, 0xD0,                   // sub r10, rax
        0x4D, 0x0F, 0x42, 0xD3,             // cmovb r10, r11
        0x65, 0x4C, 0x8B, 0x1C, 0x25, 0x10, 0x00, 0x00, 0x00, // mov r11, gs:[10h]
    ];
    image
        .get(target_rva..target_rva + CHKSTK_PREFIX.len())
        .is_some_and(|s| s == CHKSTK_PREFIX)
}

/// Win64 ABI volatile GPR mask (`RAX, RCX, RDX, R8, R9, R10, R11`).
const WIN64_VOLATILE_MASK: u16 =
    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11);

/// Classifies a single `mov r64, gs:[0x58]` site at `code[site_offset..site_offset + LOAD_LEN]`
/// by complete-liveness forward dataflow over the decoded x86-64 CFG (no early truncation
/// while any tracked register or stack spill remains live).
fn classify_tls_site(
    image: &[u8],
    code: &[u8],
    section_rva: usize,
    site_offset: usize,
    tls_reg: u8,
    fn_bounds: Option<(usize, usize)>,
) -> TlsSiteKind {
    const MAX_PATHS: usize = 1024;
    const MAX_STEPS_PER_PATH: usize = 4096;

    let base_ip = section_rva as u64;
    let mut indexed_derefs: Vec<IndexedDeref> = Vec::new();
    let mut seen_zero = false;
    let mut worklist: Vec<(usize, u16, Option<u64>)> = Vec::with_capacity(16);
    let mut visited: std::collections::HashSet<(usize, u16, Option<u64>)> =
        std::collections::HashSet::with_capacity(16);
    let start = site_offset + LOAD_LEN;
    let init_mask = 1u16 << tls_reg;
    worklist.push((start, init_mask, Option::None));
    visited.insert((start, init_mask, Option::None));

    while let Some((mut off, mut mask, mut spill_rsp)) = worklist.pop() {
        let mut steps = 0usize;
        // Track MSVC relative switch jump-table setup:
        //   lea tbl_reg, [rip + disp]
        //   movsxd jmp_reg, dword ptr [tbl_reg + idx*4]
        //   add jmp_reg, tbl_reg
        //   jmp jmp_reg
        let mut rip_lea_rva: [Option<usize>; 16] = [Option::None; 16];
        let mut switch_tbl_for_reg: [Option<usize>; 16] = [Option::None; 16];
        let mut pending_cmp_bound: Option<usize> = Option::None;
        let mut switch_bound: Option<usize> = Option::None;

        while mask != 0 || spill_rsp.is_some() {
            if steps >= MAX_STEPS_PER_PATH || off >= code.len() {
                return TlsSiteKind::Ambiguous;
            }
            steps += 1;
            let ip = base_ip + off as u64;
            let mut dec = Decoder::with_ip(64, &code[off..], ip, DecoderOptions::NONE);
            let ins: Instruction = dec.decode();
            if ins.is_invalid() {
                return TlsSiteKind::Ambiguous;
            }
            let next_off = off + ins.len();
            let op_count = ins.op_count();

            // Track `RSP` changes while a stack spill offset is live. On Win64 (no red zone),
            // `add rsp, imm` with `disp < imm` deallocates the spill slot cleanly; any other
            // `RSP` adjustment fails closed to `Ambiguous`.
            if let Some(disp) = spill_rsp
                && matches!(
                    ins.mnemonic(),
                    Mnemonic::Push | Mnemonic::Pop | Mnemonic::Sub | Mnemonic::Add | Mnemonic::Lea | Mnemonic::Mov
                )
                && op_count >= 1
                && ins.op_kind(0) == OpKind::Register
                && ins.op0_register() == Register::RSP
            {
                let imm = if ins.mnemonic() == Mnemonic::Add && op_count == 2 {
                    match ins.op_kind(1) {
                        OpKind::Immediate8 => Some(ins.immediate8() as i64),
                        OpKind::Immediate8to32 => Some(ins.immediate8to32() as i64),
                        OpKind::Immediate8to64 => Some(ins.immediate8to64()),
                        OpKind::Immediate32 => Some(ins.immediate32() as i64),
                        OpKind::Immediate32to64 => Some(ins.immediate32to64()),
                        _ => Option::None,
                    }
                } else {
                    Option::None
                };
                if let Some(add_imm) = imm
                    && add_imm > 0
                    && disp < add_imm as u64
                {
                    spill_rsp = Option::None;
                    off = next_off;
                    continue;
                }
                return TlsSiteKind::Ambiguous;
            }

            // Track switch bounds strictly via `cmp idx, N` -> unsigned range check (`ja`/`jbe`).
            if ins.mnemonic() == Mnemonic::Cmp && op_count == 2 {
                let imm = match ins.op_kind(1) {
                    OpKind::Immediate8 | OpKind::Immediate8to32 | OpKind::Immediate8to64 => {
                        Some(ins.immediate8() as usize)
                    }
                    OpKind::Immediate32 | OpKind::Immediate32to64 => {
                        usize::try_from(ins.immediate32()).ok()
                    }
                    _ => Option::None,
                };
                pending_cmp_bound = imm.filter(|&n| n < 128).map(|n| n + 1);
            } else if matches!(ins.mnemonic(), Mnemonic::Ja | Mnemonic::Jbe) {
                if let Some(bound) = pending_cmp_bound.take() {
                    switch_bound = Some(bound);
                }
            } else if ins.rflags_modified() != 0 {
                pending_cmp_bound = Option::None;
            }

            // Track switch jump-table base registers (`lea reg, [rip + disp]` and `add dst, tbl`).
            if ins.mnemonic() == Mnemonic::Lea
                && op_count == 2
                && ins.op_kind(0) == OpKind::Register
                && ins.op_kind(1) == OpKind::Memory
                && ins.memory_base() == Register::RIP
                && ins.memory_index() == Register::None
                && let Some(dst) = reg_gpr_id(ins.op0_register())
            {
                rip_lea_rva[dst as usize] = usize::try_from(ins.memory_displacement64()).ok();
                switch_tbl_for_reg[dst as usize] = Option::None;
            } else if ins.mnemonic() == Mnemonic::Add
                && op_count == 2
                && ins.op_kind(0) == OpKind::Register
                && ins.op_kind(1) == OpKind::Register
                && let (Some(dst), Some(src)) = (reg_gpr_id(ins.op0_register()), reg_gpr_id(ins.op1_register()))
                && let Some(tbl) = rip_lea_rva[src as usize]
            {
                switch_tbl_for_reg[dst as usize] = Some(tbl);
                rip_lea_rva[dst as usize] = Option::None;
            } else if op_count >= 1
                && ins.op_kind(0) == OpKind::Register
                && let Some(dst) = reg_gpr_id(ins.op0_register())
            {
                rip_lea_rva[dst as usize] = Option::None;
                if ins.mnemonic() != Mnemonic::Jmp {
                    switch_tbl_for_reg[dst as usize] = Option::None;
                }
            }

            // 1. Track single `[rsp + disp]` stack spill / reload / overwrite of `tls_arr`.
            if ins.mnemonic() == Mnemonic::Mov && op_count == 2 {
                // Store into `[rsp + disp]`: `mov [rsp + disp], r64`
                if ins.op_kind(0) == OpKind::Memory
                    && ins.op_kind(1) == OpKind::Register
                    && ins.memory_base() == Register::RSP
                    && ins.memory_index() == Register::None
                {
                    let disp = ins.memory_displacement64();
                    let src_reg = ins.op1_register();
                    if let Some(src) = reg_gpr_id(src_reg)
                        && (mask & (1u16 << src)) != 0
                    {
                        if !is_gpr64(src_reg) || (spill_rsp.is_some() && spill_rsp != Some(disp)) {
                            return TlsSiteKind::Ambiguous;
                        }
                        spill_rsp = Some(disp);
                        off = next_off;
                        continue;
                    } else if spill_rsp == Some(disp) {
                        spill_rsp = Option::None;
                        off = next_off;
                        continue;
                    }
                }
                // Reload from `[rsp + disp]`: `mov r64, [rsp + disp]`
                if ins.op_kind(0) == OpKind::Register
                    && ins.op_kind(1) == OpKind::Memory
                    && ins.memory_base() == Register::RSP
                    && ins.memory_index() == Register::None
                    && spill_rsp == Some(ins.memory_displacement64())
                {
                    let dst_reg = ins.op0_register();
                    if !is_gpr64(dst_reg) {
                        return TlsSiteKind::Ambiguous;
                    }
                    if let Some(dst) = reg_gpr_id(dst_reg) {
                        mask |= 1u16 << dst;
                    }
                    off = next_off;
                    continue;
                }
            }

            // 2. Inspect memory operand (if any) for dereference of a tracked TLS-array reg.
            let mut has_mem = false;
            for op in 0..op_count {
                if ins.op_kind(op) == OpKind::Memory {
                    has_mem = true;
                    break;
                }
            }
            if has_mem {
                let base_id = reg_gpr_id(ins.memory_base());
                let idx_id = reg_gpr_id(ins.memory_index());
                let base_tracked = base_id.is_some_and(|id| (mask & (1u16 << id)) != 0);
                let idx_tracked = idx_id.is_some_and(|id| (mask & (1u16 << id)) != 0);
                if idx_tracked {
                    return TlsSiteKind::Ambiguous;
                }
                if base_tracked {
                    if ins.memory_displacement64() != 0 {
                        return TlsSiteKind::Ambiguous;
                    }
                    let is_read_or_lea = matches!(ins.mnemonic(), Mnemonic::Mov | Mnemonic::Lea)
                        && ins.op_kind(0) == OpKind::Register
                        && ins.op_kind(1) == OpKind::Memory;
                    if !is_read_or_lea {
                        return TlsSiteKind::Ambiguous;
                    }
                    let Some(dst) = reg_gpr_id(ins.op0_register()) else {
                        return TlsSiteKind::Ambiguous;
                    };
                    if idx_id.is_some() {
                        if ins.memory_index_scale() != 8
                            || ins.mnemonic() != Mnemonic::Mov
                            || !is_gpr64(ins.op0_register())
                            || ins.len() < 4
                        {
                            return TlsSiteKind::Ambiguous;
                        }
                        let base = base_id.unwrap();
                        if base == 4 {
                            return TlsSiteKind::Ambiguous;
                        }
                        let deref = IndexedDeref { offset: off, len: ins.len(), dst, base };
                        if !indexed_derefs.contains(&deref) {
                            indexed_derefs.push(deref);
                        }
                    } else {
                        if ins.mnemonic() == Mnemonic::Lea {
                            if is_gpr64(ins.op0_register()) {
                                mask |= 1u16 << dst;
                            } else {
                                return TlsSiteKind::Ambiguous;
                            }
                            off = next_off;
                            continue;
                        }
                        seen_zero = true;
                    }
                    // `mov dst, [tls_arr...]` overwrites `dst` with the TLS block pointer.
                    mask &= !(1u16 << dst);
                    off = next_off;
                    continue;
                }
            }

            // 3. Check non-memory operands referencing a tracked register.
            if ins.mnemonic() == Mnemonic::Mov
                && op_count == 2
                && ins.op_kind(0) == OpKind::Register
                && ins.op_kind(1) == OpKind::Register
            {
                let dst_reg = ins.op0_register();
                let src_reg = ins.op1_register();
                if let (Some(dst), Some(src)) = (reg_gpr_id(dst_reg), reg_gpr_id(src_reg)) {
                    if (mask & (1u16 << src)) != 0 {
                        if !is_gpr64(dst_reg) || !is_gpr64(src_reg) {
                            return TlsSiteKind::Ambiguous;
                        }
                        mask |= 1u16 << dst;
                    } else {
                        mask &= !(1u16 << dst);
                    }
                    off = next_off;
                    continue;
                }
            }

            let op0_pure_write = matches!(
                ins.mnemonic(),
                Mnemonic::Mov
                    | Mnemonic::Movzx
                    | Mnemonic::Movsx
                    | Mnemonic::Movsxd
                    | Mnemonic::Lea
                    | Mnemonic::Pop
                    | Mnemonic::Shlx
                    | Mnemonic::Shrx
                    | Mnemonic::Sarx
                    | Mnemonic::Andn
                    | Mnemonic::Bextr
                    | Mnemonic::Bzhi
                    | Mnemonic::Tzcnt
                    | Mnemonic::Lzcnt
                    | Mnemonic::Popcnt
                    | Mnemonic::Bsf
                    | Mnemonic::Bsr
                    | Mnemonic::Blsr
                    | Mnemonic::Blsi
                    | Mnemonic::Blsmsk
                    | Mnemonic::Pextrb
                    | Mnemonic::Pextrw
                    | Mnemonic::Pextrd
                    | Mnemonic::Pextrq
                    | Mnemonic::Vpextrb
                    | Mnemonic::Vpextrw
                    | Mnemonic::Vpextrd
                    | Mnemonic::Vpextrq
                    | Mnemonic::Extractps
                    | Mnemonic::Vextractps
                    | Mnemonic::Movd
                    | Mnemonic::Movq
                    | Mnemonic::Vmovd
                    | Mnemonic::Vmovq
                    | Mnemonic::Cvtss2si
                    | Mnemonic::Cvttss2si
                    | Mnemonic::Cvtsd2si
                    | Mnemonic::Cvttsd2si
                    | Mnemonic::Vcvtss2si
                    | Mnemonic::Vcvttss2si
                    | Mnemonic::Vcvtsd2si
                    | Mnemonic::Vcvttsd2si
                    | Mnemonic::Vmovmskps
                    | Mnemonic::Vmovmskpd
                    | Mnemonic::Vpmovmskb
                    | Mnemonic::Movmskps
                    | Mnemonic::Movmskpd
                    | Mnemonic::Pmovmskb
                    | Mnemonic::Sete
                    | Mnemonic::Setne
                    | Mnemonic::Setl
                    | Mnemonic::Setle
                    | Mnemonic::Setg
                    | Mnemonic::Setge
                    | Mnemonic::Setb
                    | Mnemonic::Setbe
                    | Mnemonic::Seta
                    | Mnemonic::Setae
                    | Mnemonic::Sets
                    | Mnemonic::Setns
                    | Mnemonic::Setp
                    | Mnemonic::Setnp
                    | Mnemonic::Seto
                    | Mnemonic::Setno
            ) || (ins.mnemonic() == Mnemonic::Imul && op_count == 3);
            // `xor r, r`, `sub r, r`, and `sbb r, r` overwrite `r` independently of its prior value.
            let is_zero_idiom = matches!(ins.mnemonic(), Mnemonic::Xor | Mnemonic::Sub | Mnemonic::Sbb)
                && op_count == 2
                && ins.op_kind(0) == OpKind::Register
                && ins.op_kind(1) == OpKind::Register
                && ins.op0_register() == ins.op1_register();

            if is_zero_idiom {
                if let Some(dst) = reg_gpr_id(ins.op0_register()) {
                    mask &= !(1u16 << dst);
                }
            } else {
                for op in 0..op_count {
                    if ins.op_kind(op) == OpKind::Register {
                        if op == 0 && op0_pure_write {
                            continue;
                        }
                        if let Some(id) = reg_gpr_id(ins.op_register(op))
                            && (mask & (1u16 << id)) != 0
                        {
                            return TlsSiteKind::Ambiguous;
                        }
                    }
                }
                if op0_pure_write
                    && op_count >= 1
                    && ins.op_kind(0) == OpKind::Register
                    && let Some(dst) = reg_gpr_id(ins.op0_register())
                {
                    mask &= !(1u16 << dst);
                }
            }

            // 4. Control flow transitions while `mask` or `spill_rsp` is still live.
            let seen_any = !indexed_derefs.is_empty() || seen_zero;
            match ins.flow_control() {
                FlowControl::Next => {
                    off = next_off;
                }
                FlowControl::UnconditionalBranch => {
                    let tgt = ins.near_branch_target();
                    let Some(tgt_off) = tgt.checked_sub(base_ip).map(|d| d as usize) else {
                        return TlsSiteKind::Ambiguous;
                    };
                    if tgt_off >= code.len() {
                        return TlsSiteKind::Ambiguous;
                    }
                    let state = (tgt_off, mask, spill_rsp);
                    if visited.contains(&state) {
                        break;
                    }
                    if visited.len() < MAX_PATHS {
                        visited.insert(state);
                        off = tgt_off;
                    } else {
                        return TlsSiteKind::Ambiguous;
                    }
                }
                FlowControl::ConditionalBranch => {
                    let tgt = ins.near_branch_target();
                    let Some(tgt_off) = tgt.checked_sub(base_ip).map(|d| d as usize) else {
                        return TlsSiteKind::Ambiguous;
                    };
                    if tgt_off >= code.len() {
                        return TlsSiteKind::Ambiguous;
                    }
                    if mask != 0 || spill_rsp.is_some() {
                        let state = (tgt_off, mask, spill_rsp);
                        if !visited.contains(&state) {
                            if visited.len() < MAX_PATHS {
                                visited.insert(state);
                                worklist.push(state);
                            } else {
                                return TlsSiteKind::Ambiguous;
                            }
                        }
                    }
                    off = next_off;
                }
                FlowControl::Call | FlowControl::IndirectCall => {
                    pending_cmp_bound = Option::None;
                    switch_bound = Option::None;
                    let preserves_all = ins.flow_control() == FlowControl::Call
                        && usize::try_from(ins.near_branch_target())
                            .ok()
                            .is_some_and(|tgt| is_msvc_chkstk(image, tgt));
                    if !preserves_all && (mask & WIN64_VOLATILE_MASK) != 0 {
                        if seen_any {
                            mask &= !WIN64_VOLATILE_MASK;
                        } else {
                            return TlsSiteKind::Ambiguous;
                        }
                    }
                    off = next_off;
                }
                FlowControl::Return | FlowControl::Interrupt | FlowControl::Exception => {
                    if seen_any {
                        break;
                    }
                    return TlsSiteKind::Ambiguous;
                }
                FlowControl::IndirectBranch => {
                    // 1. MSVC relative switch jump table (`lea tbl, [rip+disp]; movsxd reg, [tbl+idx*4]; add reg, tbl; jmp reg`):
                    //    enumerate all contiguous in-function case targets and follow every one of them.
                    if ins.op_kind(0) == OpKind::Register
                        && let Some(jmp_reg) = reg_gpr_id(ins.op0_register())
                        && let Some(tbl_rva) = switch_tbl_for_reg[jmp_reg as usize]
                        && tbl_rva + 4 <= image.len()
                    {
                        let in_fn = |tgt_rva: usize| match fn_bounds {
                            Some((b, e)) => tgt_rva >= b && tgt_rva < e,
                            Option::None => true,
                        };
                        let bound_opt = switch_bound.take();
                        let mut targets = Vec::new();
                        if let Some(bound) = bound_opt
                            && tbl_rva + bound * 4 <= image.len()
                        {
                            let mut valid_all = true;
                            for idx in 0..bound {
                                let entry_off = tbl_rva + idx * 4;
                                let rel = i32::from_le_bytes(
                                    image[entry_off..entry_off + 4].try_into().unwrap(),
                                );
                                let Some(tgt_rva) = tbl_rva.checked_add_signed(rel as isize) else {
                                    valid_all = false;
                                    break;
                                };
                                let Some(tgt_off) = tgt_rva.checked_sub(section_rva) else {
                                    valid_all = false;
                                    break;
                                };
                                if !in_fn(tgt_rva) || tgt_off >= code.len() || tgt_off.abs_diff(off) > 0x8000 {
                                    valid_all = false;
                                    break;
                                }
                                targets.push(tgt_off);
                            }
                            if !valid_all {
                                targets.clear();
                            }
                        } else {
                            // Unbounded enum switch: contiguous forward targets strictly inside the
                            // enclosing `.pdata` function (stops cleanly before the next function's table).
                            for idx in 0..64usize {
                                let entry_off = tbl_rva + idx * 4;
                                if entry_off + 4 > image.len() {
                                    break;
                                }
                                let rel = i32::from_le_bytes(
                                    image[entry_off..entry_off + 4].try_into().unwrap(),
                                );
                                let Some(tgt_rva) = tbl_rva.checked_add_signed(rel as isize) else {
                                    break;
                                };
                                let Some(tgt_off) = tgt_rva.checked_sub(section_rva) else {
                                    break;
                                };
                                if !in_fn(tgt_rva)
                                    || tgt_off <= off
                                    || tgt_off >= code.len()
                                    || tgt_off - off > 0x4000
                                {
                                    break;
                                }
                                targets.push(tgt_off);
                            }
                        }
                        if !targets.is_empty() {
                            for tgt_off in targets {
                                let state = (tgt_off, mask, spill_rsp);
                                if !visited.contains(&state) {
                                    if visited.len() >= MAX_PATHS {
                                        return TlsSiteKind::Ambiguous;
                                    }
                                    visited.insert(state);
                                    worklist.push(state);
                                }
                            }
                            break;
                        }
                    }
                    // 2. Virtual/IAT/register tail-call leaving the function (`jmp [rax+disp]`, `jmp [rip+iat]`, `jmp rax`):
                    //    valid once a deref has been observed and only volatile regs remain live.
                    if seen_any
                        && (mask & !WIN64_VOLATILE_MASK) == 0
                        && spill_rsp.is_none()
                    {
                        break;
                    }
                    return TlsSiteKind::Ambiguous;
                }
                _ => {
                    return TlsSiteKind::Ambiguous;
                }
            }
        }
    }

    match (!indexed_derefs.is_empty(), seen_zero) {
        (true, false) => TlsSiteKind::Indexed(indexed_derefs.into_iter().map(|d| d.offset).collect()),
        (false, true) => TlsSiteKind::ZeroFolded,
        (true, true) => TlsSiteKind::DualUse(indexed_derefs),
        (false, false) => TlsSiteKind::Ambiguous,
    }
}

/// Scans `code` for all `mov r64, gs:[0x58]` sites: `(offset, reg_id)`.
fn find_tls_loads(code: &[u8]) -> Vec<(usize, u8)> {
    let mut sites = Vec::new();
    let mut i = 0;
    while i + LOAD_LEN <= code.len() {
        let c = &code[i..i + LOAD_LEN];
        let rex = c[1];
        let reg = ((c[3] >> 3) & 7) | if rex & 4 != 0 { 8 } else { 0 };
        // shortcut: a byte match, not a decode. In the title all
        // 53,246 hits are instruction starts and none is missed (checked
        // against a full disassembly); decode .text if a title shows one.
        if c[0] == 0x65
            && (rex == 0x48 || rex == 0x4C)
            && c[2] == 0x8B
            && c[3] & 0xC7 == 0x04
            && c[4..] == [0x25, 0x58, 0, 0, 0]
            && reg != 4
        {
            sites.push((i, reg));
            i += LOAD_LEN;
        } else {
            i += 1;
        }
    }
    sites
}

/// The TLS index the OS gave the title's image (`u32::MAX`: none yet).
static TITLE_INDEX: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// The slot of the thread's TLS array that holds the title's static TLS
/// block (`gs:[0x58]` then `[index]`): what the title's `[gs:58h][0]`
/// reads once its loads are redirected. `None` before the image is mapped,
/// or if it has no static TLS.
pub fn title_tls_index() -> Option<u32> {
    let index = TITLE_INDEX.load(std::sync::atomic::Ordering::Relaxed);
    (index != u32::MAX).then_some(index)
}

/// Base address of the title's static TLS block for the calling thread
/// (`gs:[0x58][title_tls_index()]`), or `None` if unavailable.
pub fn title_tls_block() -> Option<usize> {
    let index = title_tls_index()? as usize;
    let array: usize;
    // SAFETY: Win64 TEB stores `ThreadLocalStoragePointer` at `gs:[0x58]`.
    unsafe {
        std::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) array,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    if array == 0 {
        return None;
    }
    // SAFETY: `index` was assigned by the OS loader for the mapped title DLL,
    // so `array[index]` is valid for every thread attached to the module.
    let block = unsafe { (array as *const usize).add(index).read() };
    (block != 0).then_some(block)
}

/// Redirects the image's TLS-array loads if the OS gave it an index other
/// than 0. Returns the number of loads patched.
///
/// # Safety
/// `base` is the image `info` describes, mapped and not yet running.
pub(crate) unsafe fn redirect(base: usize, info: &ImageInfo) -> Result<usize> {
    let Some(tls) = &info.tls else { return Ok(0) };
    // SAFETY: the TLS directory and the index it points to are in the image;
    // the OS relocated the pointer and wrote the index.
    let index_at = unsafe {
        ((base + tls.directory_rva as usize + TLS64_ADDRESS_OF_INDEX) as *const usize).read()
    } as *mut u32;
    // SAFETY: as above.
    let index = unsafe { index_at.read() };
    TITLE_INDEX.store(index, std::sync::atomic::Ordering::Relaxed);
    if index == 0 {
        return Ok(0);
    }
    let thunks = thunks(near(base, info.size_of_image as usize)?, index)?;
    let exec_sections: Vec<_> = info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
        .collect();

    // Pre-scan and classify every `mov r64, gs:[0x58]` site across all executable
    // sections before modifying a single byte. If EVERY site classifies cleanly
    // as `Indexed`, `ZeroFolded`, or `DualUse` (with zero overlap between
    // `Indexed` and `DualUse` deref offsets), keep `_tls_index = index` intact
    // and leave all `Indexed` sites 100% unpatched (zero thunk call / BTB overhead).
    // If even ONE site is `Ambiguous` or overlaps, fail closed to patching all
    // sites and zeroing `_tls_index`.
    let try_selective = selective_enabled();
    // SAFETY: mapped image span `[base, base + size_of_image)` is readable before title runs.
    let image = unsafe { std::slice::from_raw_parts(base as *const u8, info.size_of_image as usize) };
    let pdata = if try_selective {
        parse_pdata_bounds(image)
    } else {
        Vec::new()
    };
    let mut section_plans: Vec<Vec<(usize, u8, TlsSiteKind)>> = Vec::with_capacity(exec_sections.len());
    let mut total_indexed = 0usize;
    let mut total_zero = 0usize;
    let mut total_dual = 0usize;
    let mut total_ambiguous = 0usize;
    let mut any_overlap = false;
    for section in &exec_sections {
        let start = base + section.rva as usize;
        let len = section.virtual_size as usize;
        // SAFETY: the section is mapped, readable code in `base` before title runs.
        let code = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
        let loads = find_tls_loads(code);
        let mut plan = Vec::with_capacity(loads.len());
        let mut indexed_deref_set = std::collections::HashSet::new();
        let mut dual_deref_map = std::collections::HashMap::<usize, (u8, u8, usize)>::new();
        for (off, reg) in loads {
            let kind = if try_selective {
                let fn_bounds = find_fn_bounds(&pdata, section.rva as usize + off);
                classify_tls_site(image, code, section.rva as usize, off, reg, fn_bounds)
            } else {
                TlsSiteKind::Ambiguous
            };
            match &kind {
                TlsSiteKind::Indexed(derefs) => {
                    total_indexed += 1;
                    for &d in derefs {
                        indexed_deref_set.insert(d);
                    }
                }
                TlsSiteKind::ZeroFolded => total_zero += 1,
                TlsSiteKind::DualUse(derefs) => {
                    total_dual += 1;
                    for d in derefs {
                        if encode_mov_deref_zero(d.dst, d.base, d.len).is_none() {
                            any_overlap = true;
                        }
                        if let Some(&prev) = dual_deref_map.get(&d.offset) {
                            if prev != (d.dst, d.base, d.len) {
                                any_overlap = true;
                            }
                        } else {
                            dual_deref_map.insert(d.offset, (d.dst, d.base, d.len));
                        }
                    }
                }
                TlsSiteKind::Ambiguous => total_ambiguous += 1,
            }
            plan.push((off, reg, kind));
        }
        if dual_deref_map.keys().any(|k| indexed_deref_set.contains(k)) {
            any_overlap = true;
        }
        section_plans.push(plan);
    }

    let use_selective = try_selective && total_ambiguous == 0 && !any_overlap && total_indexed > 0;
    let mut patched = 0;
    for (section, plan) in exec_sections.iter().zip(&section_plans) {
        let start = base + section.rva as usize;
        let len = section.virtual_size as usize;
        let mut old = 0;
        // SAFETY: the section is part of the mapped image.
        if unsafe { VirtualProtect(start as _, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            bail!(
                "VirtualProtect(code) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: writable now, and no title code runs yet.
        let code = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, len) };
        patched += patch_plan(code, start, thunks, plan, use_selective);
        // SAFETY: restoring the protection we changed; flushing our own code.
        unsafe {
            VirtualProtect(start as _, len, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), start as _, len);
        }
    }
    if use_selective {
        tracing::info!(
            index,
            unpatched_indexed = total_indexed,
            patched_zero_folded = total_zero,
            patched_dual_use = total_dual,
            "static TLS: selective un-thunking active (_tls_index kept at {index}, LARP_TLS_SELECTIVE=1)"
        );
    } else {
        // SAFETY: see `index_at`; `.data` is writable.
        unsafe { index_at.write(0) };
        tracing::info!(
            index,
            patched,
            indexed = total_indexed,
            zero_folded = total_zero,
            dual_use = total_dual,
            ambiguous = total_ambiguous,
            any_overlap,
            selective_requested = try_selective,
            "static TLS: redirected all sites (_tls_index zeroed)"
        );
    }
    Ok(patched)
}

/// Applies the TLS patch plan to `code` (at address `at`). When `selective` is
/// true, `TlsSiteKind::Indexed` sites are left untouched, `ZeroFolded` sites
/// call `thunks[r]`, and `DualUse` sites call `thunks[r]` while rewriting their
/// `[base + idx*8]` derefs in-place to `mov dst, [base]`.
fn patch_plan(
    code: &mut [u8],
    at: usize,
    thunks: usize,
    plan: &[(usize, u8, TlsSiteKind)],
    selective: bool,
) -> usize {
    let mut count = 0;
    for (i, reg, kind) in plan {
        if selective && matches!(kind, TlsSiteKind::Indexed(_)) {
            continue;
        }
        let rel = (thunks + usize::from(*reg) * THUNK_SIZE) as i64 - (at + *i + 5) as i64;
        code[*i] = 0xE8;
        code[*i + 1..*i + 5].copy_from_slice(&(rel as i32).to_le_bytes());
        code[*i + 5..*i + 9].copy_from_slice(&[0x0F, 0x1F, 0x40, 0x00]);
        if selective && let TlsSiteKind::DualUse(derefs) = kind {
            for d in derefs {
                let patch = encode_mov_deref_zero(d.dst, d.base, d.len)
                    .expect("DualUse deref pre-validated before patch_plan");
                code[d.offset..d.offset + d.len].copy_from_slice(&patch);
            }
        }
        count += 1;
    }
    count
}

/// Fills `block` with one thunk per register: `mov r, gs:[0x58];
/// lea r, [r + index * 8]; ret` (flags untouched, like the load it replaces).
fn thunks(block: *mut u8, index: u32) -> Result<usize> {
    let disp = (index * 8).to_le_bytes();
    for reg in 0..16u8 {
        let (r, low) = (reg >> 3, reg & 7);
        let mut code = vec![0x65, 0x48 | r << 2, 0x8B, low << 3 | 4, 0x25, 0x58, 0, 0, 0];
        code.extend([0x48 | r << 2 | r, 0x8D, 0x80 | low << 3 | low]);
        if low == 4 {
            code.push(0x24); // SIB: [r12 + disp32]
        }
        code.extend(disp);
        code.push(0xC3);
        // SAFETY: `block` holds 16 thunks and is still writable.
        unsafe {
            std::ptr::copy_nonoverlapping(
                code.as_ptr(),
                block.add(usize::from(reg) * THUNK_SIZE),
                code.len(),
            )
        };
    }
    let mut old = 0;
    // SAFETY: `block` is our allocation of one page.
    if unsafe { VirtualProtect(block as _, 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
        bail!(
            "VirtualProtect(TLS thunks) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(block as usize)
}

/// One writable page within `rel32` reach of `[base, base + size)`. Leaked:
/// title code calls into it for the life of the process (these thunks, and
/// the blocks of `crate::detour`).
pub(crate) fn near(base: usize, size: usize) -> Result<*mut u8> {
    near_block(base, size, 4096)
}

/// `len` writable, zeroed bytes within `rel32` reach of `[base, base +
/// size)`, leaked like [`near`]'s page.
pub(crate) fn near_block(base: usize, size: usize, len: usize) -> Result<*mut u8> {
    const GRANULE: usize = 0x1_0000;
    // The search spans 1 GiB each side, so every call site stays in reach.
    if size >= 1 << 30 {
        bail!("image too large for a page of ours within rel32 reach");
    }
    let above = (base + size).next_multiple_of(GRANULE);
    for k in 0..(1usize << 14) {
        for hint in [
            base.checked_sub(len.next_multiple_of(GRANULE) + k * GRANULE),
            Some(above + k * GRANULE),
        ] {
            let Some(hint) = hint else { continue };
            // SAFETY: a fresh allocation at a free address, or null.
            let p = unsafe {
                VirtualAlloc(
                    hint as *const c_void,
                    len,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if !p.is_null() {
                return Ok(p.cast());
            }
        }
    }
    bail!("no free page near the image")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_tls_indexed_zero_folded_and_ambiguous() {
        // 1. Indexed: mov rdx, gs:[0x58]; mov rcx, [rdx + rcx*8]; ret
        let indexed: &[u8] = &[
            0x65, 0x48, 0x8B, 0x14, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rdx, gs:[0x58]
            0x48, 0x8B, 0x0C, 0xCA, // mov rcx, [rdx + rcx*8]
            0xC3, // ret
        ];
        assert!(matches!(classify_tls_site(indexed, indexed, 0, 0, 2, Option::None), TlsSiteKind::Indexed(_)));

        // 2. Zero-folded (rax): mov rax, gs:[0x58]; mov rax, [rax]; ret
        let zero_rax: &[u8] = &[
            0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rax, gs:[0x58]
            0x48, 0x8B, 0x00, // mov rax, [rax]
            0xC3,
        ];
        assert_eq!(classify_tls_site(zero_rax, zero_rax, 0, 0, 0, Option::None), TlsSiteKind::ZeroFolded);

        // 3. Zero-folded (r13 with disp8=0): mov r13, gs:[0x58]; mov rax, [r13+0]; ret
        let zero_r13: &[u8] = &[
            0x65, 0x4C, 0x8B, 0x2C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov r13, gs:[0x58]
            0x49, 0x8B, 0x45, 0x00, // mov rax, [r13 + 0]
            0xC3,
        ];
        assert_eq!(classify_tls_site(zero_r13, zero_r13, 0, 0, 13, Option::None), TlsSiteKind::ZeroFolded);

        // 4. DualUse (CSE): mov rcx, gs:[0x58]; mov rax, [rcx + rax*8]; mov rcx, [rcx]; ret
        let dual: &[u8] = &[
            0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rcx, gs:[0x58]
            0x48, 0x8B, 0x04, 0xC1, // mov rax, [rcx + rax*8]
            0x48, 0x8B, 0x09, // mov rcx, [rcx]
            0xC3,
        ];
        assert_eq!(
            classify_tls_site(dual, dual, 0, 0, 1, Option::None),
            TlsSiteKind::DualUse(vec![IndexedDeref { offset: 9, len: 4, dst: 0, base: 1 }])
        );

        // 5. Long-span callee-saved DualUse (>120 instructions between [rbx] and [rbx+rax*8])
        //    must still be classified as DualUse (regression for retail 0x5c3e661 -> 0x5c3e9e0).
        let mut long_dual = vec![
            0x65, 0x48, 0x8B, 0x1C, 0x25, 0x58, 0x00, 0x00, 0x00, // mov rbx, gs:[0x58]
            0x48, 0x8B, 0x03, // mov rax, [rbx]
        ];
        long_dual.resize(long_dual.len() + 150, 0x90); // 150 NOPs
        let late_off = long_dual.len();
        long_dual.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC3, 0xC3]); // mov rax, [rbx + rax*8]; ret
        assert_eq!(
            classify_tls_site(&long_dual, &long_dual, 0, 0, 3, Option::None),
            TlsSiteKind::DualUse(vec![IndexedDeref { offset: late_off, len: 4, dst: 0, base: 3 }])
        );

        // 6. Verify DualUse in-place rewrite decodes cleanly for every register pair.
        for dst in 0..16u8 {
            for base in 0..16u8 {
                if base == 4 {
                    assert!(encode_mov_deref_zero(dst, base, 4).is_none());
                    continue;
                }
                let enc = encode_mov_deref_zero(dst, base, 4).expect("valid encoding");
                assert_eq!(enc.len(), 4);
                let mut dec = Decoder::with_ip(64, &enc, 0x1000, DecoderOptions::NONE);
                let ins = dec.decode();
                assert_eq!(ins.mnemonic(), Mnemonic::Mov);
                assert_eq!(reg_gpr_id(ins.op0_register()), Some(dst));
                assert_eq!(reg_gpr_id(ins.memory_base()), Some(base));
                assert_eq!(ins.memory_index(), Register::None);
                assert_eq!(ins.memory_displacement64(), 0);
            }
        }

        // 7. Selective patch_plan skips Indexed, patches ZeroFolded, and rewrites DualUse.
        let mut buf = Vec::new();
        buf.extend_from_slice(indexed);
        let z_off = buf.len();
        buf.extend_from_slice(zero_rax);
        let d_off = buf.len();
        buf.extend_from_slice(dual);
        let loads = find_tls_loads(&buf);
        assert_eq!(loads.len(), 3);
        let plan: Vec<_> = loads
            .into_iter()
            .map(|(off, reg)| (off, reg, classify_tls_site(&buf, &buf, 0, off, reg, Option::None)))
            .collect();
        let patched = patch_plan(&mut buf, 0x1000, 0x2000, &plan, true);
        assert_eq!(patched, 2);
        assert_eq!(&buf[0..LOAD_LEN], &indexed[0..LOAD_LEN]);
        assert_eq!(buf[z_off], 0xE8);
        assert_eq!(&buf[z_off + 5..z_off + 9], &[0x0F, 0x1F, 0x40, 0x00]);
        assert_eq!(buf[d_off], 0xE8);
        assert_eq!(&buf[d_off + 9..d_off + 13], &[0x48, 0x8B, 0x01, 0x90]);
    }

    #[test]
    #[ignore = "reads local retail game_scarlett_master.exe to inspect TLS classification"]
    fn inspect_retail_tls_classification() {
        let path = std::path::Path::new(r"E:\Games\GTA.6.Recomp-InsaneRamZes\Game\game_scarlett_master.exe");
        let bytes = std::fs::read(path).expect("read exe");
        let pe = u32::from_le_bytes(bytes[0x3C..0x40].try_into().unwrap()) as usize;
        let num_sec = u16::from_le_bytes(bytes[pe + 6..pe + 8].try_into().unwrap()) as usize;
        let opt_size = u16::from_le_bytes(bytes[pe + 20..pe + 22].try_into().unwrap()) as usize;
        let size_of_image = u32::from_le_bytes(bytes[pe + 24 + 56..pe + 24 + 60].try_into().unwrap()) as usize;
        let sec_off = pe + 24 + opt_size;
        // Map PE headers + sections into a virtual-address image buffer so `.pdata` and
        // `.rdata` switch tables resolve by RVA.
        let mut image = vec![0u8; size_of_image];
        let size_of_headers = u32::from_le_bytes(bytes[pe + 24 + 60..pe + 24 + 64].try_into().unwrap()) as usize;
        let hdr_len = size_of_headers.min(bytes.len()).min(image.len());
        image[..hdr_len].copy_from_slice(&bytes[..hdr_len]);
        let mut exec_secs = Vec::new();
        for s in 0..num_sec {
            let o = sec_off + s * 40;
            let vsize = u32::from_le_bytes(bytes[o + 8..o + 12].try_into().unwrap()) as usize;
            let vrva = u32::from_le_bytes(bytes[o + 12..o + 16].try_into().unwrap()) as usize;
            let rsize = u32::from_le_bytes(bytes[o + 16..o + 20].try_into().unwrap()) as usize;
            let rptr = u32::from_le_bytes(bytes[o + 20..o + 24].try_into().unwrap()) as usize;
            let chars = u32::from_le_bytes(bytes[o + 36..o + 40].try_into().unwrap());
            let copy_len = vsize.min(rsize).min(size_of_image.saturating_sub(vrva));
            image[vrva..vrva + copy_len].copy_from_slice(&bytes[rptr..rptr + copy_len]);
            if chars & SCN_MEM_EXECUTE != 0 {
                exec_secs.push((vrva, copy_len));
            }
        }
        let pdata = parse_pdata_bounds(&image);
        assert!(!pdata.is_empty(), "expected non-empty .pdata bounds in retail image");
        let mut indexed = 0usize;
        let mut zero = 0usize;
        let mut dual = 0usize;
        let mut amb = 0usize;
        let mut overlap = 0usize;
        let mut caught_5c3e9e0 = false;
        let mut all_accounted_rvas = std::collections::HashSet::new();
        for (vrva, len) in &exec_secs {
            let vrva = *vrva;
            let len = *len;
            let code = &image[vrva..vrva + len];
            let mut idx_set = std::collections::HashSet::new();
            let mut dual_set = std::collections::HashSet::new();
            for (off, reg) in find_tls_loads(code) {
                let fn_bounds = find_fn_bounds(&pdata, vrva + off);
                match classify_tls_site(&image, code, vrva, off, reg, fn_bounds) {
                    TlsSiteKind::Indexed(derefs) => {
                        indexed += 1;
                        for d in derefs {
                            idx_set.insert(d);
                            all_accounted_rvas.insert(vrva + d);
                        }
                    }
                    TlsSiteKind::ZeroFolded => zero += 1,
                    TlsSiteKind::DualUse(derefs) => {
                        dual += 1;
                        for d in derefs {
                            if vrva + off == 0x5c3e661 && vrva + d.offset == 0x5c3e9e0 {
                                caught_5c3e9e0 = true;
                            }
                            assert!(encode_mov_deref_zero(d.dst, d.base, d.len).is_some());
                            dual_set.insert(d.offset);
                            all_accounted_rvas.insert(vrva + d.offset);
                        }
                    }
                    TlsSiteKind::Ambiguous => {
                        amb += 1;
                        eprintln!("  AMB: RVA={:#x} reg={reg}", vrva + off);
                    }
                }
            }
            overlap += dual_set.intersection(&idx_set).count();
        }
        // Ground-truth cross-check: EVERY `mov r32, [_tls_index]` read in `.text` must have
        // its matching `mov r64, [base + idx*8]` deref accounted for by Indexed or DualUse!
        let tls_index_rva = 0x6E08B2Cusize;
        let mut total_tls_index_reads = 0usize;
        let mut unaccounted = Vec::new();
        let mut unaccounted_none_samples = Vec::new();
        let mut unaccounted_none = 0usize;
        for (vrva, len) in &exec_secs {
            let vrva = *vrva;
            let len = *len;
            let code = &image[vrva..vrva + len];
            let mut i = 0;
            while i + 6 <= len {
                if code[i] == 0x8B && (code[i + 1] & 0xC7) == 0x05 {
                    let disp = i32::from_le_bytes(code[i + 2..i + 6].try_into().unwrap());
                    let target = (vrva + i + 6).wrapping_add_signed(disp as isize);
                    if target == tls_index_rva {
                        total_tls_index_reads += 1;
                        // Scan forward for a `mov r64, [base + idx*8]` deref right after `mov r32, [_tls_index]`.
                        // Checking only scale == 8 avoids mis-parsing a preceding branch disp byte `0x44..0x4F` as REX.R.
                        let mut dec = Decoder::with_ip(64, &code[i + 6..], (vrva + i + 6) as u64, DecoderOptions::NONE);
                        let mut found = false;
                        let mut first_deref = Option::None;
                        for _ in 0..64 {
                            let ins = dec.decode();
                            if ins.is_invalid() { break; }
                            if ins.mnemonic() == Mnemonic::Mov
                                && ins.op_count() == 2
                                && ins.op_kind(1) == OpKind::Memory
                                && ins.memory_index_scale() == 8
                                && ins.memory_displacement64() == 0
                            {
                                let d_rva = ins.ip() as usize;
                                if first_deref.is_none() {
                                    first_deref = Some(d_rva);
                                }
                                if all_accounted_rvas.contains(&d_rva) {
                                    found = true;
                                    break;
                                }
                            }
                            if matches!(ins.flow_control(), FlowControl::Return) {
                                break;
                            }
                            if matches!(ins.flow_control(), FlowControl::Call | FlowControl::IndirectCall)
                                && !(ins.flow_control() == FlowControl::Call
                                    && usize::try_from(ins.near_branch_target())
                                        .ok()
                                        .is_some_and(|tgt| is_msvc_chkstk(&image, tgt)))
                            {
                                break;
                            }
                        }
                        if !found {
                            if first_deref.is_some() {
                                unaccounted.push((vrva + i, first_deref));
                            } else {
                                unaccounted_none += 1;
                                if unaccounted_none_samples.len() < 10 {
                                    unaccounted_none_samples.push(vrva + i);
                                }
                            }
                        }
                    }
                }
                i += 1;
            }
        }
        eprintln!(
            "RETAIL TLS: indexed={indexed} zero_folded={zero} dual_use={dual} ambiguous={amb} overlap={overlap} caught_5c3e9e0={caught_5c3e9e0}"
        );
        eprintln!(
            "GROUND TRUTH _tls_index: reads={total_tls_index_reads} accounted_derefs={} unaccounted_some={} unaccounted_none={unaccounted_none}",
            all_accounted_rvas.len(),
            unaccounted.len()
        );
        for (r, d) in unaccounted.iter().take(60) {
            eprintln!("  UNACCOUNTED _tls_index read={r:#x} deref={d:#x?}");
        }
        for r in &unaccounted_none_samples {
            eprintln!("  UNACCOUNTED_NONE _tls_index read={r:#x}");
        }
        assert!(caught_5c3e9e0, "must catch 0x5c3e661 -> 0x5c3e9e0 long-span DualUse");
        assert_eq!(amb, 0, "expected 0 ambiguous TLS sites on retail binary");
        assert_eq!(overlap, 0, "expected 0 Indexed/DualUse deref overlaps");
        assert_eq!(unaccounted.len(), 0, "every _tls_index deref must be accounted for");
    }
}
