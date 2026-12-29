// Adapted from @sanleesam (VODKA PR #3802, GPL-3.0-or-later) via VIctory Suspect v2.2.1.

//! The end of the title's pool of 48-byte render records: no crash when every record is in use.
//!
//! `poolfix.rs` makes the pool larger. When all of it is in use even so (or when it was left as
//! the title has it), the title's allocator (`title+0x4F3FAD0`) gets a null record and writes the
//! record at `0x10` (`title+0x4F3FC13`), crashing the game.
//!
//! This routes a null record safely to thread-local scratch memory and returns the title's own
//! null-record index (`record48_none`). `LARP_RECORD_POOL_CATCH=0` leaves the title's code as is.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use larp_game::hooks::{Function, RecordPools};

const SWITCH: &str = "LARP_RECORD_POOL_CATCH";

#[repr(align(64))]
struct Scratch {
    cell: UnsafeCell<[u8; 64]>,
}

thread_local! {
    static SCRATCH: Scratch = const { Scratch { cell: UnsafeCell::new([0; 64]) } };
}

static CAUGHT: AtomicU64 = AtomicU64::new(0);

extern "system" fn full() -> *mut u8 {
    let n = CAUGHT.fetch_add(1, Relaxed) + 1;
    if n == 1 || n.is_power_of_two() {
        tracing::warn!(
            caught = n,
            "record pool: 48-byte render record pool exhausted; routing draw to thread-local scratch"
        );
    }
    SCRATCH.with(|scratch| scratch.cell.get().cast())
}

/// In place of the allocator's `mov [rsi], eax; mov rax, rdi`: the same, after a null record
/// (`rdi`) is turned into thread-local scratch (`full`) and its index (`eax`) into `none`.
fn taken_stub(full: usize, none: usize) -> Vec<u8> {
    let mut stub = vec![0x48, 0x85, 0xFF, 0x75, 0]; // test rdi, rdi; jnz behind
    stub.extend([0x48, 0x83, 0xEC, 0x28]); // sub rsp, 28h
    stub.extend([0x48, 0xB8]); // mov rax, full
    stub.extend((full as u64).to_le_bytes());
    stub.extend([0xFF, 0xD0]); // call rax
    stub.extend([0x48, 0x83, 0xC4, 0x28]); // add rsp, 28h
    stub.extend([0x48, 0x89, 0xC7]); // mov rdi, rax
    stub.extend([0x48, 0xB9]); // mov rcx, none
    stub.extend((none as u64).to_le_bytes());
    stub.extend([0x8B, 0x01]); // mov eax, [rcx]
    stub[4] = (stub.len() - 5) as u8;
    stub.extend([0x89, 0x06, 0x48, 0x89, 0xF8, 0xC3]); // behind: mov [rsi], eax; mov rax, rdi; ret
    stub
}

/// # Safety
/// `base` is a mapped image reaching past `taken` with a u32 at `none`, and no title thread runs.
unsafe fn place(base: usize, taken: &Function, none: usize) -> Result<(), String> {
    let stub = taken_stub(full as *const () as usize, base + none);
    // SAFETY: two whole instructions compared by `call_stub`; stack is aligned.
    unsafe { larp_loader::call_stub(base + taken.rva, taken.entry, &stub) }
        .map_err(|e| e.to_string())
}

/// Catches exhaustion of the 48-byte render record pool before any title thread runs.
pub fn install(blake3_hex: &str, base: usize) {
    if larp_core::switch::off(SWITCH) {
        tracing::info!("record pool: its end is the title's own ({SWITCH}=0)");
        return;
    }
    let Some(pools) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.record_pools) else {
        tracing::debug!("hook: none for this build (record pool end)");
        return;
    };
    let RecordPools { record48_taken: taken, record48_none: none, .. } = pools;
    // SAFETY: mapped image for this build, before any title thread runs.
    match unsafe { place(base, &taken, none) } {
        Ok(()) => tracing::info!(
            "record pool: exhaustion guard placed at title+{:#x} ({SWITCH}=0: off)",
            taken.rva
        ),
        Err(why) => tracing::warn!("record pool: exhaustion guard left out: {why}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

    #[test]
    fn with_a_record_the_stub_does_what_the_title_does() {
        let taken = larp_game::hooks::hooks(BUILD).unwrap().record_pools.unwrap().record48_taken;
        let stub = taken_stub(0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00);
        assert_eq!(stub.len(), 46);
        assert_eq!(stub[..4], [0x48, 0x85, 0xFF, 0x75]);
        let behind = 5 + stub[4] as usize;
        assert_eq!(&stub[behind..behind + 5], taken.entry);
        assert_eq!(stub[behind + 5..], [0xC3]);
        assert_eq!(stub[11..19], 0x1122_3344_5566_7788u64.to_le_bytes());
        assert_eq!(stub[30..38], 0x99AA_BBCC_DDEE_FF00u64.to_le_bytes());
    }
}
