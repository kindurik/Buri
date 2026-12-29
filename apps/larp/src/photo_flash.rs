// Adapted from PengVIn 0.3.3 (`crates/pengvin-game/src/photo_flash.rs`, GPL-3.0-or-later).

//! Retail `1.0.2.1` phone-camera shutter flash timing fix.
//!
//! At >30 FPS, the title copies the phone camera photo after a fixed frame
//! count (~8 frames) before its ~200 ms white shutter flash has finished
//! fading, leaving every saved photo with a washed-out white veil.
//! Holds the copy call at `title+0x17c_1b25` until the shutter flash alpha
//! at `[rdi + 0x10fec]` drops to `<= 0.004` (capped at 45 held frames).
//! `LARP_PHOTO_FLASH_FIX=0` leaves the title's code untouched.

use std::sync::atomic::AtomicU32;

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const SWITCH: &str = "LARP_PHOTO_FLASH_FIX";

/// In `+0x17bd7f0`, the load of the flash colour (RGBA f32, alpha at `+0x10fec`) from `rdi`.
const FLASH_LOAD_RVA: usize = 0x17c_1aa2;
const FLASH_LOAD_BYTES: [u8; 8] = [0xc5, 0xf8, 0x28, 0x87, 0xe0, 0x0f, 0x01, 0x00];

/// In `+0x17bd7f0`, the call to the photo copy (`call +0x28c04d0`).
const COPY_CALL_RVA: usize = 0x17c_1b25;
const COPY_CALL_BYTES: [u8; 5] = [0xe8, 0xa6, 0xe9, 0x0f, 0x01];
const COPY_TARGET_RVA: usize = 0x28c_04d0;

const FLASH_ALPHA: i32 = 0x10fec;
const FADED: f32 = 0.004;
const MOST_FRAMES: u8 = 45;

static HELD_FRAMES: AtomicU32 = AtomicU32::new(0);

fn enabled(value: Option<&str>) -> bool {
    !matches!(
        value.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

fn within_image(size: usize, rva: usize, len: usize) -> bool {
    rva.checked_add(len).is_some_and(|end| end <= size)
}

/// Compact 46-byte stub (fits within `larp_loader::call_stub`'s 48-byte slot)
/// that defers calling `target` while `[rdi + FLASH_ALPHA] > FADED`, up to
/// `MOST_FRAMES` consecutive frames, preserving all non-`rax` registers and
/// tail-jumping directly into `target` once faded.
fn photo_flash_stub(target: usize, held: *mut u32) -> [u8; 46] {
    let mut code = Vec::with_capacity(46);
    // mov eax, dword ptr [rdi + 0x10fec]        (6 bytes)
    code.extend_from_slice(&[0x8b, 0x87]);
    code.extend_from_slice(&FLASH_ALPHA.to_le_bytes());
    // cmp eax, FADED.to_bits()                  (5 bytes; non-negative f32 compares identically as i32)
    code.push(0x3d);
    code.extend_from_slice(&FADED.to_bits().to_le_bytes());
    // mov rax, &HELD_FRAMES                     (10 bytes; MOV does not modify EFLAGS)
    code.extend_from_slice(&[0x48, 0xb8]);
    code.extend_from_slice(&(held as usize as u64).to_le_bytes());
    // jle .faded                                (2 bytes; skips 2 + 3 + 2 + 1 = 8 bytes)
    code.extend_from_slice(&[0x7e, 0x08]);
    // inc dword ptr [rax]                       (2 bytes)
    code.extend_from_slice(&[0xff, 0x00]);
    // cmp dword ptr [rax], MOST_FRAMES          (3 bytes; signed imm8 = 45)
    code.extend_from_slice(&[0x83, 0x38, MOST_FRAMES]);
    // jae .faded                                (2 bytes; skips 1-byte ret)
    code.extend_from_slice(&[0x73, 0x01]);
    // ret                                       (1 byte: defer copy to next frame)
    code.push(0xc3);
    // .faded:
    // and dword ptr [rax], 0                    (3 bytes: reset held counter to 0)
    code.extend_from_slice(&[0x83, 0x20, 0x00]);
    // mov rax, target                           (10 bytes)
    code.extend_from_slice(&[0x48, 0xb8]);
    code.extend_from_slice(&(target as u64).to_le_bytes());
    // jmp rax                                   (2 bytes: tail-jump into photo copy)
    code.extend_from_slice(&[0xff, 0xe0]);
    code.try_into().expect("photo flash stub is 46 bytes")
}

/// # Safety
/// `base..base + size` must map the retail title image identified by `hash`, and
/// no title thread may be running yet.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    if hash != BUILD {
        return;
    }
    if !enabled(std::env::var(SWITCH).ok().as_deref()) {
        tracing::info!("photo flash: disabled by {SWITCH}");
        return;
    }
    for (rva, expected, what) in [
        (FLASH_LOAD_RVA, FLASH_LOAD_BYTES.as_slice(), "shutter flash colour load"),
        (COPY_CALL_RVA, COPY_CALL_BYTES.as_slice(), "phone photo copy call"),
    ] {
        if !within_image(size, rva, expected.len()) {
            tracing::warn!(rva = format_args!("{rva:#x}"), what, "photo flash: RVA outside image");
            return;
        }
        // SAFETY: bounds checked above; caller guarantees mapped image.
        let found = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) };
        if found != expected {
            tracing::warn!(rva = format_args!("{rva:#x}"), what, "photo flash: retail bytes differ");
            return;
        }
    }
    let stub = photo_flash_stub(base + COPY_TARGET_RVA, HELD_FRAMES.as_ptr());
    // SAFETY: verified 5-byte `call` instruction at `+0x17c_1b25`; stub fits in 48-byte slot
    // and preserves all non-volatile/argument registers before tail-jumping into `+0x28c_04d0`.
    match unsafe { larp_loader::call_stub(base + COPY_CALL_RVA, &COPY_CALL_BYTES, &stub) } {
        Ok(()) => tracing::info!(
            rva = format_args!("{COPY_CALL_RVA:#x}"),
            "photo flash: phone photo copy waits until shutter flash fades (PengVIn)"
        ),
        Err(error) => tracing::warn!(
            rva = format_args!("{COPY_CALL_RVA:#x}"),
            %error,
            "photo flash: patch not placed"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_call_decodes_to_expected_retail_target() {
        let rel = i32::from_le_bytes(COPY_CALL_BYTES[1..5].try_into().unwrap());
        let decoded = (COPY_CALL_RVA as i64 + 5 + rel as i64) as usize;
        assert_eq!(decoded, COPY_TARGET_RVA);
    }

    #[test]
    fn stub_fits_call_stub_slot_and_jumps_to_target() {
        let mut held = 0u32;
        let stub = photo_flash_stub(0x1122_3344_5566_7788, &mut held);
        assert_eq!(stub.len(), 46);
        assert_eq!(&stub[0..2], &[0x8b, 0x87]);
        assert_eq!(&stub[21..23], &[0x7e, 0x08]);
        assert_eq!(stub[30], 0xc3);
        assert_eq!(&stub[31..34], &[0x83, 0x20, 0x00]);
        assert_eq!(&stub[44..46], &[0xff, 0xe0]);
        assert!(enabled(None));
        assert!(!enabled(Some("0")));
    }
}
