//! Anim post-job priority promotion (`+0x0007_487b`), ported from LMB v0.9.0
//! (`crates/larp-recomp/src/tupdate.rs`, GPL-3.0).
//!
//! Promotes animation post-jobs in the frame job builder so they don't stall
//! behind lower-priority background tasks before frame submission.
//! Verified against both the full builder BLAKE3 hash and the 7-byte site hash.
//! Enabled by default on build `1.0.2.1`; set `LARP_ANIM_LPT_PRIO=0` to disable.

const KNOWN_BUILD: &str = "b99f876b74d4a77f";
const LPT_BUILDER: usize = 0x0007_4780;
const LPT_BUILDER_LEN: usize = 1520;
const LPT_BUILDER_HASH: &str = "dea95f17a4b7029b159afcbfa73116a56407a9018d055d640e159ceecbefe6d4";
const LPT_SITE: usize = 0x0007_487b;
const LPT_SITE_LEN: usize = 7;
const LPT_SITE_ORIGINAL: [u8; LPT_SITE_LEN] = [0x45, 0x88, 0xbe, 0x9c, 0x00, 0x00, 0x00];
const LPT_SITE_HASH: &str = "7dbc61e3386fbbf8fe0b0efb5510981f4ab33f685f6a7efb791c21a68c5d808c";
const LPT_STUB_LEN: usize = 32;
const LPT_STUB_BODY: [u8; LPT_STUB_LEN - 5] = [
    0x41, 0x8d, 0x47, 0x01, 0x41, 0x83, 0xff, 0x05, 0x41, 0x0f, 0x47, 0xc7, 0x80, 0x7f, 0x08, 0x02,
    0x41, 0x0f, 0x44, 0xc7, 0x41, 0x88, 0x86, 0x9c, 0x00, 0x00, 0x00,
];
const STUB_PAGE: usize = 4096;

fn enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| v.trim() == "0")
}

/// # Safety
/// The entire image at `base` of length `size` must be readable, and no guest
/// code may execute until this returns.
pub unsafe fn install(blake3_hex: &str, base: usize, size: usize) {
    if !enabled(std::env::var("LARP_ANIM_LPT_PRIO").ok().as_deref()) {
        return;
    }
    if !blake3_hex.to_ascii_lowercase().starts_with(KNOWN_BUILD) || base == 0 {
        return;
    }
    // SAFETY: delegated to caller.
    match unsafe { install_anim_lpt_prio(base, size, LPT_BUILDER_HASH) } {
        Ok(stub) => tracing::info!(
            stub = format_args!("{stub:#x}"),
            "T_update: anim post-job priority promotion active at 0x7487b (LARP_ANIM_LPT_PRIO=0 turns it off)"
        ),
        Err(error) => tracing::warn!(?error, "T_update anim priority promotion unavailable"),
    }
}

#[derive(Debug, PartialEq, Eq)]
enum LptError {
    Short,
    Builder,
    Site,
    NoNearPage,
    Reach,
    Protect,
    Patch { stub: usize, error: String },
}

unsafe fn install_anim_lpt_prio(
    base: usize,
    size: usize,
    builder_hash: &str,
) -> Result<usize, LptError> {
    if size < LPT_BUILDER + LPT_BUILDER_LEN {
        return Err(LptError::Short);
    }
    // SAFETY: the caller guarantees the whole image is readable.
    let builder =
        unsafe { std::slice::from_raw_parts((base + LPT_BUILDER) as *const u8, LPT_BUILDER_LEN) };
    if blake3::hash(builder).to_hex().as_str() != builder_hash {
        return Err(LptError::Builder);
    }
    let site = &builder[LPT_SITE - LPT_BUILDER..][..LPT_SITE_LEN];
    if site != LPT_SITE_ORIGINAL || blake3::hash(site).to_hex().as_str() != LPT_SITE_HASH {
        return Err(LptError::Site);
    }
    // SAFETY: the verified site is mapped title code and no guest code runs.
    unsafe { hook_lpt_site(base + LPT_SITE) }
}

fn rel32(next: usize, to: usize) -> Option<i32> {
    i32::try_from(to as i128 - next as i128).ok()
}

unsafe fn hook_lpt_site(site: usize) -> Result<usize, LptError> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let page = StubPage::near(site).ok_or(LptError::NoNearPage)?;
    let stub = page.0;
    let to_stub = rel32(site + 5, stub).ok_or(LptError::Reach)?;
    let back = rel32(stub + LPT_STUB_LEN, site + LPT_SITE_LEN).ok_or(LptError::Reach)?;
    let mut code = [0u8; LPT_STUB_LEN];
    code[..LPT_STUB_BODY.len()].copy_from_slice(&LPT_STUB_BODY);
    code[LPT_STUB_BODY.len()] = 0xe9;
    code[LPT_STUB_BODY.len() + 1..].copy_from_slice(&back.to_le_bytes());
    let mut old = 0;
    // SAFETY: the guard owns the writable page and nothing jumps into it yet.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), stub as *mut u8, LPT_STUB_LEN);
        if VirtualProtect(stub as *const _, STUB_PAGE, PAGE_EXECUTE_READ, &mut old) == 0 {
            return Err(LptError::Protect);
        }
        FlushInstructionCache(GetCurrentProcess(), stub as *const _, LPT_STUB_LEN);
    }
    let mut jump = [0xe9, 0, 0, 0, 0, 0x66, 0x90];
    jump[1..5].copy_from_slice(&to_stub.to_le_bytes());
    // SAFETY: the caller's mapped site; `patch` verifies the original bytes.
    match unsafe { larp_loader::patch(site, &LPT_SITE_ORIGINAL, &jump) } {
        Ok(()) => Ok(page.keep()),
        Err(error) => Err(LptError::Patch {
            stub,
            error: error.to_string(),
        }),
    }
}

struct StubPage(usize);

impl StubPage {
    fn near(target: usize) -> Option<Self> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        const STEP: usize = 64 * 1024;
        const MAX_DIST: usize = 0x7000_0000;
        let origin = target & !(STEP - 1);
        (STEP..=MAX_DIST)
            .step_by(STEP)
            .flat_map(|d| [origin.checked_sub(d), origin.checked_add(d)])
            .flatten()
            .filter(|&candidate| candidate >= 0x1_0000)
            .find_map(|candidate| {
                // SAFETY: requests a fresh private page and touches no existing mapping.
                let page = unsafe {
                    VirtualAlloc(
                        candidate as *const _,
                        STUB_PAGE,
                        MEM_RESERVE | MEM_COMMIT,
                        PAGE_EXECUTE_READWRITE,
                    )
                };
                (!page.is_null()).then_some(StubPage(page as usize))
            })
    }

    fn keep(self) -> usize {
        let at = self.0;
        std::mem::forget(self);
        at
    }
}

impl Drop for StubPage {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: the guard owns the whole allocation and no title jump reaches it.
        unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn site_hash_and_defaults_match() {
        assert_eq!(blake3::hash(&LPT_SITE_ORIGINAL).to_hex().as_str(), LPT_SITE_HASH);
        assert!(enabled(None));
        assert!(enabled(Some("1")));
        assert!(!enabled(Some("0")));
        assert!(!enabled(Some(" 0 ")));
    }
}
