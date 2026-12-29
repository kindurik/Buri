// Adapted from PengVIn 0.3.3 (`crates/pengvin-game/src/entity_components.rs`, GPL-3.0-or-later).

//! Pure inline x86-64 null-component guards for retail build `1.0.2.1`.
//!
//! Guards three entity-component dereferences (`+0x69_af23` inactive component test,
//! `+0x44f_41a4` ped writhing state, `+0x8_f25b` inherited opacity source) against null
//! pointers with zero Rust detour calls.

use larp_loader::{absolute_jump, call_stub, jump_stub};

const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

struct Site {
    at: usize,
    what: &'static str,
    bytes: &'static [u8],
}

const INACTIVE: Site = Site {
    at: 0x69_af23,
    what: "entity inactive component test",
    bytes: &[0xF6, 0x40, 0x20, 0x01, 0x0F, 0x94, 0xC0],
};
const WRITHE: Site = Site {
    at: 0x44f_41a4,
    what: "ped writhing state",
    bytes: &[0x8A, 0x80, 0x5D, 0x0E, 0x00, 0x00, 0x24, 0x40, 0xC0, 0xE8, 0x06],
};
const INHERIT: Site = Site {
    at: 0x8_f25b,
    what: "entity inherited opacity source",
    bytes: &[
        0x45, 0x84, 0xFF, 0x4C, 0x8D, 0xAF, 0xC4, 0x00, 0x00, 0x00, 0x4C, 0x0F, 0x44, 0xE3, 0x49,
        0x8B, 0x44, 0x24, 0x28,
    ],
};
const LOCAL: Site = Site {
    at: 0x8_f2cd,
    what: "entity update without inherited opacity",
    bytes: &[0x48, 0x85, 0xF6, 0x0F, 0x84, 0xEC, 0x00, 0x00, 0x00],
};

fn component_test(site: &Site, read_len: u8) -> Vec<u8> {
    // test rax, rax; je +read_len (skips dereference, leaving ZF=1 / al=0); <site.bytes>; ret
    let mut code = vec![0x48, 0x85, 0xC0, 0x74, read_len];
    code.extend_from_slice(site.bytes);
    code.push(0xC3);
    code
}

fn opacity_stub(base: usize) -> Vec<u8> {
    let (test, rest) = INHERIT.bytes.split_at(3);
    let (destination, source) = rest.split_at(7);
    let local = absolute_jump(base.wrapping_add(LOCAL.at));
    let mut code = test.to_vec();
    code.extend_from_slice(source);
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x75, local.len() as u8]);
    code.extend_from_slice(&local);
    code.extend_from_slice(destination);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(INHERIT.at + INHERIT.bytes.len())));
    code
}

/// # Safety
/// `base..base + size` is mapped.
unsafe fn matches_site(base: usize, size: usize, site: &Site) -> bool {
    site.at.checked_add(site.bytes.len()).is_some_and(|end| end <= size)
        // SAFETY: verified within `base..base + size`.
        && unsafe { std::slice::from_raw_parts(base.wrapping_add(site.at) as *const u8, site.bytes.len()) } == site.bytes
}

/// # Safety
/// `base..base + size` must map the retail title image identified by `hash`, stay mapped
/// for the lifetime of the process, and no title thread may be executing yet.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    if hash != BUILD {
        return;
    }
    let mut placed = 0u32;
    for (site, read_len) in [(&INACTIVE, 4u8), (&WRITHE, 6u8)] {
        // SAFETY: caller's contract.
        if !unsafe { matches_site(base, size, site) } {
            tracing::warn!(what = site.what, "entity components: bytes differ, skipped");
            continue;
        }
        let code = component_test(site, read_len);
        // SAFETY: exact retail instructions verified above.
        match unsafe { call_stub(base.wrapping_add(site.at), site.bytes, &code) } {
            Ok(()) => placed += 1,
            Err(error) => tracing::warn!(?error, what = site.what, "entity components: call_stub failed"),
        }
    }
    // SAFETY: caller's contract.
    if unsafe { matches_site(base, size, &INHERIT) && matches_site(base, size, &LOCAL) } {
        let stub = opacity_stub(base);
        // SAFETY: exact retail instructions verified above.
        match unsafe { jump_stub(base.wrapping_add(INHERIT.at), INHERIT.bytes, &stub) } {
            Ok(()) => placed += 1,
            Err(error) => tracing::warn!(?error, "entity components: opacity jump_stub failed"),
        }
    } else {
        tracing::warn!("entity components: opacity anchor bytes differ, skipped");
    }
    if placed > 0 {
        tracing::info!(placed, "entity components: null-component guards placed");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_stubs_fit_slot_and_skip_exact_deref() {
        let inactive = component_test(&INACTIVE, 4);
        assert_eq!(inactive.len(), 13);
        assert!(inactive.len() <= 48);
        // `je +4` skips `test byte ptr [rax+0x20], 1` (4 bytes) and lands on `sete al` (`0F 94 C0`).
        assert_eq!(&inactive[5 + 4..5 + 7], &[0x0F, 0x94, 0xC0]);

        let writhe = component_test(&WRITHE, 6);
        assert_eq!(writhe.len(), 17);
        assert!(writhe.len() <= 48);
        // `je +6` skips `mov al, [rax+0xe5d]` (6 bytes) and lands on `and al, 0x40; shr al, 6`.
        assert_eq!(&writhe[5 + 6..5 + 11], &[0x24, 0x40, 0xC0, 0xE8, 0x06]);
    }

    #[test]
    fn opacity_stub_branches_over_local_jump() {
        let base = 0x1_4000_0000usize;
        let stub = opacity_stub(base);
        // 3 (`test r15b, r15b`) + 9 (`source`) + 5 (`test rax, rax; jne +14`) = 17
        assert_eq!(&stub[17..31], &absolute_jump(base + LOCAL.at));
        assert_eq!(&stub[31..38], &INHERIT.bytes[3..10]);
        assert_eq!(&stub[38..52], &absolute_jump(base + INHERIT.at + INHERIT.bytes.len()));
    }
}
