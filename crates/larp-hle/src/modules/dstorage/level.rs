//! A storage worker's priority, and the least it has while it holds a lock the
//! title or the frame waits for.
//!
//! Adapted from Suspect v2.4.0 (`engine/crates/suspect-hle/src/modules/dstorage/level.rs`, GPL-3.0-or-later).
//!
//! A read runs below the title's threads. That is meant for its file read and
//! its decoding. Around them the worker takes locks that others wait for:
//! - the scheduler's, as it wakes, takes a read and ends it. The title's threads
//!   take it to queue reads and to submit them, and its streaming allocator to
//!   ask whether a read still writes a block, with the allocator's own lock held;
//! - as a read into title memory is told (`larp_gpu::kernel_write_begins`,
//!   `kernel_wrote`), the write watch's and the texture registry's. Each view of
//!   a texture the title copies, and each submission, takes those.
//!
//! A worker below normal that a busy processor put off its core there held them
//! until nothing else wanted the core, and the frame waited behind a thread of
//! the lowest rank.
//!
//! So it has the title's priority at least ([`holding`]) except between taking a
//! read and having it: it waits for work so, goes down once it has a read and has
//! let go of the scheduler, and comes up again before the first lock after. The
//! telling of a read into title memory, in between, is lifted by itself
//! ([`with_the_title`]).

use std::cell::Cell;
use std::sync::OnceLock;

use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL};

thread_local! {
    /// The priority this thread gave itself last ([`set_worker_priority`]): a
    /// worker's. Normal for any other thread, which is never lowered here. Plain
    /// data, with no destructor.
    static OWN: Cell<i32> = const { Cell::new(THREAD_PRIORITY_NORMAL) };
}

fn on_wine() -> bool {
    static WINE: OnceLock<bool> = OnceLock::new();
    *WINE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: `ntdll.dll` is always loaded in a Windows process.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

/// Sets the calling worker's priority; whether the system did.
pub(super) fn set_worker_priority(priority: i32, burst: bool) -> bool {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    // SAFETY: the pseudo-handle refers to this worker.
    if unsafe { SetThreadPriority(GetCurrentThread(), priority) } == 0 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(priority, burst, %error, "dstorage: setting worker priority failed");
        false
    } else {
        OWN.set(priority);
        true
    }
}

/// The least a worker has while it holds a lock others wait for, and while it
/// waits for work, as it wakes with the scheduler's: normal. Under Wine, where each
/// change of a priority is a call to its server, below normal, as its reads have it:
/// nothing is raised there.
pub(super) fn holding() -> i32 {
    if on_wine() {
        THREAD_PRIORITY_BELOW_NORMAL
    } else {
        THREAD_PRIORITY_NORMAL
    }
}

/// The calling worker has [`holding`] at least while this lives; dropped, it has
/// again what it had. Nothing for one that has it or more, which stays there, nor
/// for a thread that is no worker.
struct Raised(Option<i32>);

impl Raised {
    fn new(least: i32) -> Raised {
        let own = OWN.get();
        Raised((own < least && set_worker_priority(least, false)).then_some(own))
    }
}

impl Drop for Raised {
    fn drop(&mut self) {
        if let Some(own) = self.0 {
            let _ = set_worker_priority(own, false);
        }
    }
}

/// Runs `f`, which takes locks the frame waits for, at the title's priority at
/// least. The worker goes back to its own once `f` is over, however it ends:
/// with the locks of `f`, and all it was given, let go. Two calls of the system,
/// under a microsecond, for a worker below normal; none for another.
pub(super) fn with_the_title<R>(f: impl FnOnce() -> R) -> R {
    let _raised = Raised::new(holding());
    #[cfg(test)]
    tests::HELD_AT.set(Some(tests::priority()));
    f()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use windows_sys::Win32::System::Threading::THREAD_PRIORITY_ABOVE_NORMAL;

    thread_local! {
        /// The system's word on this thread's priority in the last [`with_the_title`].
        pub(in super::super) static HELD_AT: Cell<Option<i32>> = const { Cell::new(None) };
    }

    /// The calling thread's priority, as the system has it.
    pub(in super::super) fn priority() -> i32 {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
        // SAFETY: the pseudo-handle is the calling thread's.
        unsafe { GetThreadPriority(GetCurrentThread()) }
    }

    /// Runs `f` on a worker of `own` priority: a thread of its own.
    pub(in super::super) fn as_worker(own: i32, f: impl FnOnce() + Send) {
        std::thread::scope(|s| {
            s.spawn(|| {
                assert!(set_worker_priority(own, false));
                f();
            })
            .join()
            .unwrap();
        });
    }

    #[test]
    fn a_worker_below_the_title_is_level_with_it_while_it_holds_its_locks() {
        as_worker(THREAD_PRIORITY_BELOW_NORMAL, || {
            assert_eq!(with_the_title(priority), holding());
            assert_eq!(priority(), THREAD_PRIORITY_BELOW_NORMAL);
            // Nested: restored only at the end of the outer guard.
            assert_eq!(
                with_the_title(|| [with_the_title(priority), priority()]),
                [holding(); 2]
            );
            assert_eq!(priority(), THREAD_PRIORITY_BELOW_NORMAL);
        });
    }

    #[test]
    fn one_level_with_the_title_or_above_it_keeps_its_priority() {
        for own in [THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_ABOVE_NORMAL] {
            as_worker(own, || {
                assert_eq!(with_the_title(priority), own);
                assert_eq!(priority(), own);
            });
        }
    }

    #[test]
    fn a_thread_that_is_no_worker_is_left_as_it_is() {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        std::thread::spawn(|| {
            // Lowered outside `set_worker_priority`: not one of our workers.
            // SAFETY: the pseudo-handle is the calling thread's.
            assert_ne!(unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) }, 0);
            assert_eq!(with_the_title(priority), THREAD_PRIORITY_BELOW_NORMAL);
            assert_eq!(priority(), THREAD_PRIORITY_BELOW_NORMAL);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn a_worker_goes_down_once_all_is_let_go_a_panic_included() {
        struct Lock<'a>(&'a Cell<Option<i32>>);
        impl Drop for Lock<'_> {
            fn drop(&mut self) {
                self.0.set(Some(priority()));
            }
        }
        as_worker(THREAD_PRIORITY_BELOW_NORMAL, || {
            let let_go_at = Cell::new(None);
            let given = Lock(&let_go_at);
            assert_eq!(
                with_the_title(move || {
                    let _held = given;
                    Err::<(), _>(7)
                }),
                Err(7)
            );
            assert_eq!(
                (let_go_at.take(), priority()),
                (Some(holding()), THREAD_PRIORITY_BELOW_NORMAL)
            );
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                with_the_title(|| {
                    let _held = Lock(&let_go_at);
                    panic!("expected panic in priority guard test");
                })
            }));
            assert!(panicked.is_err());
            assert_eq!(
                (let_go_at.take(), priority()),
                (Some(holding()), THREAD_PRIORITY_BELOW_NORMAL)
            );
        });
    }
}
