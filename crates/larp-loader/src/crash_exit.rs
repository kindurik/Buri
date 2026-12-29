//! The end of a crash: the process ends, whatever else is stuck
//! (`LARP_CRASH_EXIT_S`, 15 s unless set; `0`: left to the title's filter
//! and Windows, as before).
//!
//! Adapted from Suspect v2.4.0 (`engine/crates/suspect-loader/src/crash_exit.rs`, after DropItLikeItsHot, GPL-3.0-or-later).

use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS;
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId, TerminateProcess};

use crate::crash::{EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH};

/// Seconds the title's filter gets when `LARP_CRASH_EXIT_S` does not say.
const DEFAULT_GRACE_S: u32 = 15;

/// Extra time allowed for writing the crash report and flushing the logger.
const REPORT_LIMIT: Duration = Duration::from_secs(5);

/// An unhandled-exception filter, as the title registers its own.
pub type TitleFilter = unsafe extern "system" fn(*const EXCEPTION_POINTERS) -> i32;

struct Due {
    at: Instant,
    code: u32,
    last_words: Option<(File, String)>,
}

static DUE: Mutex<Option<Due>> = Mutex::new(None);
static CHANGED: Condvar = Condvar::new();
/// The thread whose crash ends the process: the first one. 0: none.
static CRASHED: AtomicU32 = AtomicU32::new(0);
/// Set by [`start`]. `None`: the switch is off, or the thread did not start.
static GRACE: OnceLock<Option<Duration>> = OnceLock::new();

/// `LARP_CRASH_EXIT_S`: whole seconds, at most 600; 0 is off.
fn grace_from(value: Option<&str>) -> u32 {
    value.and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_GRACE_S).min(600)
}

/// Starts the thread that ends the process; before any title code runs.
pub(crate) fn start() {
    GRACE.get_or_init(|| {
        let seconds = grace_from(std::env::var("LARP_CRASH_EXIT_S").ok().as_deref());
        if seconds == 0 {
            return None;
        }
        let started = std::thread::Builder::new()
            .name("larp-crash-exit".into())
            .stack_size(128 << 10)
            .spawn(watch);
        started.is_ok().then_some(Duration::from_secs(seconds.into()))
    });
}

fn due() -> MutexGuard<'static, Option<Due>> {
    DUE.lock().unwrap_or_else(|e| e.into_inner())
}

fn watch() {
    let mut now_due = due();
    loop {
        let left = now_due.as_ref().map(|end| end.at.saturating_duration_since(Instant::now()));
        now_due = match left {
            None => CHANGED.wait(now_due).unwrap_or_else(|e| e.into_inner()),
            Some(left) if left.is_zero() => break,
            Some(left) => CHANGED.wait_timeout(now_due, left).unwrap_or_else(|e| e.into_inner()).0,
        };
    }
    let Some(end) = now_due.as_mut() else { return };
    if let Some((log, line)) = &mut end.last_words {
        let _ = log.write_all(line.as_bytes());
    }
    terminate(end.code)
}

fn terminate(code: u32) -> ! {
    // SAFETY: our own process.
    unsafe { TerminateProcess(GetCurrentProcess(), code) };
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

fn end_after(limit: Duration, code: u32, what: &str) {
    let at = Instant::now() + limit;
    due().get_or_insert(Due { at, code, last_words: None }).at = at;
    CHANGED.notify_all();
    let line = format!(
        "  {what} did not end within {} s: the process was ended (LARP_CRASH_EXIT_S)\n",
        limit.as_secs()
    );
    let words = crate::crash::crash_log().map(|log| (log, line));
    let old = due().as_mut().map(|end| std::mem::replace(&mut end.last_words, words));
    drop(old);
}

fn take_back() {
    let taken = due().take();
    CHANGED.notify_all();
    drop(taken);
    CRASHED.store(0, Ordering::SeqCst);
}

unsafe fn code_of(info: *const EXCEPTION_POINTERS) -> u32 {
    // SAFETY: as the caller says; a null record has no code.
    unsafe { info.as_ref().and_then(|i| i.ExceptionRecord.as_ref()) }
        .map_or(1, |record| record.ExceptionCode as u32)
        .max(1)
}

/// What an unhandled-exception filter does: reports the crash
/// ([`crate::report_unhandled`]), lets the title's own filter run for a limited
/// time, and ends the process. It returns only when that filter takes the
/// exception back, or with the switch off (then with the filter's answer).
///
/// # Safety
/// `info` comes from the system, for an exception being dispatched on this
/// thread; `title` is the filter the title registered.
pub unsafe fn end_unhandled(info: *const EXCEPTION_POINTERS, title: Option<TitleFilter>) -> i32 {
    let grace = GRACE.get().copied().flatten();
    // SAFETY: a plain query.
    let thread = unsafe { GetCurrentThreadId() };
    let claim = || CRASHED.compare_exchange(0, thread, Ordering::SeqCst, Ordering::SeqCst);
    let first = grace.is_some().then(claim);
    let nested = first == Some(Err(thread));
    // SAFETY: forwarded from the caller.
    let code = unsafe { code_of(info) };
    if let (Some(grace), Some(Ok(_))) = (grace, first) {
        end_after(grace + REPORT_LIMIT, code, "the crash report");
    }
    // SAFETY: forwarded from the caller.
    unsafe { crate::report_unhandled(info) };
    larp_core::logging::flush();
    if grace.is_some() && !nested && first != Some(Ok(0)) {
        while claim().is_err() {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    if let Some(grace) = grace.filter(|_| !nested) {
        end_after(grace, code, "the title's own crash handler");
    }
    // SAFETY: the title registered it for exceptions such as this one.
    let answer = title.map_or(EXCEPTION_CONTINUE_SEARCH, |title| unsafe { title(info) });
    if grace.is_none() {
        return answer;
    }
    if answer == EXCEPTION_CONTINUE_EXECUTION {
        if !nested {
            take_back();
        }
        return answer;
    }
    larp_core::logging::flush();
    terminate(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_time_is_whole_seconds_and_fifteen_unless_it_says() {
        for (value, seconds) in [
            (None, 15),
            (Some(""), 15),
            (Some("soon"), 15),
            (Some("-1"), 15),
            (Some("0"), 0),
            (Some(" 4 "), 4),
            (Some("9999"), 600),
        ] {
            assert_eq!(grace_from(value), seconds, "{value:?}");
        }
    }

    #[test]
    fn the_code_is_the_exceptions_and_never_that_of_a_good_end() {
        use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD;
        // SAFETY: plain data for which all zeros is a value.
        let mut record: EXCEPTION_RECORD = unsafe { std::mem::zeroed() };
        let pointers = EXCEPTION_POINTERS { ExceptionRecord: &mut record, ContextRecord: std::ptr::null_mut() };
        // SAFETY: null, or a record that lives here.
        unsafe {
            assert_eq!(code_of(std::ptr::null()), 1);
            assert_eq!(code_of(&pointers), 1);
            (*pointers.ExceptionRecord).ExceptionCode = 0xC000_0005_u32 as i32;
            assert_eq!(code_of(&pointers), 0xC000_0005);
        }
    }
}
