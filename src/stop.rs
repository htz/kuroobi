//! Stopping a search from outside it: by hand or at a deadline.

#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
#[derive(Clone, Default)]
pub struct StopHandle(std::sync::Arc<std::sync::atomic::AtomicBool>);

#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
impl StopHandle {
    pub fn new() -> StopHandle {
        StopHandle(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
            false,
        )))
    }
    pub fn stop(&self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    pub fn reset(&self) {
        self.0.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    /// Where the flag sits, for a page on shared memory to stop a search the worker running it cannot hear.
    pub fn flag_ptr(&self) -> *const std::sync::atomic::AtomicBool {
        std::sync::Arc::as_ptr(&self.0)
    }
    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Trips `stop` once `at` passes; storing `true` in the returned flag ends the watch.
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub fn watch_deadline(
    at: crate::time::Instant,
    stop: StopHandle,
) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let watching = done.clone();
    std::thread::spawn(move || {
        while !watching.load(std::sync::atomic::Ordering::Relaxed) {
            let now = crate::time::Instant::now();
            if now >= at {
                stop.stop();
                return;
            }
            std::thread::sleep((at - now).min(std::time::Duration::from_millis(20)));
        }
    });
    done
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub use single_thread_stop::{watch_deadline, StopHandle};

/// A browser runs the search on one thread, so nothing beside it can trip a deadline: the stop checks the clock itself.
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod single_thread_stop {
    use crate::time::Instant;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
    use std::sync::{Arc, Mutex};

    /// Checks between clock reads: a JS call each, and a solve asks every `pvs` node.
    const POLLS_PER_READ: u32 = 1024;

    #[derive(Default)]
    struct State {
        stopped: AtomicBool,
        polls: AtomicU32,
        /// The deadline being watched, until its caller sets the flag beside it.
        watch: Mutex<Option<(Instant, Arc<AtomicBool>)>>,
    }

    #[derive(Clone, Default)]
    pub struct StopHandle(Arc<State>);

    impl StopHandle {
        pub fn new() -> StopHandle {
            StopHandle::default()
        }
        pub fn stop(&self) {
            self.0.stopped.store(true, Relaxed);
        }
        pub fn reset(&self) {
            self.0.stopped.store(false, Relaxed);
            *self.0.watch.lock().unwrap() = None;
        }
        pub fn flag_ptr(&self) -> *const AtomicBool {
            &self.0.stopped
        }
        #[inline]
        pub fn is_stopped(&self) -> bool {
            if self.0.stopped.load(Relaxed) {
                return true;
            }
            if !self
                .0
                .polls
                .fetch_add(1, Relaxed)
                .is_multiple_of(POLLS_PER_READ)
            {
                return false;
            }
            let mut watch = self.0.watch.lock().unwrap();
            let Some((at, done)) = watch.as_ref() else {
                return false;
            };
            if done.load(Relaxed) {
                *watch = None;
                return false;
            }
            if Instant::now() < *at {
                return false;
            }
            *watch = None;
            self.0.stopped.store(true, Relaxed);
            true
        }
    }

    /// Trips `stop` once `at` passes; storing `true` in the returned flag ends the watch.
    pub fn watch_deadline(at: Instant, stop: StopHandle) -> Arc<AtomicBool> {
        let done = Arc::new(AtomicBool::new(false));
        *stop.0.watch.lock().unwrap() = Some((at, done.clone()));
        done
    }
}
