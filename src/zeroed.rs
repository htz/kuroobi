//! Large tables of all-zero entries that take memory only as they are written.
//!
//! `alloc_zeroed` writes the zeros itself for an alignment above 16 bytes (the tables' buckets are
//! 32 and 64), which makes every page of a multi-gigabyte table resident the moment it is made.
//! Fresh anonymous pages from the OS are zero already and are mapped only on their first write.

/// `len` entries of `T`, all zero bytes, which must be a valid `T`.
pub(crate) struct ZeroedTable<T> {
    ptr: std::ptr::NonNull<T>,
    len: usize,
}

// The table owns its entries as a `Vec` would.
unsafe impl<T: Send> Send for ZeroedTable<T> {}
unsafe impl<T: Sync> Sync for ZeroedTable<T> {}

impl<T> ZeroedTable<T> {
    /// `len` entries, halved until the OS grants them: Windows refuses a table over what memory is left.
    pub(crate) fn new(mut len: usize) -> ZeroedTable<T> {
        assert!(len > 0 && std::mem::size_of::<T>() > 0, "empty table");
        loop {
            let ptr = std::mem::size_of::<T>()
                .checked_mul(len)
                .and_then(|bytes| map(bytes, std::mem::align_of::<T>()));
            if let Some(ptr) = ptr {
                return ZeroedTable { ptr, len };
            }
            assert!(len > 1, "table allocation failed");
            len /= 2;
        }
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<T>() * self.len
    }
}

#[cfg(unix)]
fn map<T>(bytes: usize, align: usize) -> Option<std::ptr::NonNull<T>> {
    assert!(align <= 4096, "a page is the widest alignment mapped");
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return None;
    }
    std::ptr::NonNull::new(p.cast())
}

#[cfg(not(unix))]
fn map<T>(bytes: usize, align: usize) -> Option<std::ptr::NonNull<T>> {
    let layout = std::alloc::Layout::from_size_align(bytes, align).ok()?;
    // LLVM may drop an allocation it sees through, and then takes it to have succeeded.
    let p = std::hint::black_box(unsafe { std::alloc::alloc_zeroed(layout) });
    std::ptr::NonNull::new(p.cast())
}

impl<T> Drop for ZeroedTable<T> {
    fn drop(&mut self) {
        unsafe {
            std::ptr::drop_in_place(std::ptr::slice_from_raw_parts_mut(
                self.ptr.as_ptr(),
                self.len,
            ));
            #[cfg(unix)]
            libc::munmap(self.ptr.as_ptr().cast(), self.bytes());
            #[cfg(not(unix))]
            std::alloc::dealloc(
                self.ptr.as_ptr().cast(),
                std::alloc::Layout::from_size_align_unchecked(
                    self.bytes(),
                    std::mem::align_of::<T>(),
                ),
            );
        }
    }
}

impl<T> std::ops::Deref for ZeroedTable<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> std::ops::DerefMut for ZeroedTable<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_table_too_big_for_the_machine_is_halved_until_it_fits() {
        let t = super::ZeroedTable::<u64>::new(1 << 58);
        assert!(t.len() < 1 << 58 && t.len().is_power_of_two());
        assert_eq!((t[0], t[t.len() - 1]), (0, 0));
    }
}
