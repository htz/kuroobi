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
    pub(crate) fn new(len: usize) -> ZeroedTable<T> {
        let bytes = std::mem::size_of::<T>()
            .checked_mul(len)
            .expect("table size overflow");
        assert!(bytes > 0, "empty table");
        ZeroedTable {
            ptr: map(bytes, std::mem::align_of::<T>()),
            len,
        }
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<T>() * self.len
    }
}

#[cfg(unix)]
fn map<T>(bytes: usize, align: usize) -> std::ptr::NonNull<T> {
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
    assert!(p != libc::MAP_FAILED, "table allocation failed");
    std::ptr::NonNull::new(p.cast()).expect("mapped")
}

#[cfg(not(unix))]
fn map<T>(bytes: usize, align: usize) -> std::ptr::NonNull<T> {
    let layout = std::alloc::Layout::from_size_align(bytes, align).expect("table layout");
    std::ptr::NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) }.cast())
        .expect("table allocation failed")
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
