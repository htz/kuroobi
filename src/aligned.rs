//! Weight tables laid out for the kernels that read them.

/// A weight table that starts `A` bytes aligned, so its rows cross no line boundary they do not have to.
pub(crate) struct Aligned<T, const A: usize = 64> {
    buf: Vec<T>,
    at: usize,
}

impl<T: Copy + Default, const A: usize> Aligned<T, A> {
    pub(crate) fn new(len: usize) -> Self {
        let mut buf = vec![T::default(); len + A / size_of::<T>()];
        let at = buf.as_ptr().align_offset(A);
        buf.truncate(at + len);
        Aligned { buf, at }
    }
}

impl<T: Copy + Default, const A: usize> Default for Aligned<T, A> {
    fn default() -> Self {
        Aligned::new(0)
    }
}

impl<T: Copy + Default, const A: usize> FromIterator<T> for Aligned<T, A> {
    fn from_iter<I: IntoIterator<Item = T>>(it: I) -> Self {
        let v: Vec<T> = it.into_iter().collect();
        let mut out = Aligned::new(v.len());
        out.copy_from_slice(&v);
        out
    }
}

impl<T, const A: usize> std::ops::Deref for Aligned<T, A> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        unsafe { self.buf.get_unchecked(self.at..) }
    }
}

impl<T, const A: usize> std::ops::DerefMut for Aligned<T, A> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.buf[self.at..]
    }
}
