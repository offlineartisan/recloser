use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering::Relaxed};

/// Records successful and failed calls, calculates failure rate.
/// A `true` value in the ring represents a call that failed.
/// Therefore the failure rate is the ratio: card/len.
///
/// Lock-free: each call claims a slot with `fetch_add` on `index`, swaps its result in,
/// and adjusts `card` by the difference. `card` updates are totally ordered, so concurrent
/// calls on different slots see the same rates as if they had recorded one at a time in
/// that order, as with a lock. Once calls complete, `card` is exactly the number of
/// failures in the ring.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct RingBuffer {
    len: usize,
    ring: Box<[AtomicBool]>,
    /// Number of failures in the ring. Signed because, with concurrent calls on the same
    /// slot, the decrement of one call can land before the increment of another one.
    card: AtomicIsize,
    /// Separates the hot `index` atomic onto a distinct 64-byte cache line from
    /// read-only metadata (`len`, `ring`) and `card`, eliminating false sharing
    /// without raising `RingBuffer` alignment above 8 bytes.
    _pad: [u8; 56],
    /// Number of calls recorded, the next slot is `index % len`.
    index: AtomicUsize,
}

impl RingBuffer {
    pub(crate) fn new(len: usize) -> Self {
        let mut buf = Vec::with_capacity(len);

        for _ in 0..len {
            buf.push(AtomicBool::new(false));
        }

        RingBuffer {
            len,
            ring: buf.into_boxed_slice(),
            card: AtomicIsize::new(0),
            _pad: [0; 56],
            index: AtomicUsize::new(0),
        }
    }

    /// Computes `i % self.len`, using a fast path while filling (`i < len`) and a
    /// single-cycle bitmask when `len` is a power of two.
    #[inline]
    fn slot_index(&self, i: usize) -> Option<usize> {
        if i < self.len {
            Some(i)
        } else if self.len.is_power_of_two() {
            Some(i & self.len.wrapping_sub(1))
        } else {
            i.checked_rem(self.len)
        }
    }

    /// Records a call result (`true` for a failure) and returns the failure rate, or `-1.0`
    /// for the first `len` calls, while the ring is filling.
    pub(crate) fn set_current(&self, val_new: bool) -> f32 {
        // Wraps around at `usize::MAX` (never reached on 64-bit targets). Then, for one lap,
        // the slot order jumps and the first `len` calls report filling again, both harmless.
        let i = self.index.fetch_add(1, Relaxed);
        let Some(slot) = self.slot_index(i).and_then(|idx| self.ring.get(idx)) else {
            // Unreachable: `len > 0` is checked by `RecloserBuilder::build`.
            return -1.0;
        };

        // Most calls write the value already in the slot, skip the write then. If another
        // call changes the slot meanwhile, its result takes the place of this one, and `card`
        // stays consistent with the ring.
        let val_old = if slot.load(Relaxed) == val_new {
            val_new
        } else {
            slot.swap(val_new, Relaxed)
        };
        let card = match (val_old, val_new) {
            (false, true) => self.card.fetch_add(1, Relaxed).wrapping_add(1),
            (true, false) => self.card.fetch_sub(1, Relaxed).wrapping_sub(1),
            _ => {
                if i < self.len {
                    return -1.0;
                }
                self.card.load(Relaxed)
            }
        };

        // `fetch_add` hands out each index once, so exactly `len` calls fill the ring, even
        // when concurrent.
        if i < self.len {
            return -1.0;
        }

        self.rate(card)
    }

    /// Failure rate for `card` failures, clamped to `[0, 1]` as concurrent calls can make
    /// `card` briefly go out of `[0, len]`.
    fn rate(&self, card: isize) -> f32 {
        let card = usize::try_from(card).unwrap_or(0).min(self.len);
        #[expect(
            clippy::as_conversions,
            reason = "no lossless usize to f32 conversion, precision loss is fine for a ratio"
        )]
        let rate = card as f32 / self.len as f32;
        rate
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};
    use std::thread;

    use super::*;

    /// Runs `f` on `num_threads` threads started at the same time.
    fn run_concurrently<T: Send + 'static>(
        num_threads: usize,
        f: impl Fn() -> T + Send + Sync + 'static,
    ) -> Vec<T> {
        let barrier = Arc::new(Barrier::new(num_threads));
        let f = Arc::new(f);
        let handles: Vec<_> = (0..num_threads)
            .map(|_| {
                let barrier = barrier.clone();
                let f = f.clone();
                thread::spawn(move || {
                    barrier.wait();
                    f()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    }

    #[test]
    fn ring_buffer_correctness() {
        let num_threads = 8;
        let rb_len = 7;
        let loop_len = 1000;

        let rb = Arc::new(RingBuffer::new(rb_len));

        let rb_ = rb.clone();
        run_concurrently(num_threads, move || {
            for _ in 0..loop_len {
                rb_.set_current(true);
                rb_.set_current(false);
                rb_.set_current(true);
            }
        });

        let failures = rb.ring.iter().filter(|b| b.load(Relaxed)).count();
        assert_eq!(rb.card.load(Relaxed), isize::try_from(failures).unwrap());
        assert_eq!(num_threads * loop_len * 3, rb.index.load(Relaxed));
    }

    #[test]
    fn slot_index_exact() {
        let rb0 = RingBuffer::new(0);
        assert_eq!(rb0.slot_index(42), None);

        for len in [1usize, 2, 3, 4, 5, 7, 8, 10, 16, 64, 100, 128, 200] {
            let rb = RingBuffer::new(len);
            for i in [
                0usize,
                1,
                len.saturating_sub(1),
                len,
                len.saturating_add(1),
                len.saturating_mul(3).saturating_add(len / 2),
                usize::MAX - 1,
                usize::MAX,
            ] {
                assert_eq!(rb.slot_index(i), i.checked_rem(len), "i={i}, len={len}");
            }
        }
    }

    #[test]
    fn ring_buffer_rate() {
        let rb = RingBuffer::new(4);

        // Filling: no rate for the first `len` calls
        assert_eq!(rb.set_current(true), -1.0);
        assert_eq!(rb.set_current(false), -1.0);
        assert_eq!(rb.set_current(false), -1.0);
        assert_eq!(rb.set_current(false), -1.0);

        // Full: each call replaces the oldest one
        assert_eq!(rb.set_current(false), 0.0); // replaces a failure
        assert_eq!(rb.set_current(true), 0.25); // replaces a success
        assert_eq!(rb.set_current(true), 0.5);
        assert_eq!(rb.set_current(true), 0.75);
        assert_eq!(rb.set_current(true), 1.0);
    }

    #[test]
    fn ring_buffer_filling_concurrent() {
        let num_threads = 8;
        let rb_len = 100;
        let loop_len = 1000;

        let rb = Arc::new(RingBuffer::new(rb_len));

        let rb_ = rb.clone();
        let filling_calls: usize = run_concurrently(num_threads, move || {
            (0..loop_len)
                .filter(|_| rb_.set_current(false) < 0.0)
                .count()
        })
        .into_iter()
        .sum();

        assert_eq!(filling_calls, rb_len);
    }
}
