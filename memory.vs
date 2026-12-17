// Device memory for results, used again once nothing holds it. New memory has
// to be cleared by the system, which for a large tensor takes longer than most
// kernels: 1.3 ms for 3 MB on an M1, against 0.15 ms to multiply it.

package tensor

import "gpu"
import { Any } from "any"
import { sizeOf, take } from "mem"
import { Deref } from "ops"
import { Mutex, OnceLock } from "sync"

/// A tensor's memory, shared only with the launches in flight that use it.
struct Memory<S: gpu.Plain> {
    // `None` only while it's dropped.
    buffer: Option<gpu.Buffer<S>>
    reuse: bool
}

implement<S: gpu.Plain> Memory<S> {
    /// Memory from outside, which is freed as usual.
    func of(buffer: gpu.Buffer<S>) -> Memory<S> {
        Memory { buffer: Some(buffer), reuse: false }
    }

    /// Memory for `n` elements, holding anything: every one must be written.
    func forResult(dev: &gpu.Device, n: uint) -> gpu.Result<Memory<S>> {
        if let Some(b) = free().lock().take<S>(dev, n) {
            return Ok(Memory { buffer: Some(b), reuse: true })
        }
        let buffer = match dev.zeros<S>(n) {
            Ok(b) => b
            Err(_) => {
                // Make room, and try once more.
                let _ = finishBlocking()
                let old = free().lock().clear()
                drop(old)
                dev.zeros<S>(n)?
            }
        }
        Ok(Memory { buffer: Some(buffer), reuse: true })
    }
}

implement<S: gpu.Plain> Deref for Memory<S> {
    type Target = gpu.Buffer<S>
    func deref(&self) -> &gpu.Buffer<S> {
        self.buffer.asRef().unwrap()
    }
}

implement<S: gpu.Plain> Drop for Memory<S> {
    func drop(&mut self) {
        if self.reuse {
            if let Some(b) = self.buffer.take() {
                // Frees outside the lock what no longer fits.
                let old = free().lock().put(b)
                drop(old)
            }
        }
    }
}

/// A buffer nothing holds: an `Option<gpu.Buffer<S>>`, for some `S`.
struct Free {
    buffer: Box<dyn Any>
    len: uint
    bytes: uint
}

/// Oldest first.
struct Pool {
    buffers: Vec<Free>
    bytes: uint
}

// A `gpu.Buffer` is `Send`.
unsafe implement Send for Pool {}

/// The most memory kept for later, and the most buffers.
const maxFreeBytes: uint = 256 * 1024 * 1024
const maxFree: uint = 128

static FREE: OnceLock<Mutex<Pool>> = OnceLock.new()

func free() -> &static Mutex<Pool> {
    FREE.getOrInit(func() { Mutex.new(Pool { buffers: Vec.new(), bytes: 0 }) })
}

implement Pool {
    /// A buffer of exactly `n` elements on `dev`, if there is one.
    func take<S: gpu.Plain>(&mut self, dev: &gpu.Device, n: uint) -> Option<gpu.Buffer<S>> {
        for i in 0..self.buffers.len() {
            let f = &mut self.buffers[i]
            if f.len != n {
                continue
            }
            if let Some(slot) = f.buffer.downcastMut<Option<gpu.Buffer<S>>>() {
                let here = slot.asRef().isSomeAnd(func(b) { sameAs(b.device(), dev) })
                if here {
                    let b = slot.take()
                    self.bytes -= f.bytes
                    self.buffers.remove(i)
                    return b
                }
            }
        }
        None
    }

    /// Keeps `b`, and returns those that it leaves no room for.
    func put<S: gpu.Plain>(&mut self, b: gpu.Buffer<S>) -> Vec<Free> {
        let (len, bytes) = (b.len(), b.len() * sizeOf<S>())
        self.bytes += bytes
        self.buffers.push(Free { buffer: Box.new(Some(b)) as Box<dyn Any>, len, bytes })
        var old: Vec<Free> = Vec.new()
        while self.bytes > maxFreeBytes || self.buffers.len() > maxFree {
            let f = self.buffers.remove(0)
            self.bytes -= f.bytes
            old.push(f)
        }
        old
    }

    func clear(&mut self) -> Vec<Free> {
        self.bytes = 0
        take(&mut self.buffers)
    }
}

/// Whether both are the same device, as far as a program can tell.
func sameAs(a: &gpu.Device, b: &gpu.Device) -> bool {
    a.backend() == b.backend() && a.name() == b.name()
}
