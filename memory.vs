// Device memory for results, used again once nothing holds it. New memory has
// to be cleared by the system, which for a large tensor takes longer than most
// kernels: 1.3 ms for 3 MB on an M1, against 0.15 ms to multiply it.

package tensor

import "gpu"
import "thread"
import { Any } from "any"
import { sizeOf, take } from "mem"
import { Deref } from "ops"
import { Mutex, OnceLock } from "sync"

/// A tensor's memory, shared only with the launches in flight that use it.
struct Memory<S: gpu.Plain> {
    // `None` only while it's dropped.
    buffer: Option<gpu.Buffer<S>>
    reuse: bool
    fromCapture: bool
}

implement<S: gpu.Plain> Memory<S> {
    /// Memory from outside, which is freed as usual.
    func of(buffer: gpu.Buffer<S>) -> Memory<S> {
        Memory { buffer: Some(buffer), reuse: false, fromCapture: false }
    }

    /// Memory for `n` elements, holding anything: every one must be written.
    func forResult(dev: &gpu.Device, n: uint) -> gpu.Result<Memory<S>> {
        let curTid = thread.current().id()
        {
            var cg = capturePool().lock()
            if let Some((tid, p)) = &mut *cg {
                if *tid == curTid {
                    if let Some(b) = p.take<S>(dev, n) {
                        return Ok(Memory { buffer: Some(b), reuse: true, fromCapture: true })
                    }
                    let b = dev.zeros<S>(n)?
                    return Ok(Memory { buffer: Some(b), reuse: true, fromCapture: true })
                }
            }
        }
        if let Some(b) = free().lock().take<S>(dev, n) {
            return Ok(Memory { buffer: Some(b), reuse: true, fromCapture: false })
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
        Ok(Memory { buffer: Some(buffer), reuse: true, fromCapture: false })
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
                if self.fromCapture {
                    let curTid = thread.current().id()
                    var cg = capturePool().lock()
                    if let Some((tid, p)) = &mut *cg {
                        if *tid == curTid {
                            let old = p.put(b)
                            drop(old)
                            return
                        }
                    }
                    // Capture pool already detached: drop buffer directly without polluting global pool.
                    drop(b)
                    return
                }
                // Frees outside the lock what no longer fits.
                let old = free().lock().put(b)
                drop(old)
            }
        }
    }
}

/// Exclusively owned scratch buffers kept alive for a captured GPU command graph.
public struct CaptureMemory {
    pool: Pool
}

unsafe implement Send for CaptureMemory {}

static CAPTURE_POOL: OnceLock<Mutex<Option<(thread.ThreadId, Pool)>>> = OnceLock.new()

func capturePool() -> &static Mutex<Option<(thread.ThreadId, Pool)>> {
    CAPTURE_POOL.getOrInit(func() { Mutex.new(None) })
}

/// Creates an empty scratch-buffer pool for GPU graph warmup/capture.
public func newCaptureMemory() -> CaptureMemory {
    CaptureMemory { pool: Pool { buffers: Vec.new(), bytes: 0 } }
}

/// Routes intermediate result allocations on the calling thread to `mem` until `popCapturePool` is called.
public func pushCapturePool(mem: CaptureMemory) {
    let tid = thread.current().id()
    var cg = capturePool().lock()
    *cg = Some((tid, mem.pool))
}

/// Detaches the active capture scratch pool and returns it to keep buffers alive.
public func popCapturePool() -> CaptureMemory {
    var cg = capturePool().lock()
    match cg.take() {
        Some((_, pool)) => CaptureMemory { pool }
        None => newCaptureMemory()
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
const maxFreeBytes: uint = 512 * 1024 * 1024
const maxFree: uint = 1024

static FREE: OnceLock<Mutex<Pool>> = OnceLock.new()

func free() -> &static Mutex<Pool> {
    FREE.getOrInit(func() { Mutex.new(Pool { buffers: Vec.new(), bytes: 0 }) })
}

implement Pool {
    /// A buffer of exactly `n` elements on `dev`, if there is one (LIFO, O(1) swap-remove).
    func take<S: gpu.Plain>(&mut self, dev: &gpu.Device, n: uint) -> Option<gpu.Buffer<S>> {
        var i = self.buffers.len()
        while i > 0 {
            i -= 1
            let f = &mut self.buffers[i]
            if f.len != n {
                continue
            }
            if let Some(slot) = f.buffer.downcastMut<Option<gpu.Buffer<S>>>() {
                let here = slot.asRef().isSomeAnd(func(b) { sameAs(b.device(), dev) })
                if here {
                    let b = slot.take()
                    self.bytes -= f.bytes
                    let lastIdx = self.buffers.len() - 1
                    if i == lastIdx {
                        let _ = self.buffers.pop()
                    } else if let Some(last) = self.buffers.pop() {
                        self.buffers[i] = last
                    }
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
