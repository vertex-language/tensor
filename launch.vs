// How kernels are launched: sent without waiting for each other, since
// waiting costs more than most kernels take (about 0.25 ms on an M1, where a
// token of a small language model is 500 launches). The device runs them in
// the order they were sent, so a kernel sees what earlier ones wrote. The
// program waits when it reads a tensor.

package tensor

import "gpu"
import "task"
import { VecDeque } from "collections"
import { Future } from "future"
import { Pin } from "pin"
import { sizeOf } from "mem"
import { Arc, Mutex, OnceLock } from "sync"
import { Context, Poll, Waker } from "task"

/// Memory a launch uses. Only there to be dropped.
trait Held {}
implement<V: Copy> Held for Box<V> {}
implement<S: gpu.Plain> Held for Arc<Memory<S>> {}

/// A launch that may still be running, and the memory it uses.
struct Flight {
    // Before `held`: dropping it waits for the device.
    launch: Box<dyn Future<Output = gpu.Result<()>> + Unpin>
    held: Vec<Box<dyn Held>>
    bytes: uint
}

// `launch` holds pointers into static data and `held`'s buffers, which are
// `Send`.
unsafe implement Send for Flight {}

struct Flights {
    queue: VecDeque<Flight>
    bytes: uint
}

static FLIGHTS: OnceLock<Mutex<Flights>> = OnceLock.new()

func flights() -> &static Mutex<Flights> {
    FLIGHTS.getOrInit(func() { Mutex.new(Flights { queue: VecDeque.new(), bytes: 0 }) })
}

/// How much memory launches in flight may keep from being freed. Enough for a
/// token of a large model, and little next to its weights.
const maxBytes: uint = 256 * 1024 * 1024
/// How many launches may be in flight. Metal's queue takes 64 at a time; CUDA
/// streams absorb deep async pipelines without stalling mid-token.
const maxFlightsMetal: uint = 64
const maxFlightsCuda: uint = 1024

static MAX_FLIGHTS: OnceLock<uint> = OnceLock.new()

func maxFlights() -> uint {
    *MAX_FLIGHTS.getOrInit(func() -> uint {
        match gpu.Device.default() {
            Ok(d) => if d.backend() == gpu.Backend.Cuda { maxFlightsCuda } else { maxFlightsMetal }
            Err(_) => maxFlightsMetal
        }
    })
}

implement Flights {
    /// Takes out the oldest launch if it has finished, or after waiting for
    /// it if `wait`. `None` if there is none to take.
    func retire(&mut self, wait: bool) -> Option<gpu.Result<()>> {
        let waker = Waker.noop()
        var cx = Context.fromWaker(&waker)
        let result = {
            let oldest = self.queue.frontMut()?
            match Pin.new(&mut *oldest.launch).poll(&mut cx) {
                Poll.Ready(r) => Some(r)
                Poll.Pending => None
            }
        }
        if result.isNone() && !wait {
            return None
        }
        let flight = self.queue.popFront()?
        self.bytes -= flight.bytes
        match result {
            Some(r) => Some(r)
            None => Some(block(flight))
        }
    }
}

/// Waits for `flight`.
func block(flight: Flight) -> gpu.Result<()> {
    var flight = flight
    task.blockOn(Pin.new(&mut *flight.launch))
}

/// The memory one launch uses. Lends it to the kernel, and keeps it until the
/// kernel has finished.
struct Use {
    held: Vec<Box<dyn Held>>
    bytes: uint
}

implement Use {
    func new() -> Use {
        Use { held: Vec.new(), bytes: 0 }
    }

    /// `b`, for the kernel to read.
    func read<S: gpu.Plain>(&mut self, b: &Arc<Memory<S>>) -> &static gpu.Buffer<S> {
        self.hold(b)
        // `send` keeps `b` until the launch is over.
        unsafe { &*(&***b as *const gpu.Buffer<S>) }
    }

    /// `b`, for the kernel to write: a new tensor's, or one that the caller
    /// has `&mut` to. Launches run in order, so none reads it meanwhile.
    func write<S: gpu.Plain>(&mut self, b: &Arc<Memory<S>>) -> &static mut gpu.Buffer<S> {
        self.hold(b)
        // As in `read`. The host only touches a buffer after `finish`.
        unsafe { &mut *(&***b as *const gpu.Buffer<S> as *mut gpu.Buffer<S>) }
    }

    /// A copy of `v`, for the kernel to read: a struct, which would be copied
    /// into every thread if it were passed by value.
    func lend<V: Copy + static>(&mut self, v: &V) -> &static V {
        let copy = Box.new(*v)
        // As in `read`: moving the box doesn't move the value.
        let lent = unsafe { &*(&*copy as *const V) }
        self.held.push(Box.new(copy) as Box<dyn Held>)
        lent
    }

    func hold<S: gpu.Plain>(&mut self, b: &Arc<Memory<S>>) {
        self.bytes += b.len() * sizeOf<S>()
        self.held.push(Box.new(b.clone()) as Box<dyn Held>)
    }

    /// Sends `launch`, which uses only memory from `read` and `write`.
    /// Panics if the device refuses it, or if an earlier one failed.
    func send<F: Future<Output = gpu.Result<()>> + Unpin + static>(self, launch: F) {
        var launch = launch
        let waker = Waker.noop()
        var cx = Context.fromWaker(&waker)
        var failed: Option<gpu.Error> = None
        {
            // Sending under the lock keeps `queue` in the device's order.
            var flying = flights().lock()
            match Pin.new(&mut launch).poll(&mut cx) {
                Poll.Ready(Ok(())) => {}
                Poll.Ready(Err(e)) => failed = Some(e)
                Poll.Pending => {
                    flying.bytes += self.bytes
                    flying.queue.pushBack(Flight {
                        launch: Box.new(launch) as Box<dyn Future<Output = gpu.Result<()>> + Unpin>,
                        held: self.held,
                        bytes: self.bytes,
                    })
                }
            }
            while failed.isNone() {
                let full = flying.queue.len() > maxFlights() || flying.bytes > maxBytes
                match flying.retire(full) {
                    Some(Ok(())) => {}
                    Some(Err(e)) => failed = Some(e)
                    None => break
                }
            }
        }
        if let Some(e) = failed {
            panic("tensor: device error: {:?}", e)
        }
    }
}

/// Waits for every kernel launched so far, and frees the memory only they
/// were using. Reading a tensor does this first, so call it to time something.
///
/// An `Err` is the first that failed: a kernel that panicked, or the device.
/// It is reported once, here or as a panic in the next operation. The CPU
/// fallback runs a kernel at once, so there the operation itself panics.
public func finishBlocking() -> Result<()> {
    // Sync the default queue once before draining flights so every pending CUDA
    // event is already complete and retires synchronously via `Waker.noop()`
    // without waking the async waiter thread per flight.
    if let Ok(dev) = gpu.Device.default() {
        if dev.backend() == gpu.Backend.Cuda {
            let _ = dev.defaultQueue().sync()
        }
    }
    var first: gpu.Result<()> = Ok(())
    {
        var flying = flights().lock()
        while let Some(r) = flying.retire(true) {
            if first.isOk() {
                first = r
            }
        }
    }
    first?
    Ok(())
}

/// `finishBlocking`, or a panic, before the host uses a buffer.
func finish() {
    if let Err(e) = finishBlocking() {
        panic("{}", e)
    }
}
