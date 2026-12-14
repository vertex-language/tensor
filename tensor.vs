/// N-dimensional arrays on any `gpu.Device`: Metal, CUDA, or the CPU
/// (`proposed_tensor.md`).
///
/// ```vertex
/// import "tensor"
/// import { Tensor } from "tensor"
///
/// let x: Tensor<float32> = tensor.fromSlice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
/// let w = tensor.ones<float32>(&[3, 2])
/// let b = tensor.fromSlice(&[0.5f32, -0.5], &[2])
/// let y = &x.matmul(&w) + &b                // [2, 2], broadcasting b
/// println("{y}")
/// ```
///
/// Phase T0: contiguous tensors with broadcasting, element-wise arithmetic
/// and math, `sum` / `max` / `mean` over every axis or the last one, and a
/// naive `matmul`. Each op waits for its kernel (`launchBlocking`), and a
/// device error in an operator panics; phase T2 makes ops asynchronous with
/// deferred errors (§6).
package tensor

import "gpu"
import { OnceLock } from "sync"
import { Result as CoreResult } from "result"
import { Debug, Display, Formatter, Result as FmtResult } from "fmt"

/// An n-dimensional array that owns its device memory.
public struct Tensor<T: Element> {
    buffer: gpu.Buffer<T.Storage>
    layout: Layout
}

/// `tensor`'s errors. Shape mistakes are bugs, and panic; these are what a
/// correct program can still meet.
@derive(Debug)
public enum Error {
    /// The device failed: out of memory, a driver error, a kernel panic.
    Device(gpu.Error)
    /// `item` on a tensor that doesn't hold exactly one element, and
    /// similar misuse found at run time from data.
    Shape(String)
}

implement Display for Error {
    func fmt(&self, f: &mut Formatter) -> FmtResult {
        match self {
            Error.Device(e) => f.writeStr(format("tensor: device error: {e:?}").asStr())
            Error.Shape(s) => f.writeStr(format("tensor: {s}").asStr())
        }
    }
}

implement From<gpu.Error> for Error {
    func from(e: gpu.Error) -> Error {
        Error.Device(e)
    }
}

/// `Result<T, tensor.Error>`.
public type Result<T> = CoreResult<T, Error>

static DEFAULT: OnceLock<gpu.Device> = OnceLock.new()

/// The device new tensors go on: `gpu.Device.default()`, so `VERTEX_GPU=cpu`
/// moves a whole program to the CPU.
public func defaultDevice() -> &static gpu.Device {
    DEFAULT.getOrInit(func() {
        gpu.Device.default().expect("tensor: no GPU device, and no CPU fallback")
    })
}

/// Panics on a device error. Operators can't return `Result`; phase T2
/// defers these errors to the next read instead (`proposed_tensor.md` §6.3).
func check(r: gpu.Result<()>) {
    if let Err(e) = r {
        panic("tensor: device error: {:?}", e)
    }
}

/// Device memory for `n` elements. Contents unspecified until written.
func alloc<T: Element>(dev: &gpu.Device, n: uint) -> gpu.Buffer<T.Storage> {
    // An empty buffer still needs a valid handle.
    let len = if n == 0 { 1 } else { n }
    match dev.zeros<T.Storage>(len) {
        Ok(b) => b
        Err(e) => panic("tensor: can't allocate {} elements on {}: {:?}", n, dev.name(), e)
    }
}

// ---- Creation ----------------------------------------------------------

/// Creates tensors on one device: `tensor.on(&dev).zeros<float32>([2, 3])`.
public struct On<a> {
    dev: &a gpu.Device
}

/// Creation functions for `dev`, as `kernel.on(&dev)` is for launches.
public func on<a>(dev: &a gpu.Device) -> On<a> {
    On { dev }
}

implement<a> On<a> {
    /// `data`, in row-major order, as a tensor of `shape`.
    public func fromSlice<T: Element>(self, data: &[T], shape: &[uint]) -> Tensor<T> {
        let shape = Shape.new(shape)
        if data.len() != shape.numel() {
            panic("tensor: {} values don't fill shape {} ({} elements)", data.len(), shape, shape.numel())
        }
        var host: Vec<T.Storage> = Vec.withCapacity(data.len())
        for &x in data {
            host.push(x.toStorage())
        }
        if host.isEmpty() {
            return Tensor { buffer: alloc<T>(self.dev, 0), layout: Layout.contiguous(shape) }
        }
        match self.dev.upload(&host[..]) {
            Ok(buffer) => Tensor { buffer, layout: Layout.contiguous(shape) }
            Err(e) => panic("tensor: can't upload {} elements to {}: {:?}", host.len(), self.dev.name(), e)
        }
    }

    /// A tensor of `shape` with every element `v`.
    public func full<T: Element>(self, shape: &[uint], v: T) -> Tensor<T> {
        let shape = Shape.new(shape)
        let n = shape.numel()
        var buffer = alloc<T>(self.dev, n)
        if n > 0 {
            check(fillK<T>.on(self.dev).launchBlocking(n, (v.toStorage(), &mut buffer, n)))
        }
        Tensor { buffer, layout: Layout.contiguous(shape) }
    }

    public func zeros<T: Numeric>(self, shape: &[uint]) -> Tensor<T> {
        self.full(shape, T.fromStorage(T.zero()))
    }

    public func ones<T: Numeric>(self, shape: &[uint]) -> Tensor<T> {
        self.full(shape, T.fromStorage(T.one()))
    }

    /// `start, start + step, ...` up to but not including `stop`, as
    /// NumPy's `arange`.
    public func arange<T: Numeric>(self, start: float64, stop: float64, step: float64) -> Tensor<T> {
        if step == 0.0 {
            panic("tensor: arange with step 0")
        }
        let span = (stop - start) / step
        let n = if span > 0.0 { span.ceil() as uint } else { 0 }
        var host: Vec<T> = Vec.withCapacity(n)
        for i in 0..n {
            host.push(T.fromFloat64(start + (i as float64) * step))
        }
        self.fromSlice(&host[..], &[n])
    }

    /// `n` values from `start` to `stop`, both included.
    public func linspace<T: Numeric>(self, start: float64, stop: float64, n: uint) -> Tensor<T> {
        var host: Vec<T> = Vec.withCapacity(n)
        for i in 0..n {
            let v = if n == 1 { start } else { start + (stop - start) * (i as float64) / ((n - 1) as float64) }
            host.push(T.fromFloat64(v))
        }
        self.fromSlice(&host[..], &[n])
    }

    /// The `n` by `n` identity matrix.
    public func eye<T: Numeric>(self, n: uint) -> Tensor<T> {
        var host: Vec<T> = Vec.withCapacity(n * n)
        for i in 0..n * n {
            host.push(T.fromStorage(if i / n == i % n { T.one() } else { T.zero() }))
        }
        self.fromSlice(&host[..], &[n, n])
    }
}

/// `data`, in row-major order, as a tensor of `shape`, on the default device.
public func fromSlice<T: Element>(data: &[T], shape: &[uint]) -> Tensor<T> {
    on(defaultDevice()).fromSlice(data, shape)
}

public func full<T: Element>(shape: &[uint], v: T) -> Tensor<T> {
    on(defaultDevice()).full(shape, v)
}

public func zeros<T: Numeric>(shape: &[uint]) -> Tensor<T> {
    on(defaultDevice()).zeros(shape)
}

public func ones<T: Numeric>(shape: &[uint]) -> Tensor<T> {
    on(defaultDevice()).ones(shape)
}

public func arange<T: Numeric>(start: float64, stop: float64, step: float64) -> Tensor<T> {
    on(defaultDevice()).arange(start, stop, step)
}

public func linspace<T: Numeric>(start: float64, stop: float64, n: uint) -> Tensor<T> {
    on(defaultDevice()).linspace(start, stop, n)
}

public func eye<T: Numeric>(n: uint) -> Tensor<T> {
    on(defaultDevice()).eye(n)
}

// ---- The tensor itself -------------------------------------------------

implement<T: Element> Tensor<T> {
    public func shape(&self) -> &Shape {
        &self.layout.shape
    }

    public func layout(&self) -> &Layout {
        &self.layout
    }

    public func rank(&self) -> uint {
        self.layout.shape.rank
    }

    /// The number of elements.
    public func numel(&self) -> uint {
        self.layout.shape.numel()
    }

    public func dtype(&self) -> DType {
        T.DTYPE
    }

    public func device(&self) -> &gpu.Device {
        self.buffer.device()
    }

    /// The same elements in row-major order with no gaps: `self` when it
    /// already is, otherwise one copy kernel.
    public func contiguous(self) -> Tensor<T> {
        if self.layout.contiguous && self.layout.offset == 0 {
            return self
        }
        self.copied()
    }

    /// A contiguous copy, on the same device.
    func copied(&self) -> Tensor<T> {
        let n = self.numel()
        var buffer = alloc<T>(self.device(), n)
        if n > 0 {
            check(copyK<T>.on(self.device()).launchBlocking(n, (&self.buffer, self.layout, &mut buffer, n)))
        }
        Tensor { buffer, layout: Layout.contiguous(self.layout.shape) }
    }

    /// The same elements with another shape of the same size. Free when the
    /// tensor is contiguous (always, in phase T0). Panics if the sizes differ.
    public func reshape(self, shape: &[uint]) -> Tensor<T> {
        let shape = Shape.new(shape)
        if shape.numel() != self.numel() {
            panic("tensor: can't reshape {} ({} elements) to {} ({} elements)", self.layout.shape, self.numel(), shape, shape.numel())
        }
        let t = self.contiguous()
        Tensor { buffer: t.buffer, layout: Layout.contiguous(shape) }
    }

    /// This tensor read as `shape`, which it broadcasts to: a copy, since
    /// phase T0 tensors own contiguous memory (views come in phase T1).
    public func broadcastTo(&self, shape: &[uint]) -> Tensor<T> {
        let shape = Shape.new(shape)
        let l = self.layout.broadcastTo(&shape)
        let n = shape.numel()
        var buffer = alloc<T>(self.device(), n)
        if n > 0 {
            check(copyK<T>.on(self.device()).launchBlocking(n, (&self.buffer, l, &mut buffer, n)))
        }
        Tensor { buffer, layout: Layout.contiguous(shape) }
    }

    /// The elements in row-major order. Waits for the device.
    public func toVecBlocking(&self) -> Result<Vec<T>> {
        let raw = if self.layout.contiguous && self.layout.offset == 0 && self.buffer.len() == self.numel() {
            self.buffer.downloadBlocking()?
        } else {
            let c = self.copied()
            c.buffer.downloadBlocking()?
        }
        var out: Vec<T> = Vec.withCapacity(self.numel())
        for i in 0..self.numel() {
            out.push(T.fromStorage(raw[i]))
        }
        Ok(out)
    }

    /// The one element of a one-element tensor. Waits for the device.
    public func itemBlocking(&self) -> Result<T> {
        if self.numel() != 1 {
            return Err(Error.Shape(format("item() needs one element, and shape {} has {}", self.layout.shape, self.numel())))
        }
        Ok(self.toVecBlocking()?[0])
    }

    /// A copy on `dev`.
    public func to(&self, dev: &gpu.Device) -> Tensor<T> {
        let host = self.toVecBlocking().expect("tensor: reading a tensor to copy it")
        on(dev).fromSlice(&host[..], self.layout.shape.dims())
    }
}

implement<T: Element> Clone for Tensor<T> {
    /// Copies on the device.
    func clone(&self) -> Tensor<T> {
        self.copied()
    }
}

// ---- Printing ----------------------------------------------------------

/// Type, shape and device only: never waits for the device.
implement<T: Element> Debug for Tensor<T> {
    func fmt(&self, f: &mut Formatter) -> FmtResult {
        f.writeStr(format("Tensor<{}>{} on {} ({})", T.DTYPE, self.layout.shape, self.device().name(), self.device().backend()).asStr())
    }
}

/// NumPy-style values; waits for the device. Past 1,000 elements, prints
/// the first and last three along each axis.
implement<T: Element> Display for Tensor<T> {
    func fmt(&self, f: &mut Formatter) -> FmtResult {
        let values = match self.toVecBlocking() {
            Ok(v) => v
            Err(e) => return f.writeStr(format("tensor(<{}>)", e).asStr())
        }
        var s = String.from("tensor(")
        let summarize = values.len() > 1000
        writeAxis(&mut s, &values[..], self.layout.shape.dims(), 0, 0, summarize)
        s.pushStr(format(", dtype={}, device={} ({}))", T.DTYPE, self.device().name(), self.device().backend()).asStr())
        f.writeStr(s.asStr())
    }
}

/// Appends axis `axis` of the row-major `values` starting at `start`.
func writeAxis<T: Element>(s: &mut String, values: &[T], dims: &[uint], axis: uint, start: uint, summarize: bool) {
    if axis == dims.len() {
        s.pushStr(format("{:?}", values[start]).asStr())
        return
    }
    let n = dims[axis]
    var inner: uint = 1
    for d in &dims[axis + 1..] {
        inner *= *d
    }
    s.pushStr("[")
    var i: uint = 0
    while i < n {
        if i > 0 {
            pushSeparator(s, dims.len(), axis)
        }
        if summarize && n > 6 && i == 3 {
            s.pushStr("...")
            i = n - 3
            continue
        }
        writeAxis(s, values, dims, axis + 1, start + i * inner, summarize)
        i += 1
    }
    s.pushStr("]")
}

/// Between two entries of `axis`: `, ` for numbers, a line break (and a
/// blank line per further axis) for sub-arrays, as NumPy prints them.
func pushSeparator(s: &mut String, rank: uint, axis: uint) {
    if axis + 1 < rank {
        s.pushStr(",\n")
        for _ in 0..rank - axis - 2 {
            s.pushStr("\n")
        }
        pushIndent(s, axis + 1)
    } else {
        s.pushStr(", ")
    }
}

/// `tensor(` and one space per open bracket.
func pushIndent(s: &mut String, depth: uint) {
    s.pushStr("       ")
    for _ in 0..depth {
        s.pushStr(" ")
    }
}
