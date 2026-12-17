package tensor

import "gpu"
import { Add, Sub, Mul, Div, Neg, RangeFull } from "ops"

// ---- Op types ----------------------------------------------------------

public struct AddOp {}
public struct SubOp {}
public struct MulOp {}
public struct DivOp {}
public struct MaximumOp {}
public struct MinimumOp {}
public struct PowOp {}

implement<T: Numeric> BinaryOp<T> for AddOp {
    func apply(a: T.Storage, b: T.Storage) -> T.Storage { T.add(a, b) }
}
implement<T: Numeric> BinaryOp<T> for SubOp {
    func apply(a: T.Storage, b: T.Storage) -> T.Storage { T.sub(a, b) }
}
implement<T: Numeric> BinaryOp<T> for MulOp {
    func apply(a: T.Storage, b: T.Storage) -> T.Storage { T.mul(a, b) }
}
implement<T: Numeric> BinaryOp<T> for DivOp {
    func apply(a: T.Storage, b: T.Storage) -> T.Storage { T.div(a, b) }
}
implement<T: Numeric> BinaryOp<T> for MaximumOp {
    func apply(a: T.Storage, b: T.Storage) -> T.Storage { T.maximum(a, b) }
}
implement<T: Numeric> BinaryOp<T> for MinimumOp {
    func apply(a: T.Storage, b: T.Storage) -> T.Storage { T.minimum(a, b) }
}
implement<T: Float> BinaryOp<T> for PowOp {
    func apply(a: T.Storage, b: T.Storage) -> T.Storage { T.store32(T.load32(a).powf(T.load32(b))) }
}

public struct NegOp {}
public struct AbsOp {}
public struct ExpOp {}
public struct LogOp {}
public struct SqrtOp {}
public struct RsqrtOp {}
public struct TanhOp {}
public struct SigmoidOp {}
public struct SinOp {}
public struct CosOp {}

implement<T: Numeric> UnaryOp<T> for NegOp {
    func apply(a: T.Storage) -> T.Storage { T.neg(a) }
}
implement<T: Numeric> UnaryOp<T> for AbsOp {
    func apply(a: T.Storage) -> T.Storage { T.abs(a) }
}
implement<T: Float> UnaryOp<T> for ExpOp {
    func apply(a: T.Storage) -> T.Storage { T.store32(T.load32(a).exp()) }
}
implement<T: Float> UnaryOp<T> for LogOp {
    func apply(a: T.Storage) -> T.Storage { T.store32(T.load32(a).ln()) }
}
implement<T: Float> UnaryOp<T> for SqrtOp {
    func apply(a: T.Storage) -> T.Storage { T.store32(T.load32(a).sqrt()) }
}
implement<T: Float> UnaryOp<T> for RsqrtOp {
    func apply(a: T.Storage) -> T.Storage { T.store32(1.0 / T.load32(a).sqrt()) }
}
implement<T: Float> UnaryOp<T> for TanhOp {
    func apply(a: T.Storage) -> T.Storage { T.store32(T.load32(a).tanh()) }
}
implement<T: Float> UnaryOp<T> for SigmoidOp {
    // 1 / (1 + e^-x), written so neither branch overflows.
    func apply(a: T.Storage) -> T.Storage {
        let x = T.load32(a)
        let r = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp()
            e / (1.0 + e)
        }
        T.store32(r)
    }
}
implement<T: Float> UnaryOp<T> for SinOp {
    func apply(a: T.Storage) -> T.Storage { T.store32(T.load32(a).sin()) }
}
implement<T: Float> UnaryOp<T> for CosOp {
    func apply(a: T.Storage) -> T.Storage { T.store32(T.load32(a).cos()) }
}

public struct SumOp {}
public struct MaxOp {}
public struct MinOp {}
public struct MeanOp {}

implement<T: Numeric> ReduceOp<T> for SumOp {
    type Acc = T.Acc
    func init() -> T.Acc { T.accZero() }
    func combine(acc: T.Acc, x: T.Storage) -> T.Acc { T.accAdd(acc, T.toAcc(x)) }
    func merge(a: T.Acc, b: T.Acc) -> T.Acc { T.accAdd(a, b) }
    func finish(acc: T.Acc, _n: uint) -> T.Storage { T.fromAcc(acc) }
}
implement<T: Numeric> ReduceOp<T> for MaxOp {
    type Acc = T.Storage
    func init() -> T.Storage { T.lowest() }
    func combine(acc: T.Storage, x: T.Storage) -> T.Storage { T.maximum(x, acc) }
    func merge(a: T.Storage, b: T.Storage) -> T.Storage { T.maximum(b, a) }
    func finish(acc: T.Storage, _n: uint) -> T.Storage { acc }
}
implement<T: Numeric> ReduceOp<T> for MinOp {
    type Acc = T.Storage
    func init() -> T.Storage { T.highest() }
    func combine(acc: T.Storage, x: T.Storage) -> T.Storage { T.minimum(x, acc) }
    func merge(a: T.Storage, b: T.Storage) -> T.Storage { T.minimum(b, a) }
    func finish(acc: T.Storage, _n: uint) -> T.Storage { acc }
}
implement<T: Float> ReduceOp<T> for MeanOp {
    type Acc = T.Acc
    func init() -> T.Acc { T.accZero() }
    func combine(acc: T.Acc, x: T.Storage) -> T.Acc { T.accAdd(acc, T.toAcc(x)) }
    func merge(a: T.Acc, b: T.Acc) -> T.Acc { T.accAdd(a, b) }
    func finish(acc: T.Acc, n: uint) -> T.Storage { T.store32(T.load32(T.fromAcc(acc)) / (n as float32)) }
}

// ---- Launching ---------------------------------------------------------

/// `Op(a, b)`, broadcasting; panics, naming both shapes, if they don't.
/// Public for the same reason as `unary`.
public func binary<T: Element, Op: BinaryOp<T>>(a: &Tensor<T>, b: &Tensor<T>) -> Tensor<T> {
    sameDevice(a, b)
    let shape = match a.layout.shape.broadcast(&b.layout.shape) {
        Some(s) => s
        None => panic("tensor: shapes {} and {} don't broadcast", a.layout.shape, b.layout.shape)
    }
    let la = a.layout.broadcastTo(&shape)
    let lb = b.layout.broadcastTo(&shape)
    let n = shape.numel()
    var buffer = alloc<T>(a.device(), n)
    if n > 0 {
        check(binaryK<T, Op>.on(a.device()).launchBlocking(n, (&a.buffer, la, &b.buffer, lb, &mut buffer, n)))
    }
    Tensor { buffer, layout: Layout.contiguous(shape) }
}

func scalar<T: Element, Op: BinaryOp<T>>(a: &Tensor<T>, s: T) -> Tensor<T> {
    let n = a.numel()
    var buffer = alloc<T>(a.device(), n)
    if n > 0 {
        check(scalarK<T, Op>.on(a.device()).launchBlocking(n, (&a.buffer, a.layout, s.toStorage(), &mut buffer, n)))
    }
    Tensor { buffer, layout: Layout.contiguous(a.layout.shape) }
}

func scalarLeft<T: Element, Op: BinaryOp<T>>(s: T, a: &Tensor<T>) -> Tensor<T> {
    let n = a.numel()
    var buffer = alloc<T>(a.device(), n)
    if n > 0 {
        check(scalarLeftK<T, Op>.on(a.device()).launchBlocking(n, (s.toStorage(), &a.buffer, a.layout, &mut buffer, n)))
    }
    Tensor { buffer, layout: Layout.contiguous(a.layout.shape) }
}

/// `Op` on each element of `a`, in one kernel. Public so that other packages
/// can define their own ops:
///
/// ```vertex
/// public struct SiluOp {}
/// implement<T: tensor.Float> tensor.UnaryOp<T> for SiluOp {
///     func apply(a: T.Storage) -> T.Storage {
///         let x = T.load32(a)
///         T.store32(x / (1.0 + (-x).exp()))
///     }
/// }
/// let y = tensor.unary<float32, SiluOp>(&x)
/// ```
public func unary<T: Element, Op: UnaryOp<T>>(a: &Tensor<T>) -> Tensor<T> {
    let n = a.numel()
    var buffer = alloc<T>(a.device(), n)
    if n > 0 {
        check(unaryK<T, Op>.on(a.device()).launchBlocking(n, (&a.buffer, a.layout, &mut buffer, n)))
    }
    Tensor { buffer, layout: Layout.contiguous(a.layout.shape) }
}

/// `x @ wᵀ`: a linear layer's product. `x` is `[..., inputs]` and `w` is
/// `[outputs, inputs]`, as PyTorch and Hugging Face store weights, and the
/// result is `[..., outputs]`. `w` can be another type than `x`, so a
/// `bfloat16` weight needs no converted copy. Accumulates in `float32`.
public func linear<T: Float, W: Float>(x: &Tensor<T>, w: &Tensor<W>) -> Tensor<T> {
    sameDevice(x, w)
    let (sx, sw) = (x.layout.shape, w.layout.shape)
    if sx.rank == 0 || sw.rank != 2 || sx.dims[sx.rank - 1] != sw.dims[1] {
        panic("tensor: linear needs [..., inputs] and [outputs, inputs], and got {} and {}", sx, sw)
    }
    let (outputs, inputs) = (sw.dims[0], sw.dims[1])
    var shape = sx
    shape.dims[sx.rank - 1] = outputs
    let n = shape.numel()
    var buffer = alloc<T>(x.device(), n)
    if n > 0 {
        check(linearK<T, W>.on(x.device()).launchBlocking(n, (flat(x), flat(w), &mut buffer, inputs, outputs, n)))
    }
    Tensor { buffer, layout: Layout.contiguous(shape) }
}

/// Root-mean-square normalization over the last axis, in one kernel:
/// `x / sqrt(mean(x²) + eps) * w`, with `w` of shape `[dim]`. Computes in
/// `float32`, so squaring a large `float16` doesn't overflow.
public func rmsNorm<T: Float, W: Float>(x: &Tensor<T>, w: &Tensor<W>, eps: float32) -> Tensor<T> {
    sameDevice(x, w)
    let (sx, sw) = (x.layout.shape, w.layout.shape)
    if sx.rank == 0 || sw.rank != 1 || sx.dims[sx.rank - 1] != sw.dims[0] {
        panic("tensor: rmsNorm needs [..., dim] and [dim], and got {} and {}", sx, sw)
    }
    let (n, dim) = (sx.numel(), sw.dims[0])
    var buffer = alloc<T>(x.device(), n)
    if n > 0 {
        check(rmsNormK<T, W>.on(x.device()).launchBlocking(n / dim, (flat(x), flat(w), &mut buffer, eps, n / dim, dim)))
    }
    Tensor { buffer, layout: Layout.contiguous(sx) }
}

/// `a`'s memory, for the kernels that index it directly instead of through a
/// `Layout`, which costs them several times the time.
func flat<a, T: Element>(a: &a Tensor<T>) -> &a gpu.Buffer<T.Storage> {
    if !a.layout.contiguous || a.layout.offset != 0 {
        panic("tensor: this op needs a contiguous tensor; call `contiguous` first")
    }
    &a.buffer
}

func sameDevice<T: Element, U: Element>(a: &Tensor<T>, b: &Tensor<U>) {
    let (da, db) = (a.device(), b.device())
    if da.backend() != db.backend() || da.name() != db.name() {
        panic("tensor: operands are on different devices, {} ({}) and {} ({}); copy one with `to`", da.name(), da.backend(), db.name(), db.backend())
    }
}

// ---- Reductions --------------------------------------------------------

/// Which axes a reduction reduces: an `int`
/// axis (negative counts from the end), `..` for every axis, or either in
/// `tensor.keep(...)` to keep reduced axes as size 1.
public trait IntoAxes {
    /// The axis, or `None` for every axis; and whether to keep it.
    func intoAxes(self, shape: &Shape) -> (Option<uint>, bool)
}

implement IntoAxes for int {
    func intoAxes(self, shape: &Shape) -> (Option<uint>, bool) { (Some(shape.axis(self)), false) }
}

implement IntoAxes for RangeFull {
    func intoAxes(self, _shape: &Shape) -> (Option<uint>, bool) { (None, false) }
}

/// `keepdims=True`: the reduced axes stay, with size 1.
public struct Keep<A: IntoAxes> {
    axes: A
}

/// Keeps the reduced axes as size 1: `x.sum(tensor.keep(-1))`.
public func keep<A: IntoAxes>(axes: A) -> Keep<A> {
    Keep { axes }
}

implement<A: IntoAxes> IntoAxes for Keep<A> {
    func intoAxes(self, shape: &Shape) -> (Option<uint>, bool) {
        let (axis, _) = self.axes.intoAxes(shape)
        (axis, true)
    }
}

/// Above this many elements, a full reduction runs in two passes.
const twoPassAbove: uint = 4096
/// Elements per partial result in a two-pass reduction.
const reduceChunk: uint = 1024

func reduce<T: Numeric, Op: ReduceOp<T>, A: IntoAxes>(a: &Tensor<T>, axes: A) -> Tensor<T> {
    let shape = a.layout.shape
    let (axis, keepDims) = axes.intoAxes(&shape)
    let dev = a.device()
    match axis {
        None => {
            let n = shape.numel()
            var out = alloc<T>(dev, 1)
            if n > twoPassAbove {
                let parts = (n + reduceChunk - 1) / reduceChunk
                var partial = match dev.zeros<Op.Acc>(parts) {
                    Ok(b) => b
                    Err(e) => panic("tensor: can't allocate {} partial results: {:?}", parts, e)
                }
                let src = a.clone().contiguous()
                check(partialsK<T, Op>.on(dev).launchBlocking(parts, (&src.buffer, n, reduceChunk, &mut partial)))
                check(mergeK<T, Op>.on(dev).launchBlocking(1, (&partial, n, &mut out)))
            } else {
                check(reduceRowsK<T, Op>.on(dev).launchBlocking(1, (&a.buffer, a.layout, 1 as uint, n, &mut out)))
            }
            let rank = if keepDims { shape.rank } else { 0 }
            var s = Shape.scalar()
            s.rank = rank
            Tensor { buffer: out, layout: Layout.contiguous(s) }
        }
        Some(ax) => {
            let cols = shape.dims[ax]
            let rows = if cols == 0 { 0 } else { shape.numel() / cols }
            var outShape = shape
            if keepDims {
                outShape.dims[ax] = 1
            } else {
                for i in ax..shape.rank - 1 {
                    outShape.dims[i] = shape.dims[i + 1]
                }
                outShape.dims[shape.rank - 1] = 1
                outShape.rank = shape.rank - 1
            }
            var out = alloc<T>(dev, rows)
            if rows > 0 {
                let la = a.layout.moveAxisLast(ax)
                check(reduceRowsK<T, Op>.on(dev).launchBlocking(rows, (&a.buffer, la, rows, cols, &mut out)))
            }
            Tensor { buffer: out, layout: Layout.contiguous(outShape) }
        }
    }
}

// ---- Methods -----------------------------------------------------------

implement<T: Numeric> Tensor<T> {
    /// Each element converted to `U`, as `as` converts it: floats round to the
    /// nearest, and floats to integers truncate toward zero.
    public func cast<U: Numeric>(&self) -> Tensor<U> {
        let n = self.numel()
        var buffer = alloc<U>(self.device(), n)
        if n > 0 {
            check(castK<T, U>.on(self.device()).launchBlocking(n, (&self.buffer, self.layout, &mut buffer, n)))
        }
        Tensor { buffer, layout: Layout.contiguous(self.layout.shape) }
    }

    /// Copies `src` over entries `start ..< start + src.shape().dim(axis)` of
    /// `axis`, in place. The other axes must match. Converts if `src`
    /// is another type. How a cache appends.
    public func writeAt<U: Numeric>(&mut self, axis: int, start: uint, src: &Tensor<U>) {
        sameDevice(self, src)
        let (sd, ss) = (self.layout.shape, src.layout.shape)
        let ax = sd.axis(axis)
        for i in 0..maxRank {
            if sd.rank != ss.rank || (i != ax && sd.dims[i] != ss.dims[i]) {
                panic("tensor: can't write shape {} into {} along axis {}", ss, sd, axis)
            }
        }
        let l = self.layout.narrow(ax, start, ss.dims[ax])
        let n = ss.numel()
        if n > 0 {
            let dev = src.device()
            check(writeK<U, T>.on(dev).launchBlocking(n, (&src.buffer, src.layout, &mut self.buffer, l, n)))
        }
    }

    /// The sum over `axes` (`..`, an axis, or `tensor.keep(...)`). `float16`
    /// and `bfloat16` accumulate in `float32`; integers wrap.
    public func sum<A: IntoAxes>(&self, axes: A) -> Tensor<T> {
        reduce<T, SumOp, A>(self, axes)
    }

    /// The largest element over `axes`; NaN if any is NaN.
    public func max<A: IntoAxes>(&self, axes: A) -> Tensor<T> {
        reduce<T, MaxOp, A>(self, axes)
    }

    /// The smallest element over `axes`; NaN if any is NaN.
    public func min<A: IntoAxes>(&self, axes: A) -> Tensor<T> {
        reduce<T, MinOp, A>(self, axes)
    }

    /// The larger of each pair of elements, broadcasting.
    public func maximum(&self, other: &Tensor<T>) -> Tensor<T> {
        binary<T, MaximumOp>(self, other)
    }

    /// The smaller of each pair of elements, broadcasting.
    public func minimum(&self, other: &Tensor<T>) -> Tensor<T> {
        binary<T, MinimumOp>(self, other)
    }

    /// Each element limited to `lo ... hi`.
    public func clamp(&self, lo: T, hi: T) -> Tensor<T> {
        let t = scalar<T, MaximumOp>(self, lo)
        scalar<T, MinimumOp>(&t, hi)
    }

    public func abs(&self) -> Tensor<T> {
        unary<T, AbsOp>(self)
    }

    /// The matrix product over the last two axes, broadcasting the rest:
    /// `[..., m, k]` by `[..., k, n]` is `[..., m, n]`. Accumulates in
    /// `T.Acc`, one thread per output element.
    public func matmul(&self, other: &Tensor<T>) -> Tensor<T> {
        sameDevice(self, other)
        let (sa, sb) = (self.layout.shape, other.layout.shape)
        if sa.rank < 2 || sb.rank < 2 {
            panic("tensor: matmul needs two axes on each side, and got {} and {}", sa, sb)
        }
        let (m, k) = (sa.dims[sa.rank - 2], sa.dims[sa.rank - 1])
        let (k2, n) = (sb.dims[sb.rank - 2], sb.dims[sb.rank - 1])
        if k != k2 {
            panic("tensor: matmul of {} and {}: {} columns against {} rows", sa, sb, k, k2)
        }
        // The batch axes broadcast.
        let ba = Shape.new(&sa.dims[..sa.rank - 2])
        let bb = Shape.new(&sb.dims[..sb.rank - 2])
        let batch = match ba.broadcast(&bb) {
            Some(s) => s
            None => panic("tensor: matmul of {} and {}: batch axes don't broadcast", sa, sb)
        }
        var fullA = batch
        fullA.dims[batch.rank] = m
        fullA.dims[batch.rank + 1] = k
        fullA.rank = batch.rank + 2
        var fullB = batch
        fullB.dims[batch.rank] = k
        fullB.dims[batch.rank + 1] = n
        fullB.rank = batch.rank + 2
        var outShape = batch
        outShape.dims[batch.rank] = m
        outShape.dims[batch.rank + 1] = n
        outShape.rank = batch.rank + 2
        let la = self.layout.broadcastTo(&fullA)
        let lb = other.layout.broadcastTo(&fullB)
        let dims = MatmulDims { batch: batch.numel(), m, k, n }
        let total = outShape.numel()
        var buffer = alloc<T>(self.device(), total)
        if total > 0 {
            check(matmulK<T>.on(self.device()).launchBlocking(total, (&self.buffer, la, &other.buffer, lb, &mut buffer, dims)))
        }
        Tensor { buffer, layout: Layout.contiguous(outShape) }
    }
}

implement<T: Float> Tensor<T> {
    public func exp(&self) -> Tensor<T> { unary<T, ExpOp>(self) }
    /// The natural logarithm.
    public func log(&self) -> Tensor<T> { unary<T, LogOp>(self) }
    public func sqrt(&self) -> Tensor<T> { unary<T, SqrtOp>(self) }
    /// `1 / sqrt(x)`.
    public func rsqrt(&self) -> Tensor<T> { unary<T, RsqrtOp>(self) }
    public func tanh(&self) -> Tensor<T> { unary<T, TanhOp>(self) }
    /// `1 / (1 + e^-x)`.
    public func sigmoid(&self) -> Tensor<T> { unary<T, SigmoidOp>(self) }
    public func sin(&self) -> Tensor<T> { unary<T, SinOp>(self) }
    public func cos(&self) -> Tensor<T> { unary<T, CosOp>(self) }

    /// Each element to the power of the matching element of `e`, broadcasting.
    public func pow(&self, e: &Tensor<T>) -> Tensor<T> { binary<T, PowOp>(self, e) }

    /// Each element to the power `e`.
    public func powScalar(&self, e: T) -> Tensor<T> { scalar<T, PowOp>(self, e) }

    /// The mean over `axes`, accumulated in `float32`.
    public func mean<A: IntoAxes>(&self, axes: A) -> Tensor<T> {
        reduce<T, MeanOp, A>(self, axes)
    }
}

// ---- Operators ---------------------------------------------------------
//
// Operands are borrowed (`&a + &b`), as ndarray's are. A moved left operand
// (`a + &b`) is accepted too; phase T2 makes it reuse `a`'s memory.

implement<a, b, T: Numeric> Add<&b Tensor<T>> for &a Tensor<T> {
    type Output = Tensor<T>
    func add(self, rhs: &b Tensor<T>) -> Tensor<T> { binary<T, AddOp>(self, rhs) }
}
implement<a, b, T: Numeric> Sub<&b Tensor<T>> for &a Tensor<T> {
    type Output = Tensor<T>
    func sub(self, rhs: &b Tensor<T>) -> Tensor<T> { binary<T, SubOp>(self, rhs) }
}
implement<a, b, T: Numeric> Mul<&b Tensor<T>> for &a Tensor<T> {
    type Output = Tensor<T>
    func mul(self, rhs: &b Tensor<T>) -> Tensor<T> { binary<T, MulOp>(self, rhs) }
}
implement<a, b, T: Numeric> Div<&b Tensor<T>> for &a Tensor<T> {
    type Output = Tensor<T>
    func div(self, rhs: &b Tensor<T>) -> Tensor<T> { binary<T, DivOp>(self, rhs) }
}

implement<b, T: Numeric> Add<&b Tensor<T>> for Tensor<T> {
    type Output = Tensor<T>
    func add(self, rhs: &b Tensor<T>) -> Tensor<T> { binary<T, AddOp>(&self, rhs) }
}
implement<b, T: Numeric> Sub<&b Tensor<T>> for Tensor<T> {
    type Output = Tensor<T>
    func sub(self, rhs: &b Tensor<T>) -> Tensor<T> { binary<T, SubOp>(&self, rhs) }
}
implement<b, T: Numeric> Mul<&b Tensor<T>> for Tensor<T> {
    type Output = Tensor<T>
    func mul(self, rhs: &b Tensor<T>) -> Tensor<T> { binary<T, MulOp>(&self, rhs) }
}
implement<b, T: Numeric> Div<&b Tensor<T>> for Tensor<T> {
    type Output = Tensor<T>
    func div(self, rhs: &b Tensor<T>) -> Tensor<T> { binary<T, DivOp>(&self, rhs) }
}

implement<a, T: Numeric> Add<T> for &a Tensor<T> {
    type Output = Tensor<T>
    func add(self, rhs: T) -> Tensor<T> { scalar<T, AddOp>(self, rhs) }
}
implement<a, T: Numeric> Sub<T> for &a Tensor<T> {
    type Output = Tensor<T>
    func sub(self, rhs: T) -> Tensor<T> { scalar<T, SubOp>(self, rhs) }
}
implement<a, T: Numeric> Mul<T> for &a Tensor<T> {
    type Output = Tensor<T>
    func mul(self, rhs: T) -> Tensor<T> { scalar<T, MulOp>(self, rhs) }
}
implement<a, T: Numeric> Div<T> for &a Tensor<T> {
    type Output = Tensor<T>
    func div(self, rhs: T) -> Tensor<T> { scalar<T, DivOp>(self, rhs) }
}

implement<T: Numeric> Add<T> for Tensor<T> {
    type Output = Tensor<T>
    func add(self, rhs: T) -> Tensor<T> { scalar<T, AddOp>(&self, rhs) }
}
implement<T: Numeric> Sub<T> for Tensor<T> {
    type Output = Tensor<T>
    func sub(self, rhs: T) -> Tensor<T> { scalar<T, SubOp>(&self, rhs) }
}
implement<T: Numeric> Mul<T> for Tensor<T> {
    type Output = Tensor<T>
    func mul(self, rhs: T) -> Tensor<T> { scalar<T, MulOp>(&self, rhs) }
}
implement<T: Numeric> Div<T> for Tensor<T> {
    type Output = Tensor<T>
    func div(self, rhs: T) -> Tensor<T> { scalar<T, DivOp>(&self, rhs) }
}

implement<a, T: Numeric> Neg for &a Tensor<T> {
    type Output = Tensor<T>
    func neg(self) -> Tensor<T> { unary<T, NegOp>(self) }
}
implement<T: Numeric> Neg for Tensor<T> {
    type Output = Tensor<T>
    func neg(self) -> Tensor<T> { unary<T, NegOp>(&self) }
}
