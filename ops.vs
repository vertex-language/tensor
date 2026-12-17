package tensor

import "gpu"
import { AtomicBool, Ordering } from "sync/atomic"
import { Arc } from "sync"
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
    let n = shape.numel()
    let buffer = alloc<T>(a.device(), n)
    if n > 0 {
        var mem = Use.new()
        if a.layout.contiguous && a.layout.offset == 0 && b.layout.contiguous && b.layout.offset == 0 && a.layout.shape == b.layout.shape {
            let launch = binaryContigK<T, Op>.on(a.device()).launch(n, (mem.read(&a.buffer), mem.read(&b.buffer), mem.write(&buffer), n))
            mem.send(launch)
        } else {
            let la = a.layout.broadcastTo(&shape)
            let lb = b.layout.broadcastTo(&shape)
            let launch = binaryK<T, Op>.on(a.device()).launch(n, (mem.read(&a.buffer), mem.lend(&la), mem.read(&b.buffer), mem.lend(&lb), mem.write(&buffer), n))
            mem.send(launch)
        }
    }
    Tensor { buffer, layout: Layout.contiguous(shape) }
}

func scalar<T: Element, Op: BinaryOp<T>>(a: &Tensor<T>, s: T) -> Tensor<T> {
    let n = a.numel()
    let buffer = alloc<T>(a.device(), n)
    if n > 0 {
        var mem = Use.new()
        let launch = scalarK<T, Op>.on(a.device()).launch(n, (mem.read(&a.buffer), mem.lend(&a.layout), s.toStorage(), mem.write(&buffer), n))
        mem.send(launch)
    }
    Tensor { buffer, layout: Layout.contiguous(a.layout.shape) }
}

func scalarLeft<T: Element, Op: BinaryOp<T>>(s: T, a: &Tensor<T>) -> Tensor<T> {
    let n = a.numel()
    let buffer = alloc<T>(a.device(), n)
    if n > 0 {
        var mem = Use.new()
        let launch = scalarLeftK<T, Op>.on(a.device()).launch(n, (s.toStorage(), mem.read(&a.buffer), mem.lend(&a.layout), mem.write(&buffer), n))
        mem.send(launch)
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
    let buffer = alloc<T>(a.device(), n)
    if n > 0 {
        var mem = Use.new()
        if a.layout.contiguous && a.layout.offset == 0 {
            let launch = unaryContigK<T, Op>.on(a.device()).launch(n, (mem.read(&a.buffer), mem.write(&buffer), n))
            mem.send(launch)
        } else {
            let launch = unaryK<T, Op>.on(a.device()).launch(n, (mem.read(&a.buffer), mem.lend(&a.layout), mem.write(&buffer), n))
            mem.send(launch)
        }
    }
    Tensor { buffer, layout: Layout.contiguous(a.layout.shape) }
}

/// Rows up to which CUDA norms use 256 threads per row. One row (decode) is
/// a single block, which 64 threads leave mostly idle; with many rows there
/// are blocks enough, and the 64-thread kernel measured faster at 1024 rows.
const wideNormRows: uint = 64

/// How `linear` multiplies `float32` activations by `bfloat16` weights on
/// CUDA tensor cores.
public enum MatmulPrecision {
    /// Each activation as three `bfloat16` terms, so results match float32's
    /// to about 1e-7. The default.
    Exact
    /// Each activation rounded to one `bfloat16`, as llama.cpp does: three
    /// times fewer tensor-core steps, and about three significant digits.
    Fast
}

static FAST_MATMUL: AtomicBool = AtomicBool.new(false)

/// Sets how every later `linear` on CUDA treats `float32` activations, for
/// the whole program.
public func setMatmulPrecision(p: MatmulPrecision) {
    let fast = match p {
        MatmulPrecision.Exact => false
        MatmulPrecision.Fast => true
    }
    FAST_MATMUL.store(fast, Ordering.Relaxed)
}

/// Tensor-core GEMM groups to aim for with split-K: about two per SM of the
/// largest GPUs we tune for.
const gemmGroups: uint = 192

/// Rows of `x` from which tiles are faster than pairs, on Metal.
const tileRows: uint = 4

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
    let buffer = alloc<T>(x.device(), n)
    if n > 0 {
        let (dev, rows) = (x.device(), n / outputs)
        var mem = Use.new()
        let (px, pw, po) = (mem.read(flat(x)), mem.read(flat(w)), mem.write(&buffer))
        if dev.backend() == gpu.Backend.Cpu {
            mem.send(linearK<T, W>.on(dev).launch(n, (px, pw, po, inputs, outputs, n)))
        } else if dev.backend() == gpu.Backend.Cuda {
            let fast = T.DTYPE == DType.Bfloat16 || (T.DTYPE == DType.Float32 && FAST_MATMUL.load(Ordering.Relaxed))
            if rows >= 8 && W.DTYPE == DType.Bfloat16 && fast && inputs % 32 == 0 {
                let terms: uint = 1
                // Few row tiles leave most SMs idle: split the inputs, and sum the parts after.
                let tiles = outputs.divCeil(64) * rows.divCeil(64)
                var splits: uint = 1
                while T.DTYPE == DType.Float32 && tiles * splits < gemmGroups && inputs / (splits * 2) >= 256 && (inputs / (splits * 2)) % 32 == 0 {
                    splits *= 2
                }
                let kChunk = (inputs / splits).max(1)
                let grid = gpu.Grid.groups((outputs.divCeil(64), rows.divCeil(64) * splits), 128)
                if splits == 1 {
                    mem.send(linearTilesBf16CudaK<T, W>.on(dev).launch(grid, (px, pw, po, rows, inputs, outputs, terms, kChunk)))
                } else {
                    let parts = alloc<T>(dev, splits * n)
                    var mem1 = Use.new()
                    let (qx, qw, qp) = (mem1.read(flat(x)), mem1.read(flat(w)), mem1.write(&parts))
                    mem1.send(linearTilesBf16CudaK<T, W>.on(dev).launch(grid, (qx, qw, qp, rows, inputs, outputs, terms, kChunk)))
                    let (rp, ro) = (mem.read(&parts), po)
                    mem.send(sumPartsK<T>.on(dev).launch(n, (rp, ro, n, splits)))
                }
            } else if rows >= 8 && T.DTYPE == DType.Float16 && W.DTYPE == DType.Float16 {
                let grid = gpu.Grid.groups((outputs.divCeil(64), rows.divCeil(64)), 128)
                mem.send(linearTilesF16CudaK<T, W>.on(dev).launch(grid, (px, pw, po, rows, inputs, outputs)))
            } else if rows >= 8 {
                // Exact float32: few row tiles leave most SMs idle, so split
                // the inputs as above. Sums in another order than one part
                // would, by about 1e-7.
                let tiles = outputs.divCeil(128) * rows.divCeil(64)
                var splits: uint = 1
                while tiles * splits < gemmGroups && inputs / (splits * 2) >= 256 && (inputs / (splits * 2)) % 16 == 0 {
                    splits *= 2
                }
                let kChunk = (inputs / splits).max(1)
                let grid = gpu.Grid.groups((outputs.divCeil(128), rows.divCeil(64) * splits), 256)
                if splits == 1 {
                    mem.send(linearTilesF32CudaK<T, W>.on(dev).launch(grid, (px, pw, po, rows, inputs, outputs, inputs.max(1))))
                } else {
                    let parts = alloc<T>(dev, splits * n)
                    var mem1 = Use.new()
                    let (qx, qw, qp) = (mem1.read(flat(x)), mem1.read(flat(w)), mem1.write(&parts))
                    mem1.send(linearTilesF32CudaK<T, W>.on(dev).launch(grid, (qx, qw, qp, rows, inputs, outputs, kChunk)))
                    let rp = mem.read(&parts)
                    mem.send(sumPartsK<T>.on(dev).launch(n, (rp, po, n, splits)))
                }
            } else if rows > 1 && T.DTYPE == DType.Float32 && W.DTYPE == DType.Bfloat16 && inputs % 4 == 0 {
                let grid = gpu.Grid.groups((outputs.divCeil(4), rows.divCeil(8)), 64)
                mem.send(linearGemvRowsCudaK<T, W>.on(dev).launch(grid, (px, pw, po, rows, inputs, outputs)))
            } else {
                let grid = gpu.Grid.groups((outputs.divCeil(4), rows), 64)
                mem.send(linearGemvCudaK<T, W>.on(dev).launch(grid, (px, pw, po, inputs, outputs)))
            }
        } else if dev.backend() == gpu.Backend.Metal && rows >= tileRows {
            let tiles = rows.divCeil(32) * outputs.divCeil(64)
            mem.send(linearTilesK<T, W>.on(dev).launch(tiles * 128, (px, pw, po, rows, inputs, outputs)))
        } else {
            mem.send(linearPairsK<T, W>.on(dev).launch(rows * outputs.divCeil(2) * shareThreads, (px, pw, po, inputs, outputs)))
        }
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
    let buffer = alloc<T>(x.device(), n)
    if n > 0 {
        let (dev, rows) = (x.device(), n / dim)
        var mem = Use.new()
        let (px, pw, po) = (mem.read(flat(x)), mem.read(flat(w)), mem.write(&buffer))
        if dev.backend() == gpu.Backend.Cpu {
            mem.send(rmsNormK<T, W>.on(dev).launch(rows, (px, pw, po, eps, rows, dim)))
        } else if dev.backend() == gpu.Backend.Cuda && rows <= wideNormRows {
            mem.send(rmsNormWideCudaK<T, W>.on(dev).launch(rows * wideNormThreads, (px, pw, po, eps, dim)))
        } else {
            mem.send(rmsNormSharedK<T, W>.on(dev).launch(rows * shareThreads, (px, pw, po, eps, dim)))
        }
    }
    Tensor { buffer, layout: Layout.contiguous(sx) }
}

/// Fused residual add + RMSNorm: returns `(x + delta, rmsNorm(x + delta, w, eps))` in one kernel.
public func addRmsNorm<T: Float, W: Float>(x: &Tensor<T>, delta: &Tensor<T>, w: &Tensor<W>, eps: float32) -> (Tensor<T>, Tensor<T>) {
    sameDevice(x, delta)
    sameDevice(x, w)
    let (sx, sd, sw) = (x.layout.shape, delta.layout.shape, w.layout.shape)
    if sx != sd || sx.rank == 0 || sw.rank != 1 || sx.dims[sx.rank - 1] != sw.dims[0] {
        panic("tensor: addRmsNorm needs matching [..., dim] inputs and [dim] weight, got {}, {}, {}", sx, sd, sw)
    }
    let dev = x.device()
    if dev.backend() == gpu.Backend.Cpu || !x.layout.contiguous || x.layout.offset != 0 || !delta.layout.contiguous || delta.layout.offset != 0 {
        let sum = x + delta
        let norm = rmsNorm(&sum, w, eps)
        return (sum, norm)
    }
    let (n, dim) = (sx.numel(), sw.dims[0])
    let sumBuf = alloc<T>(dev, n)
    let normBuf = alloc<T>(dev, n)
    if n > 0 {
        let rows = n / dim
        var mem = Use.new()
        let (px, pd, pw) = (mem.read(flat(x)), mem.read(flat(delta)), mem.read(flat(w)))
        let (ps, pn) = (mem.write(&sumBuf), mem.write(&normBuf))
        if dev.backend() == gpu.Backend.Cuda && rows <= wideNormRows {
            mem.send(addRmsNormWideCudaK<T, W>.on(dev).launch(rows * wideNormThreads, (px, pd, pw, ps, pn, eps, dim)))
        } else {
            mem.send(addRmsNormSharedK<T, W>.on(dev).launch(rows * shareThreads, (px, pd, pw, ps, pn, eps, dim)))
        }
    }
    (Tensor { buffer: sumBuf, layout: Layout.contiguous(sx) }, Tensor { buffer: normBuf, layout: Layout.contiguous(sx) })
}

/// Single-token embedding lookup + cast: row `id` of `w [vocab, dim]` -> `[1, 1, dim]` of `T`.
public func embedOne<T: Float, W: Float>(w: &Tensor<W>, id: uint32) -> Tensor<T> {
    let sw = w.layout.shape
    if sw.rank != 2 {
        panic("tensor: embedOne needs [vocab, dim], got {}", sw)
    }
    let (vocab, dim) = (sw.dims[0], sw.dims[1])
    if (id as uint) >= vocab {
        panic("tensor: embedOne id {} out of bounds for vocab {}", id, vocab)
    }
    let dev = w.device()
    let outShape = Shape.new(&[1, 1, dim])
    let buffer = alloc<T>(dev, dim)
    if dim > 0 {
        var mem = Use.new()
        let (pw, po) = (mem.read(flat(w)), mem.write(&buffer))
        mem.send(embedOneK<T, W>.on(dev).launch(dim, (pw, po, id, dim)))
    }
    Tensor { buffer, layout: Layout.contiguous(outShape) }
}

/// Graph-capturable single-token embedding lookup reading `id = state[0]` on GPU.
public func embedOneIndirect<T: Float, W: Float>(w: &Tensor<W>, state: &Tensor<uint32>) -> Tensor<T> {
    sameDevice(w, state)
    let sw = w.layout.shape
    if sw.rank != 2 {
        panic("tensor: embedOneIndirect needs [vocab, dim], got {}", sw)
    }
    let dim = sw.dims[1]
    let dev = w.device()
    let outShape = Shape.new(&[1, 1, dim])
    let buffer = alloc<T>(dev, dim)
    if dim > 0 {
        var mem = Use.new()
        let (pw, ps, po) = (mem.read(flat(w)), mem.read(flat(state)), mem.write(&buffer))
        mem.send(embedOneIndirectK<T, W>.on(dev).launch(dim, (pw, ps, po, dim)))
    }
    Tensor { buffer, layout: Layout.contiguous(outShape) }
}

/// Fused SwiGLU over concatenated `[..., 2 * hidden]` tensor -> `[..., hidden]`.
public func swigluSplit<T: Float>(gateUp: &Tensor<T>) -> Tensor<T> {
    let s = gateUp.layout.shape
    if s.rank == 0 || s.dims[s.rank - 1] % 2 != 0 {
        panic("tensor: swigluSplit needs even last dim, got {}", s)
    }
    let hidden = s.dims[s.rank - 1] / 2
    var outShape = s
    outShape.dims[s.rank - 1] = hidden
    let n = outShape.numel()
    let dev = gateUp.device()
    let buffer = alloc<T>(dev, n)
    if n > 0 {
        var mem = Use.new()
        mem.send(swigluSplitK<T>.on(dev).launch(n, (mem.read(flat(gateUp)), mem.write(&buffer), hidden, n)))
    }
    Tensor { buffer, layout: Layout.contiguous(outShape) }
}

/// Fused GeGLU (tanh approx) over concatenated `[..., 2 * hidden]` tensor -> `[..., hidden]`.
public func gegluSplit<T: Float>(gateUp: &Tensor<T>) -> Tensor<T> {
    let s = gateUp.layout.shape
    if s.rank == 0 || s.dims[s.rank - 1] % 2 != 0 {
        panic("tensor: gegluSplit needs even last dim, got {}", s)
    }
    let hidden = s.dims[s.rank - 1] / 2
    var outShape = s
    outShape.dims[s.rank - 1] = hidden
    let n = outShape.numel()
    let dev = gateUp.device()
    let buffer = alloc<T>(dev, n)
    if n > 0 {
        var mem = Use.new()
        mem.send(gegluSplitK<T>.on(dev).launch(n, (mem.read(flat(gateUp)), mem.write(&buffer), hidden, n)))
    }
    Tensor { buffer, layout: Layout.contiguous(outShape) }
}

/// GPU argmax over a contiguous flat tensor, returning a `[1]` `uint32` tensor.
public func argmaxFlat<T: Float>(x: &Tensor<T>) -> Tensor<uint32> {
    let n = x.numel()
    if n == 0 {
        panic("tensor: argmaxFlat on empty tensor")
    }
    let dev = x.device()
    let out = alloc<uint32>(dev, 1)
    let blocks: uint = (n.divCeil(256)).min(64).max(1)
    let partVal = alloc<float32>(dev, blocks)
    let partIdx = alloc<uint32>(dev, blocks)
    var mem1 = Use.new()
    mem1.send(argmaxPartK<T>.on(dev).launch(gpu.Grid.groups(blocks, 256), (mem1.read(flat(x)), mem1.write(&partVal), mem1.write(&partIdx), n, blocks)))
    var mem2 = Use.new()
    mem2.send(argmaxMergeK.on(dev).launch(gpu.Grid.groups(1, 64), (mem2.read(&partVal), mem2.read(&partIdx), mem2.write(&out), blocks)))
    Tensor { buffer: out, layout: Layout.contiguous(Shape.new(&[1])) }
}

/// `a`'s memory, for the kernels that index it directly instead of through a
/// `Layout`, which costs them several times the time.
func flat<a, T: Element>(a: &a Tensor<T>) -> &a Arc<Memory<T.Storage>> {
    if !a.layout.contiguous || a.layout.offset != 0 {
        panic("tensor: this op needs a contiguous tensor; call `contiguous` first")
    }
    &a.buffer
}

func sameDevice<T: Element, U: Element>(a: &Tensor<T>, b: &Tensor<U>) {
    let (da, db) = (a.device(), b.device())
    if !sameAs(da, db) {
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
            let out = alloc<T>(dev, 1)
            if n > twoPassAbove {
                let parts = (n + reduceChunk - 1) / reduceChunk
                let partial = match Memory<Op.Acc>.forResult(dev, parts) {
                    Ok(b) => Arc.new(b)
                    Err(e) => panic("tensor: can't allocate {} partial results: {:?}", parts, e)
                }
                let src = a.clone().contiguous()
                var mem = Use.new()
                let launch = partialsK<T, Op>.on(dev).launch(parts, (mem.read(&src.buffer), n, reduceChunk, mem.write(&partial)))
                mem.send(launch)
                var mem = Use.new()
                let launch = mergeK<T, Op>.on(dev).launch(1, (mem.read(&partial), n, mem.write(&out)))
                mem.send(launch)
            } else {
                var mem = Use.new()
                let launch = reduceRowsK<T, Op>.on(dev).launch(1, (mem.read(&a.buffer), mem.lend(&a.layout), 1 as uint, n, mem.write(&out)))
                mem.send(launch)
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
            let out = alloc<T>(dev, rows)
            if rows > 0 {
                let la = a.layout.moveAxisLast(ax)
                var mem = Use.new()
                let launch = reduceRowsK<T, Op>.on(dev).launch(rows, (mem.read(&a.buffer), mem.lend(&la), rows, cols, mem.write(&out)))
                mem.send(launch)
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
        let buffer = alloc<U>(self.device(), n)
        if n > 0 {
            var mem = Use.new()
            let launch = castK<T, U>.on(self.device()).launch(n, (mem.read(&self.buffer), mem.lend(&self.layout), mem.write(&buffer), n))
            mem.send(launch)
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
            var mem = Use.new()
            let launch = writeK<U, T>.on(dev).launch(n, (mem.read(&src.buffer), mem.lend(&src.layout), mem.write(&self.buffer), mem.lend(&l), n))
            mem.send(launch)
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
        let buffer = alloc<T>(self.device(), total)
        if total > 0 {
            var mem = Use.new()
            let launch = matmulK<T>.on(self.device()).launch(total, (mem.read(&self.buffer), mem.lend(&la), mem.read(&other.buffer), mem.lend(&lb), mem.write(&buffer), dims))
            mem.send(launch)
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
